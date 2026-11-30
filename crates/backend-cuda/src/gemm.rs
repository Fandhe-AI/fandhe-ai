//! naive／tiled／WMMA(TF32) GEMM の起動 API（NVRTC コンパイル・保持・実行）。
//!
//! `CudaGemm` は `crates/tensor-core` の演算グラフ実行（TASK-1.9・#43 で
//! `BackendOps` へ結線予定）から見て、「`CudaDevice` を渡すと naive／tiled／
//! WMMA(TF32) GEMM カーネル（naive/tiled は f32/f16 各 2 種、WMMA(TF32) は
//! f32 1 種、計 5 カーネル）をコンパイル・保持し、以降はホスト側スライスを
//! 渡すだけで GPU 実行できる」境界を担う。カーネルソース自体は
//! `kernels.rs`（NVRTC 文字列埋め込み）に閉じ込め、本モジュールは
//! コンパイル結果（`CudaFunction`）の保持とメモリ転送・起動手続きのみを扱う。
//! WMMA(TF32) 経路（TASK-11.1c・#62）は naive/tiled の 4 カーネルと異なる
//! ブロック次元契約（[`WMMA_TF32_BLOCK_DIM`]・[`wmma_tf32_launch_config`]）を
//! 持つため、専用の起動手続き（[`CudaGemm::run_wmma_f32_kernel`]）に分離する。
//!
//! **移植元**: `docs/spec/03-poc/poc-v2-3-cuda-gemm/code/rust/src/cuda/mod.rs`
//! の `CudaGemm::new`／`run_naive_f32`／`run_naive_f16`／`run_tiled_f32`／
//! `run_tiled_f16`。productize にあたり PoC から変更した点:
//!
//! 1. **型付きエラー化**（`.claude/rules/coding-rust.md`）: PoC の
//!    `CudaGemmError(String)` を廃し、`CudaError`（`error.rs`）に統一した。
//! 2. **ホスト側形状検証を追加**: PoC は形状検証を持たず、不整合な
//!    スライス長・オーバーフローする m/n/k をそのままカーネル引数へ渡す
//!    経路が存在した。本実装は GPU 起動前に [`validate_gemm_dims`] で
//!    拒否し `CudaError::InvalidShape` を返す（OWASP A03 対応。
//!    `.claude/rules/security.md`）。tiled 経路はさらに
//!    [`validate_tiled_k_bound`] で `k` の追加上限を検証する（後述）。
//! 3. **`Duration` 非返却**: PoC の `run_*` はカーネル実行時間を計測して
//!    返していたが、計測は `bench-harness` 側の責務であり本クレートの
//!    責務境界外と判断した（TASK-8.x・`bench-harness` の同期方式節参照）。
//! 4. **naive/tiled 共通ヘルパーへの整理**: PoC の `run_f32`/`run_f16`
//!    （`func`・`block_dim` を引数化した private ヘルパー）の構造を踏襲し、
//!    naive/tiled 双方の起動手続き（転送・起動・同期・回収）を
//!    [`CudaGemm::run_f32_kernel`]／[`CudaGemm::run_f16_kernel`] に集約する
//!    （#34 で naive 専用だった手続きを共通化）。

use std::cell::Cell;
use std::sync::{Arc, Mutex};

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use half::f16;

use crate::context_cache;
use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::host_staging::{self, H2dStagingCache};
use crate::kernels;
use crate::kernels_tiled_pipeline;
use crate::kernels_tiled_pipeline_128x64;
use crate::kernels_transpose;
use crate::kernels_wmma_opt;
use crate::memory::{BasedArg, CudaArg, CudaArgMut, GuardedSlice};
use crate::module_cache::load_function_cached;
use crate::nvrtc::{CompiledDims, CudaKernelDescriptor};
use crate::pool::CudaAllocator;
use crate::reduce::CudaReduce;

/// `launch_tiled_f32_{tn,nt}_into` が GEMM と同じ起動内で bias 勾配を
/// 縮約するための書き込み先（イシュー #3204。呼び出し元は
/// `ops.rs::CudaBackendOps::gemm_fp32_strict_into_with_bias_reduce_tracked`）。
/// `reduce` は `CudaGemm` と同一デバイスストリームを共有するもの、`out` は
/// weight 範囲と重ならない `n` 要素の書き込みビュー。
pub(crate) struct BiasReduceTarget<'r, 'o> {
    pub(crate) reduce: &'r CudaReduce,
    pub(crate) out: &'r mut CudaArgMut<'o>,
}
// イシュー #1214: VJP 専用 NT/TN 転置入口（`transpose_to_pooled`）が
// 転置中間バッファをプールから確保するために本番経路でも使う
// （従来は `#[cfg(test)]` 限定のテストヘルパー専用だった）。
use crate::pool::PooledCudaHandle;
use crate::transpose::{
    tiled_launch_config, validate_transpose_dims, validate_transpose_output_len,
};
// `compile_ptx` は本番経路（`CudaGemm::new`。イシュー #1024 で
// `load_function_cached` 経由へ結線済み）ではなく、`internal-diagnostics`
// feature（既定 off）限定の診断用コンストラクタ
// （`new_with_tf32_staged_swizzle`／`new_with_tf32_staged_pads`）専用の
// 直コンパイル経路でのみ使う。既定ビルドでは未参照のため import 自体も
// 同 feature でゲートし、未使用 import 警告を避ける。
#[cfg(feature = "internal-diagnostics")]
use crate::nvrtc::compile_ptx;

/// naive GEMM カーネル起動 1 回あたりのブロック次元（16x16 = 256 スレッド）。
///
/// PoC-v2-3（`cuda/mod.rs:174`）と同じ値を踏襲する。tiled 版の
/// `kernels::TILE`（32x32。[`TILED_BLOCK_DIM`]）とは独立したパラメータであり、
/// 共有メモリを使わない naive カーネルの `__shared__` 配列サイズ制約は受けない。
const NAIVE_BLOCK_DIM: (u32, u32, u32) = (16, 16, 1);

/// tiled f16 GEMM（[`CudaGemm::run_tiled_f16`]）カーネル起動 1 回あたりの
/// ブロック次元。**イシュー #1032 以降 f16 専用**（f32 tiled 系は
/// [`TILED_F32_BLOCK_DIM`] へ分離。f16 は本イシューのスコープ外）。
///
/// `kernels::TILE` x `kernels::TILE` に固定する必要がある（カーネル内
/// `__shared__ __half as_tile[TILE][TILE]` 等はブロック内スレッド数と
/// 1:1 対応するコンパイル時定数のため、ここがずれるとタイル境界外の
/// スレッドが共有メモリを書かない一方でロード先が欠落し誤った積和になる）。
const TILED_BLOCK_DIM: (u32, u32, u32) = (kernels::TILE, kernels::TILE, 1);

/// tiled f32 GEMM（[`CudaGemm::run_tiled_f32`]／
/// [`CudaGemm::run_tiled_bias_act_f32`]。イシュー #1032 レジスタブロッキング
/// 刷新版）カーネル起動 1 回あたりのブロック次元（16x16 = 256 スレッド）。
///
/// `kernels::TILED_F32_THREADS_X` x `kernels::TILED_F32_THREADS_Y` に
/// 固定する必要がある（各スレッドが `TILED_F32_TM` x `TILED_F32_TN` 出力
/// を担当するレジスタブロッキング構成のため、旧 [`TILED_BLOCK_DIM`] の
/// ような「ブロック次元＝タイル一辺」の 1:1 対応ではなく、
/// [`tiled_f32_launch_config`] がタイル一辺（`TILED_F32_BM`/`BN`）と
/// ブロック次元を別々に扱う。`kernels.rs` の
/// `tiled_f32_constants_satisfy_thread_and_tile_invariants` テストが
/// この整合を検査する）。
const TILED_F32_BLOCK_DIM: (u32, u32, u32) = (
    kernels::TILED_F32_THREADS_X,
    kernels::TILED_F32_THREADS_Y,
    1,
);

/// WMMA TF32 GEMM カーネル起動 1 回あたりのブロック次元（128 スレッド = 4 warp、
/// `kernels::WMMA_TF32_THREADS` を 1 次元ブロックとして起動する）。
///
/// `kernels::WMMA_TF32_F32` は `blockDim.x`（線形スレッド ID）から warp を
/// `warp_id = tid / 32` で導出し、2x2 warp グリッド（`warp_id / 2`／`warp_id % 2`）
/// へマップする実装のため、ここが `kernels::WMMA_TF32_THREADS` とずれると
/// 一部 warp が欠落し誤った積和・共有メモリロード漏れが起きる（`TILED_BLOCK_DIM`
/// と同じ「ホスト側ブロック次元とカーネル内定数の 1:1 対応」契約）。
const WMMA_TF32_BLOCK_DIM: (u32, u32, u32) = (kernels::WMMA_TF32_THREADS, 1, 1);

/// WMMA TF32 opt（共有メモリ・タイル最適化版。TASK-11.1d・#63）カーネル
/// 起動 1 回あたりのブロック次元（128 スレッド = 4 warp、
/// `kernels_wmma_opt::WMMA_TF32_OPT_THREADS` を 1 次元ブロックとして
/// 起動する）。[`WMMA_TF32_BLOCK_DIM`] と偶然同じ値（128）だが、opt 側は
/// warp あたり fragment 2×2 個（レジスタブロッキング）を担当する点が
/// 基本版と異なる独立した契約であるため、値を共有せず専用定数として
/// 分離する（`kernels_wmma_opt.rs` 冒頭ドキュメントコメント「タイル構成」
/// 参照）。
const WMMA_TF32_OPT_BLOCK_DIM: (u32, u32, u32) = (kernels_wmma_opt::WMMA_TF32_OPT_THREADS, 1, 1);

/// WMMA TF32 opt-staged（cp.async 多段パイプライン・fragment 先読み。
/// イシュー #500）カーネル起動 1 回あたりのブロック次元。
/// [`WMMA_TF32_OPT_BLOCK_DIM`] と同じ理由（`kernels_wmma_opt.rs` 冒頭
/// ドキュメンテーションコメント参照）で専用定数として分離する
/// （`kernels_wmma_opt::WMMA_TF32_STAGED_THREADS` と偶然同じ値 128）。
const WMMA_TF32_STAGED_BLOCK_DIM: (u32, u32, u32) =
    (kernels_wmma_opt::WMMA_TF32_STAGED_THREADS, 1, 1);

/// `swizzle::SWIZZLE_APPLY_MIN_M_BLOCKS`/`SWIZZLE_APPLY_MIN_N_BLOCKS` は
/// f16 `mma.sync` 経路のブロックタイル（64×128）から導出された定数
/// （`gemm_mma.rs` 冒頭の同型 `const _: () = assert!(...)` 参照）であり、
/// TF32 opt-staged のブロックタイル（64×64。`WMMA_TF32_STAGED_BLOCK_M/N`）
/// からの再導出値とは一致しない（N 方向: `4096/64=64` に対し定数は 32）。
/// `should_apply_swizzle`（`swizzle.rs`）の実効判定は正方形条件
/// （`m == n && m >= SWIZZLE_APPLY_MIN_SQUARE_DIM`）が成立すれば軸別
/// ブロック数下限・総タイル数下限は自動的に成立する冗長条件（`swizzle.rs::
/// should_apply_swizzle` ドキュメンテーションコメント「呼び出し元が
/// `mma_launch_config` と同一の `div_ceil`〜」節参照）ため、TF32 staged の
/// より細かいブロックタイル（64×64）から導出される軸別ブロック数は f16 の
/// 共有定数を**必ず上回る**（`4096/64=64 >= 64`・`4096/64=64 >= 32`）。
/// 厳密な等式ではなく不等式で検証するのはこの理由による（イシュー #856。
/// `gemm_mma.rs` の等式 assert と異なる形になる根拠を明記する）。
const _: () = assert!(
    4096 / kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_M >= crate::swizzle::SWIZZLE_APPLY_MIN_M_BLOCKS
        && 4096 / kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_N
            >= crate::swizzle::SWIZZLE_APPLY_MIN_N_BLOCKS
        && crate::swizzle::SWIZZLE_APPLY_MIN_K == 4096
        && crate::swizzle::SWIZZLE_APPLY_MIN_SQUARE_DIM == 4096,
    "swizzle::SWIZZLE_APPLY_MIN_M_BLOCKS/SWIZZLE_APPLY_MIN_N_BLOCKS が WMMA_TF32_STAGED_BLOCK_M/N \
     から導出される M=N=K=4096 相当のブロック数を上回ってしまっています（TF32 staged 側の \
     should_apply_swizzle 判定が想定より狭くなる）。swizzle.rs／WMMA_TF32_STAGED_BLOCK_M/N を \
     確認してください"
);

thread_local! {
    /// [`CudaGemm::run_tiled_bias_act_f32`] が実際に GPU カーネルを起動した
    /// 回数（イシュー #599）。
    ///
    /// `ops.rs::CudaBackendOps::gemm_bias_act` の経路選択（融合 vs
    /// `fandhe_ai_tensor_core::backend_ops::BackendOps::gemm_bias_act` デフォルト実装の
    /// 非融合 3 段合成）が実際に融合カーネルへ到達しているかを、実機なしの
    /// 単体テスト（`ops.rs` 内 `#[cfg(test)]`）が検証するための可観測点。
    /// テスト専用の計測であり公開 API の意味論・数値契約には一切影響しない。
    /// `m == 0 || n == 0`（no-op）・`k == 0`（ホスト側で直接 epilogue のみ
    /// 計算し GPU 起動を回避する分岐。[`CudaGemm::run_tiled_bias_act_f32`]
    /// 参照）の場合はカーネルを起動しないためカウントしない。
    ///
    /// **スレッドローカルにする理由（codex-review 指摘・PR #688）**: `static
    /// AtomicU64`（プロセス全体共有）だと `cargo test` 既定の並列実行下で
    /// 「`before` 読み取り〜`gemm_bias_act` 呼び出し〜`after` 読み取り」の間に
    /// 別スレッドで実行中の別テストが同じ融合カーネルを起動すると、当該呼び
    /// 出しが実際には融合経路を通らなくても `after > before` が偶然成立し
    /// うる（偽陽性）。Rust の既定テストハーネストは各テスト関数の実行を
    /// 単一スレッド内で完結させ、同一スレッド上で複数テストが同時に走る
    /// ことはない（スレッドプールがテストをスレッド間で使い回すのは逐次的）
    /// ため、カウンタをスレッドローカルにすれば「呼び出し元スレッドが実際に
    /// 起動した回数」だけを観測でき、他スレッドで並走する別テストの起動が
    /// 混入しない（直列化やプロセス全体 Mutex を要さない、呼び出し単位の
    /// 観測フック）。
    pub(crate) static BIAS_ACT_FUSED_LAUNCH_COUNT: Cell<u64> = const { Cell::new(0) };

    /// `ops.rs::CudaBackendOps::gemm` が `crate::precision::tf32_gemm_enabled()`
    /// opt-in 時に [`CudaGemm::run_wmma_tf32`] へ実際にルーティングした回数
    /// （イシュー #1042）。`BIAS_ACT_FUSED_LAUNCH_COUNT` と同型の可観測点で、
    /// 実機なしの単体テストが opt-in フラグの分岐（TF32 経路 vs 既定の
    /// `run_tiled_f32`）を検証するために使う。スレッドローカルにする理由も
    /// 同上（並列テスト間の偽陽性混入を避ける）。
    pub(crate) static TF32_OPTIN_GEMM_LAUNCH_COUNT: Cell<u64> = const { Cell::new(0) };

    /// `run_tiled_f32`／`launch_tiled_f32`／`launch_tiled_f32_resident` の
    /// 3 入口が [`tiled_f32_kernel_kind`] の判定で
    /// [`TiledF32Kernel::Pipeline`] 側（cp.async 3 stage パイプライン。
    /// #1033・#1137 で本番結線）へ実際にルーティングした回数。
    /// `TF32_OPTIN_GEMM_LAUNCH_COUNT` と同型の可観測点で、実機なしの単体
    /// テストが形状条件付き分岐（整列形状 → pipeline／非整列形状 →
    /// classic）を検証するために使う。スレッドローカルにする理由も同上
    /// （並列テスト間の偽陽性混入を避ける）。
    pub(crate) static TILED_PIPELINE_LAUNCH_COUNT: Cell<u64> = const { Cell::new(0) };

    /// `TILED_PIPELINE_LAUNCH_COUNT` のうち、実際に 128×64 側
    /// （[`TiledPipelineTile::Bm128Bn64`]。[`tiled_pipeline_tile_kind`]
    /// の形状条件付き選択）へルーティングした回数（イシュー #1344）。
    /// `TILED_PIPELINE_128X64_PRODUCTION_ENABLED` が `false` の既定状態
    /// では常に 0 のまま増加しない（第 2 スロットが常に `None` のため）。
    pub(crate) static TILED_PIPELINE_128X64_LAUNCH_COUNT: Cell<u64> = const { Cell::new(0) };

    /// VJP 専用 NT/TN 転置入口（`run_tiled_f32_nt`／`run_tiled_f32_tn`／
    /// `launch_tiled_f32_resident_nt`。イシュー #1214）が実際に GPU 側
    /// smem 転置カーネル（`transpose_smem_f32`）へ起動した回数。
    /// `TILED_PIPELINE_LAUNCH_COUNT` と同型の可観測点で、実機なしの単体
    /// テストが「NT/TN 判定が効いて `ops.rs::GEMM_HOST_REPACK_COUNT` の
    /// `contiguous()` フォールバックを通っていないこと」を検証するために
    /// 使う。スレッドローカルにする理由も同上（並列テスト間の偽陽性混入
    /// を避ける）。
    pub(crate) static GEMM_TRANSPOSED_ENTRY_LAUNCH_COUNT: Cell<u64> = const { Cell::new(0) };

    /// `ops.rs::CudaBackendOps::gemm` が `crate::precision::gemm_precision()`
    /// が [`crate::precision::CudaGemmPrecision::Tf32x3`] のとき
    /// [`crate::gemm_mma_tf32x3::CudaMmaTf32x3Gemm::run_tf32x3`] へ実際に
    /// ルーティングした回数（イシュー #1355）。`TF32_OPTIN_GEMM_LAUNCH_
    /// COUNT` と同型の可観測点で、実機なしの単体テストが 3 モード分岐
    /// （`Fp32Strict`／`Tf32`／`Tf32x3`）を検証するために使う。スレッド
    /// ローカルにする理由も同上（並列テスト間の偽陽性混入を避ける）。
    pub(crate) static TF32X3_OPTIN_GEMM_LAUNCH_COUNT: Cell<u64> = const { Cell::new(0) };
}

// ---------------------------------------------------------------------
// イシュー #2109: N=256 GEMM 起動固定費の診断カウンタ
// ---------------------------------------------------------------------
//
// 役割: `run_f32_kernel`（`run_tiled_f32`・`ops.rs::gemm_fp32_strict` の
// NN 経路が到達する本番 1 反復）が 1 回の GEMM で踏む driver 境界の
// 回数（capture 排他スコープ・H2D・プール確保・カーネル起動・D2H・
// stream 同期）を数える。`gemm_small_launch_cost_diag_tests`（`lib.rs` の
// `#[cfg(test)]` 兄弟モジュール）と `diagnostics::gemm_launch_counters_*`
// （`internal-diagnostics` feature 限定）から読まれる。
//
// cfg 規約（#2299 の 2 層方針）: 実体は `any(test, internal-diagnostics)`
// 限定。それ以外のビルドでは増分ヘルパーが空の `#[inline(always)]` 関数
// となり、既定ビルドの生成コードに何も残らない（呼び出し側に cfg を
// 散らさないための設計）。
//
// kernel_launches の対象（#4621 で拡張）: `run_f32_kernel`・
// `launch_tiled_f32_resident`・`launch_tiled_f32_resident_nt`（常駐 A 経路。
// `gemm_device` が経由）の本体起動成功回数。`launch_tiled_f32`（bench 向け）・
// bias_act 融合（`BIAS_ACT_FUSED_LAUNCH_COUNT` で別観測）・転置／staging・
// WMMA/MMA は数えない。
//
// 観測できない範囲: cudarc 内部の `cuEventCreate`／`cuEventDestroy`・
// `cuMemAllocAsync`／`cuMemFreeAsync`・`cuCtxGetCurrent` は本カウンタの
// 対象外（`docs/perf/cuda-gemm-small-launch-cost.md` の理論数表と
// nsys の任意計測で補う）。readback の宛先確保方式の帰属検証は #2107 の
// 担当であり、本カウンタは D2H を 1 区間として数えるだけである。

/// 診断カウンタのスナップショット（[`gemm_launch_diag_snapshot`]）。
#[cfg(any(test, feature = "internal-diagnostics"))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct GemmLaunchDiagCounters {
    /// `CudaGemm::with_driver_call` に入った回数。
    pub driver_call_scopes: u64,
    /// `upload_h2d_new` の成功回数。
    pub h2d_calls: u64,
    /// H2D の総バイト数。
    pub h2d_bytes: u64,
    /// プールからの出力バッファ確保回数。
    pub pool_allocs: u64,
    /// カーネル起動（`launch`）の成功回数。
    /// `run_f32_kernel`・`launch_tiled_f32_resident`・`launch_tiled_f32_resident_nt` の
    /// 本体起動成功回数（#4621 で常駐 A 経路へ拡張）。bias_act 融合・転置・staging・
    /// WMMA/MMA・`launch_tiled_f32` は数えない。
    pub kernel_launches: u64,
    /// `memory::readback`（D2H）の成功回数。
    pub d2h_calls: u64,
    /// D2H の総バイト数。
    pub d2h_bytes: u64,
    /// `readback_with` 内で実行された `synchronize` の成功回数（同期箇所で計上）。
    pub stream_syncs: u64,
    /// pinned ステージングの `as_slice`／`as_mut_slice` が内部で呼ぶ `event.synchronize()` の回数
    /// （イシュー #4376。PR #4470 レビュー指摘）。`stream_syncs`（明示のストリーム同期）とは別軸で、
    /// 呼び出し回数を数える。ストリーム同期後の呼び出しは完了済み event を待つだけで実ブロッキング待ちは
    /// 起きない（呼び出し回数と実待ちを区別するため別カウンタにする）。
    pub event_syncs: u64,
    /// `MemoryOps::upload`（`CudaMemory::upload_inner`）の成功回数（イシュー #3250）。
    /// `h2d_calls`（`upload_h2d_new`＝ホスト入力 GEMM の転送）とは別経路なので別に数える。
    pub mem_uploads: u64,
    /// `CudaMemory::alloc_zeroed_inner` の成功回数と、永続ワークスペース（MSE partial・GEMM device
    /// workspace）の grow 回数（イシュー #3252。学習チェーン窓内の確保 0 の断言用。
    /// `numel > 0` の確保だけを数える）。
    pub mem_allocs: u64,
}

// 差分計算は診断テスト専用（`internal-diagnostics` 単独ビルドでは
// crate 外の入口が生値を返すだけで使わない）ため `cfg(test)` に限る。
#[cfg(test)]
impl GemmLaunchDiagCounters {
    /// `self - earlier`（各フィールド `saturating_sub`）。
    pub(crate) fn since(self, earlier: Self) -> Self {
        Self {
            driver_call_scopes: self
                .driver_call_scopes
                .saturating_sub(earlier.driver_call_scopes),
            h2d_calls: self.h2d_calls.saturating_sub(earlier.h2d_calls),
            h2d_bytes: self.h2d_bytes.saturating_sub(earlier.h2d_bytes),
            pool_allocs: self.pool_allocs.saturating_sub(earlier.pool_allocs),
            kernel_launches: self.kernel_launches.saturating_sub(earlier.kernel_launches),
            d2h_calls: self.d2h_calls.saturating_sub(earlier.d2h_calls),
            d2h_bytes: self.d2h_bytes.saturating_sub(earlier.d2h_bytes),
            stream_syncs: self.stream_syncs.saturating_sub(earlier.stream_syncs),
            event_syncs: self.event_syncs.saturating_sub(earlier.event_syncs),
            mem_uploads: self.mem_uploads.saturating_sub(earlier.mem_uploads),
            mem_allocs: self.mem_allocs.saturating_sub(earlier.mem_allocs),
        }
    }
}

#[cfg(any(test, feature = "internal-diagnostics"))]
thread_local! {
    /// 呼び出しスレッド上の診断カウンタ。スレッドローカルにする理由は
    /// 既存の `*_LAUNCH_COUNT` と同じ（`cargo test` の並列実行で他テストの
    /// 起動が混入しないようにするため）。
    static GEMM_LAUNCH_DIAG: Cell<GemmLaunchDiagCounters> =
        const { Cell::new(GemmLaunchDiagCounters {
            driver_call_scopes: 0,
            h2d_calls: 0,
            h2d_bytes: 0,
            pool_allocs: 0,
            kernel_launches: 0,
            d2h_calls: 0,
            d2h_bytes: 0,
            stream_syncs: 0,
            event_syncs: 0,
            mem_uploads: 0,
            mem_allocs: 0,
        }) };
}

/// 現スレッドの診断カウンタを読む。
#[cfg(any(test, feature = "internal-diagnostics"))]
pub(crate) fn gemm_launch_diag_snapshot() -> GemmLaunchDiagCounters {
    GEMM_LAUNCH_DIAG.with(|c| c.get())
}

/// 現スレッドの診断カウンタを 0 へ戻す。
#[cfg(any(test, feature = "internal-diagnostics"))]
pub(crate) fn gemm_launch_diag_reset() {
    GEMM_LAUNCH_DIAG.with(|c| c.set(GemmLaunchDiagCounters::default()));
}

#[cfg(any(test, feature = "internal-diagnostics"))]
fn gemm_launch_diag_update(f: impl FnOnce(&mut GemmLaunchDiagCounters)) {
    GEMM_LAUNCH_DIAG.with(|c| {
        let mut v = c.get();
        f(&mut v);
        c.set(v);
    });
}

#[cfg(any(test, feature = "internal-diagnostics"))]
#[inline]
fn diag_count_driver_scope() {
    gemm_launch_diag_update(|c| c.driver_call_scopes += 1);
}
#[cfg(not(any(test, feature = "internal-diagnostics")))]
#[inline(always)]
fn diag_count_driver_scope() {}

#[cfg(any(test, feature = "internal-diagnostics"))]
#[inline]
fn diag_count_h2d(bytes: usize) {
    gemm_launch_diag_update(|c| {
        c.h2d_calls += 1;
        c.h2d_bytes += bytes as u64;
    });
}
#[cfg(not(any(test, feature = "internal-diagnostics")))]
#[inline(always)]
fn diag_count_h2d(_bytes: usize) {}

#[cfg(any(test, feature = "internal-diagnostics"))]
#[inline]
fn diag_count_pool_alloc() {
    gemm_launch_diag_update(|c| c.pool_allocs += 1);
}
#[cfg(not(any(test, feature = "internal-diagnostics")))]
#[inline(always)]
fn diag_count_pool_alloc() {}

#[cfg(any(test, feature = "internal-diagnostics"))]
#[inline]
fn diag_count_kernel_launch() {
    gemm_launch_diag_update(|c| c.kernel_launches += 1);
}
#[cfg(not(any(test, feature = "internal-diagnostics")))]
#[inline(always)]
fn diag_count_kernel_launch() {}

/// D2H（`memory::readback_with` の成功。全 readback 経路の共通出口で数える）だけを数える。同期回数は
/// [`diag_count_stream_sync`] が同期の実行箇所（`memory.rs::readback_with`）で
/// 別途数えるため、ここでは `stream_syncs` を触らない（固定 +1 の推定を排除）。
#[cfg(any(test, feature = "internal-diagnostics"))]
#[inline]
pub(crate) fn diag_count_readback(bytes: usize) {
    gemm_launch_diag_update(|c| {
        c.d2h_calls += 1;
        c.d2h_bytes += bytes as u64;
    });
}
#[cfg(not(any(test, feature = "internal-diagnostics")))]
#[inline(always)]
pub(crate) fn diag_count_readback(_bytes: usize) {}

/// `MemoryOps::upload`（`memory.rs::upload_inner`。常駐入力の H2D。イシュー #3250）の成功を数える。
#[cfg(any(test, feature = "internal-diagnostics"))]
#[inline]
pub(crate) fn diag_count_mem_upload() {
    gemm_launch_diag_update(|c| c.mem_uploads += 1);
}
#[cfg(not(any(test, feature = "internal-diagnostics")))]
#[inline(always)]
pub(crate) fn diag_count_mem_upload() {}

/// デバイス確保（`CudaMemory::alloc_zeroed_inner` の `numel > 0` 成功と、永続ワークスペースの
/// grow）を数える（イシュー #3252。`diag_count_mem_upload` と同じ形・同じ cfg ゲート）。
#[cfg(any(test, feature = "internal-diagnostics"))]
#[inline]
pub(crate) fn diag_count_mem_alloc() {
    gemm_launch_diag_update(|c| c.mem_allocs += 1);
}
#[cfg(not(any(test, feature = "internal-diagnostics")))]
#[inline(always)]
pub(crate) fn diag_count_mem_alloc() {}

/// `CudaStream::synchronize` の成功を実行箇所で数える（`memory.rs::readback_with`
/// の各同期直後から呼ぶ）。
#[cfg(any(test, feature = "internal-diagnostics"))]
#[inline]
pub(crate) fn diag_count_stream_sync() {
    gemm_launch_diag_update(|c| c.stream_syncs += 1);
}
#[cfg(not(any(test, feature = "internal-diagnostics")))]
#[inline(always)]
pub(crate) fn diag_count_stream_sync() {}

/// pinned ステージング経由の `event.synchronize()`（`HostStaging::as_slice`／`as_mut_slice`）の
/// 呼び出しを数える（`stream_syncs` には含めない。イシュー #4376）。
#[cfg(any(test, feature = "internal-diagnostics"))]
#[inline]
pub(crate) fn diag_count_event_sync() {
    gemm_launch_diag_update(|c| c.event_syncs += 1);
}
#[cfg(not(any(test, feature = "internal-diagnostics")))]
#[inline(always)]
pub(crate) fn diag_count_event_sync() {}

/// dW のデバイス入力 GEMM がどちらのオペランドを転置して実体化するか
/// （[`CudaGemm::launch_gemm_dw_device`]。イシュー #3223）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DwDeviceKind {
    /// `a` が転置格納（`xᵀ @ g` の標準形）。`a` を転置して GEMM する。
    Tn,
    /// `b` が転置格納。`b` を転置して GEMM する。
    Nt,
}

/// デバイス入力 GEMM 入口専用の永続ワークスペース（`CudaGemm::device_workspace`）。
/// `transposed` は転置の出力、`staged` は cp.async 整列のための直接オペランドの
/// コピー先。いずれも offset 0 から使い、必要長を超えるときだけ作り直す。
#[derive(Default)]
pub(crate) struct GemmDeviceWorkspace {
    transposed: Option<CudaSlice<f32>>,
    staged: Option<CudaSlice<f32>>,
}

/// naive／tiled GEMM カーネル（f32/f16 各 2 種）のコンパイル済みハンドルを保持する。
///
/// `stream` は [`CudaDevice`] から `Arc` クローンで受け取る（`device.rs` の
/// 共有契約どおり）。`new` 時に 4 カーネルを一括コンパイルするのは、
/// `nvrtc::compile_ptx` の呼び出し契約「`Box::leak` によるアーキテクチャ
/// 文字列リークはデバイスあたり定数回に限る」を守るためであり、
/// `run_naive_*`／`run_tiled_*` 呼び出しのたびに再コンパイルしない。
pub struct CudaGemm {
    stream: Arc<CudaStream>,
    /// 構築元 `CudaDevice` の ordinal（イシュー #1349・codex-review P0
    /// 指摘・PR #1390 是正）。`with_driver_call`（本 impl 内で下部に定義）
    /// が `context_cache::begin_driver_call` を呼ぶ際のキーとして使う。
    /// `run_naive_f32`／`run_tiled_f32` 等の公開低レベル API は
    /// `CudaBackendOps`（`ops.rs`）の `with_driver_call` 経由の場合と
    /// crate 外から `CudaGemm::new` を直接構築して呼ばれる場合の両方が
    /// あるため、driver 呼び出し（H2D／カーネル起動／D2H／解放）自体を
    /// この構造体側でも capture 排他へ参加させ、`ops.rs` を経由しない
    /// 直接呼び出しが SGD capture の drain／拒否を迂回できないようにする
    /// （codex-review 指摘: 公開低レベル演算が capture 排他に参加しない
    /// 欠陥）。`ops.rs` 経由の呼び出しは外側の `with_driver_call` と
    /// 二重に排他区間へ入るが、`begin_driver_call` は同一スレッドからの
    /// 再入を拒否しない設計（`context_cache::begin_driver_call` doc
    /// コメント「別スレッドの呼び出しは...」節参照。capture 中の拒否は
    /// 別スレッドのみが対象）のため、二重の排他は安全側の重複であり
    /// 挙動を変えない。
    ordinal: usize,
    /// 出力バッファのサイズクラス別プール（イシュー #1020・REQ-14）。
    /// `run_f32_kernel`／`run_tiled_bias_act_f32` の `alloc_zeros::<f32>`
    /// 直接呼び出しを置換する（`crate::pool` モジュール冒頭参照）。
    /// `context_cache::cached_allocator` 経由で `device` の
    /// `CudaContext` 単位のプロセスワイドプールを共有するため、
    /// `CudaGemm` の複数インスタンス（`new_with_tf32_staged_swizzle`
    /// 等の診断用変種を含む）が同一 `device`（＝同一 ordinal かつ
    /// 同一 `CudaContext`）から構築されれば同じプール状態を共有する。
    /// ordinal だけでなく context の同一性も一致条件に含めるのは、
    /// `CudaDevice::new` が公開関数のため同一 ordinal でも異なる
    /// `CudaContext` を持つ複数インスタンスが作られうるため
    /// （`context_cache.rs::ContextKey` のドキュメントコメント参照。
    /// codex-review 指摘。イシュー #1020 PR #1061）。
    allocator: Arc<CudaAllocator>,
    /// H2D pinned staging（イシュー #1585。`crate::host_staging` モジュール
    /// 「H2D 用ステージング」節）の opt-in キャッシュ。`run_f32_kernel`
    /// 等の各 `run_*`／`launch_*` 系が `clone_htod` 直呼びの代わりに
    /// `host_staging::upload_new` へ渡す。`memory.rs::CudaMemory::
    /// h2d_staging` と同じ「インスタンス単位キャッシュ」契約（`Arc<Mutex<_>>`
    /// で `Clone` は同一キャッシュ系列への参照複製）。フラグ OFF（既定）
    /// 時は本フィールドを一切参照しない。
    h2d_staging: Arc<Mutex<H2dStagingCache>>,
    /// デバイス入力 GEMM 入口（`launch_gemm_dw_device`／
    /// `launch_gemm_dinput_device`。イシュー #3223）専用の永続ワークスペース。
    /// 転置中間バッファと cp.async 整列用の staging を grow-only で保持し、
    /// プール（[`PooledCudaHandle`]）へは返さない。`PooledCudaHandle` は drop 時に
    /// ストリーム順序なしでプールへ戻るため、同期を外した入口で使うと
    /// 「GEMM が読み終える前に別処理へ再利用される」race になる
    /// （設計判断 A。`docs/train-step-resident-parts-design.md` §6 案 (iii)）。
    /// 起動を積み終えるまで `Mutex` を保持し、スレッド間共有でも 1 本の
    /// ストリーム上で順序が崩れないようにする。
    device_workspace: Mutex<GemmDeviceWorkspace>,
    /// `device_workspace` の grow（旧 `CudaSlice` の drop）回数（イシュー #3260 codex P0）。
    /// 学習 step 全体の Graph はこのワークスペースのアドレスを焼き込むため、grow 後は
    /// 旧 Graph を再生してはならない。`SegmentKey::config_key` に畳み込み、再生直前に
    /// `with_workspace_epoch` でワークスペース mutex 下で再確認する。
    workspace_epoch: std::sync::atomic::AtomicU64,
    naive_f32: CudaFunction,
    naive_f16: CudaFunction,
    tiled_f32: CudaFunction,
    tiled_f16: CudaFunction,
    /// イシュー #599 で追加。GEMM epilogue（bias 加算・activation）を融合
    /// した tiled GEMM（`kernels::TILED_BIAS_ACT_F32`）のコンパイル済み
    /// ハンドル。`tiled_f32` と異なり `#include` を使わない・compute
    /// capability を問わない点は同じ（naive/tiled 4 カーネルと同様、失敗
    /// しうる環境が広い WMMA(TF32) 系より狭いため `Option` 化しない）。
    tiled_bias_act_f32: CudaFunction,
    /// TASK-11.1c（#62）で追加。WMMA（Tensor Core）を用いた TF32 GEMM
    /// （`kernels::WMMA_TF32_F32`）のコンパイル済みハンドル。#61（f16 WMMA
    /// GEMM）が本 PR 時点で未マージのため、WMMA 共通基盤（NVRTC コンパイル・
    /// 起動 API の骨格）はこのフィールドと共に本イシューで最小実装した
    /// （イシュー #62 実装計画 2 節「安全側の判断」）。
    ///
    /// `Option` にする理由（レビュー指摘 #62）: `WMMA_TF32_F32` は
    /// `#include <mma.h>`（NVRTC の include パス解決が必要）と compute
    /// capability 8.0 以降を要求し、naive/tiled の 4 カーネル（`#include`
    /// を使わず全 compute capability で成立）より失敗しうる環境が広い。
    /// `new` 内でこのコンパイルを `?` により早期 return させると、
    /// WMMA 経路のコンパイル失敗だけで naive/tiled 4 カーネルまで
    /// `CudaGemm::new` ごと使用不能になる回帰を招く。`None` は
    /// コンパイル・ロード失敗を表し、`wmma_tf32_error` に detail を保持
    /// して `run_wmma_tf32` 呼び出し時にのみ `CudaError::WmmaUnavailable`
    /// として表面化させる。
    wmma_tf32: Option<CudaFunction>,
    /// `wmma_tf32` が `None` の場合の失敗理由（`Display` 済み文字列）。
    /// `CudaError`（`Compile`/`Driver` 等）は `Clone` を実装しないため、
    /// `run_wmma_tf32` から再送出できるよう文字列化して保持する。
    wmma_tf32_error: Option<String>,
    /// TASK-11.1d（#63）で追加。共有メモリ・タイル最適化版 WMMA(TF32)
    /// カーネル（`kernels_wmma_opt::wmma_tf32_f32_opt_source()`）のコンパイル済み
    /// ハンドル。`wmma_tf32`（基本版）と同じ理由（`#include <mma.h>` の
    /// include パス解決・compute capability 8.0 以降を要求し、失敗しうる
    /// 環境が広い）で `Option` にし、コンパイル失敗を `new` の早期 return
    /// に合流させない。`run_wmma_tf32` はこちらが `Some` なら優先的に使い、
    /// `None` なら `wmma_tf32`（基本版）へ自動フォールバックする
    /// （`kernels_wmma_opt.rs` 冒頭ドキュメントコメント「公開 API への
    /// 影響」参照）。
    wmma_tf32_opt: Option<CudaFunction>,
    /// `wmma_tf32_opt` が `None` の場合の失敗理由。`wmma_tf32_error` と
    /// 同じ理由で文字列化して保持する（`run_wmma_tf32` は基本版が利用可能な
    /// 限りこの detail を表面化させないが、[`Self::wmma_tf32_opt_error`]
    /// 経由でテスト・呼び出し側が参照できる。基本版も失敗している場合は
    /// `wmma_tf32_error` の detail が `CudaError::WmmaUnavailable` として
    /// 表面化する）。
    wmma_tf32_opt_error: Option<String>,
    /// イシュー #500 で追加。`kernels_wmma_opt::wmma_tf32_f32_staged_source()`
    /// （cp.async 多段パイプライン・fragment 先読みを WMMA TF32 経路へ
    /// 横展開したカーネル）のコンパイル済みハンドル。`wmma_tf32_opt` と
    /// 同じ理由（`#include <mma.h>` の解決・compute capability 8.0 以降
    /// 要求）で `Option` にし、コンパイル失敗を `new` の早期 return に
    /// 合流させない。`run_wmma_tf32` はこちらが `Some` かつ cp.async 16
    /// バイト整列条件（`n % 4 == 0 && k % 4 == 0`）を満たす場合に最優先で
    /// 使い、いずれかが成立しなければ `wmma_tf32_opt`（既存 opt 版）→
    /// `wmma_tf32`（基本版）の順にフォールバックする（3 段選択。
    /// `kernels_wmma_opt.rs` 冒頭ドキュメントコメント「TF32 opt-staged」
    /// 節参照）。
    wmma_tf32_staged: Option<CudaFunction>,
    /// `wmma_tf32_staged` が `None` の場合の失敗理由。`wmma_tf32_opt_error`
    /// と同じ理由で文字列化して保持する。
    wmma_tf32_staged_error: Option<String>,
    /// イシュー #856。GB10 実機 A/B（2026-08-22・§7.4.1 サイズ条件付き
    /// 新基準で採用: 4096 で ×1.54・512〜2048 劣化 5% 以内。
    /// `docs/perf/cuda-gemm-swizzle-ab.md` §7.6/§7.7.6 参照）を根拠に
    /// `gemm_mma.rs::CudaMmaGemm::mma_f16_swizzle`（イシュー #782）と
    /// 同型のサイズ条件付き適用機構を `wmma_tf32_staged` へ追加結線した
    /// swizzle 変種ハンドル。`Some(_)` は [`new`](Self::new) が
    /// `wmma_tf32_staged` のコンパイルに成功し、かつ `device.
    /// multiprocessor_count()` の実測に成功した場合（`run_wmma_tf32`／
    /// `launch_wmma_tf32` の staged 分岐は形状ごとに
    /// [`Self::should_launch_wmma_tf32_staged_swizzle`] で本フィールドと
    /// `wmma_tf32_staged`（base）のいずれを起動するか判定する）。`None` は
    /// `wmma_tf32_staged` 自体が `None`（staged 経路が使用不能）、SM 数が
    /// 取得できなかった場合、または変種コンパイルが失敗した場合
    /// （fail-soft。理由は [`Self::wmma_tf32_staged_swizzle_unavailable_reason`]
    /// 参照）のいずれか。
    wmma_tf32_staged_swizzle: Option<CudaFunction>,
    /// [`Self::wmma_tf32_staged_swizzle`] に適用したグルーピング幅
    /// （`swizzle::select_swizzle_group_width`。`examples/cuda_floor_bench.rs`
    /// の起動時診断が可観測にするために使う。`gemm_mma.rs::
    /// CudaMmaGemm::swizzle_group_width` と同型）。
    wmma_tf32_staged_swizzle_group_width: Option<u32>,
    /// [`new`](Self::new) が `wmma_tf32_staged`（base）のコンパイルに成功し
    /// SM 数実測にも成功したにもかかわらず、swizzle 変種のソース生成・
    /// NVRTC コンパイルに失敗した場合の理由文字列（`wmma_tf32_staged_error`
    /// と同型の fail-soft 方針。base の可用性へは波及させない）。
    wmma_tf32_staged_swizzle_error: Option<String>,
    /// イシュー #1033。`kernels_tiled_pipeline::tiled_pipeline_f32_source()`
    /// （cp.async 多段パイプラインを Tensor Core 不使用の FP32 SIMT 経路へ
    /// 移植した変種カーネル。既定 3 stage）のコンパイル済みハンドル。
    /// `wmma_tf32` 系と同じ理由（cp.async は Ampere〈sm_80〉以降限定で
    /// naive/tiled の 5 カーネルより失敗しうる環境が広い）で `Option` に
    /// し、コンパイル失敗を `new` の早期 return に合流させない
    /// （`Self::wmma_tf32` フィールドのドキュメンテーションコメントと同型
    /// の fail-soft 方針）。本イシューのスコープでは `run_tiled_f32`
    /// （既定本番経路）を置き換えず、[`CudaGemm::run_tiled_pipeline_f32`]
    /// で明示的に呼べる選択可能な変種として追加するに留める
    /// （`kernels_tiled_pipeline.rs` 冒頭コメント「位置づけ・非結線」）。
    tiled_pipeline: Option<TiledPipelineFunction>,
    /// `tiled_pipeline` が `None` の場合の失敗理由。`wmma_tf32_error` と
    /// 同じ理由で文字列化して保持する。
    tiled_pipeline_error: Option<String>,
    /// イシュー #1344。128×64×16 pipeline カーネル（`TiledPipelineTile::
    /// Bm128Bn64`）の第 2 スロット。`tiled_pipeline`（64×64。常に
    /// コンパイルされる）に加えて[`TILED_PIPELINE_128X64_PRODUCTION_ENABLED`]
    /// が `true` の場合のみ追加でコンパイルする（「置換」ではなく
    /// 「追加」意味論。#1343 が導入した単一スロット置換方式〈const `true`
    /// で 64×64 の代わりに 128×64 のみをコンパイル〉から、GB10 実機の
    /// 純カーネル時間比較（#1344）に基づく形状条件付き選択（
    /// [`tiled_pipeline_tile_kind`]）へ拡張するために追加した）。既定
    /// `false` では一切コンパイルされず常に `None`（JIT コスト・
    /// `select_tiled_f32_kernel` の分岐先とも完全不変）。診断専用の
    /// `new_with_tiled_pipeline_128x64`（`internal-diagnostics`）は本
    /// フィールドではなく従来どおり `tiled_pipeline` を直接差し替える
    /// （既存 bit 一致テスト T7〜T11 の契約を変えないため）。
    tiled_pipeline_128x64: Option<TiledPipelineFunction>,
    /// `tiled_pipeline_128x64` が `None` の場合の失敗理由。
    /// `tiled_pipeline_error` と同じ理由で文字列化して保持する。
    /// イシュー #2299: 本番経路では失敗理由を読む箇所がなく
    /// （`tiled_pipeline_128x64` の有無だけを見て分岐する）、読むのは
    /// `internal-diagnostics` feature 限定の診断経路のみのため、feature
    /// 無効時は dead code。フィールド自体を feature で gate する。
    #[cfg(feature = "internal-diagnostics")]
    tiled_pipeline_128x64_error: Option<String>,
    /// イシュー #1214。VJP 専用 NT/TN 転置入口（`run_tiled_f32_nt`／
    /// `run_tiled_f32_tn`／`launch_tiled_f32_resident_nt`）が使う GPU 側
    /// smem 転置カーネル（`kernels_transpose::transpose_smem_source_f32(false)`
    /// パディングのみ変種。`transpose.rs::CudaTranspose` とは独立の
    /// コンパイル単位・ハンドルとして本構造体に直接保持する。同一
    /// カーネルを `CudaTranspose::new`〈7 カーネル eager コンパイル・
    /// `load_function_cached` を経由しない〉から借用すると、fresh モード
    /// 初回 backward に大きな固定費が乗るため採用しない
    /// （`docs/matmul-vjp-zero-copy-decision.md` §4.3「不採用: `CudaTranspose`
    /// キャッシュ」）。転置カーネル自体は `#include` を使わず全 compute
    /// capability で成立するため通常は失敗しないが、`wmma_tf32` 系と同じ
    /// fail-soft 方針（`CudaGemm::new` の早期 return には合流させず
    /// naive/tiled 系の可用性を道連れにしない）を踏襲する。
    transpose_smem_f32: Option<CudaFunction>,
    /// `transpose_smem_f32` が `None` の場合の失敗理由。`wmma_tf32_error`
    /// と同じ理由で文字列化して保持する。
    transpose_smem_f32_error: Option<String>,
}

/// GEMM 呼び出しの `m`/`n`/`k` とホスト側スライス長の整合性を検証する。
///
/// GPU 起動前に呼ぶことで、不整合な形状値がカーネル引数（`int m, n, k`）や
/// デバイスバッファ確保サイズへそのまま渡る経路を断つ（OWASP A03。
/// `.claude/rules/security.md`「外部フォーマットパースは長さ・形状の検証を
/// 先に行う」と同じ思想を GEMM 起動入口に適用）。`backend-cpu::gemm::
/// validate_dims`（`crates/backend-cpu/src/gemm.rs:146`）と同種の検証だが、
/// 本関数はさらに「カーネル引数が C の `int`（`i32`）であること」を理由に
/// `i32::MAX` 上限チェックを追加で行う点が異なる（PoC には存在しなかった
/// 検証。上記モジュールコメント参照）。
///
/// `pub(crate)`: `tests/gemm_naive.rs` が実機非依存の単体テストとして
/// 直接呼べるよう `#[cfg(test)]` 外の通常関数として公開範囲をクレート内に
/// 限定する。
pub(crate) fn validate_gemm_dims(
    a_len: usize,
    b_len: usize,
    m: u32,
    n: u32,
    k: u32,
) -> Result<(), CudaError> {
    let m_usize = m as usize;
    let n_usize = n as usize;
    let k_usize = k as usize;

    let mk = m_usize
        .checked_mul(k_usize)
        .ok_or_else(|| CudaError::InvalidShape {
            detail: format!("m*k overflows usize: m={m}, k={k}"),
        })?;
    let kn = k_usize
        .checked_mul(n_usize)
        .ok_or_else(|| CudaError::InvalidShape {
            detail: format!("k*n overflows usize: k={k}, n={n}"),
        })?;
    // m*n はカーネル引数には現れないが、`alloc_zeros::<f32>((m*n) as usize)`
    // の確保サイズ計算（`gemm.rs::run_f32`/`run_f16`）で使うため、こちらも
    // 起動前に検証する。
    let mn = m_usize
        .checked_mul(n_usize)
        .ok_or_else(|| CudaError::InvalidShape {
            detail: format!("m*n overflows usize: m={m}, n={n}"),
        })?;

    if a_len != mk {
        return Err(CudaError::InvalidShape {
            detail: format!("a length mismatch: expected {mk} (m*k), actual {a_len}"),
        });
    }
    if b_len != kn {
        return Err(CudaError::InvalidShape {
            detail: format!("b length mismatch: expected {kn} (k*n), actual {b_len}"),
        });
    }

    // カーネル引数（`int m, int n, int k`）は C の 32bit 符号付き整数のため、
    // i32::MAX を超える値を渡すと未定義の切り詰め・符号反転が起こりうる。
    // `u32` 引数の型レベル上限（4294967295）より厳しいこの制約をここで拒否する。
    if m > i32::MAX as u32 || n > i32::MAX as u32 || k > i32::MAX as u32 {
        return Err(CudaError::InvalidShape {
            detail: format!("m/n/k must fit in i32 (kernel argument type): m={m}, n={n}, k={k}"),
        });
    }

    // Cursor Bugbot 指摘（PR #240）: `kernels.rs` の naive カーネルは
    // `row * k + p`／`p * n + col`／`row * n + col` を C の `int`（i32）
    // 算術で計算する。m/n/k 各々が i32::MAX に収まっていても、その積
    // （mk・kn・mn）が i32::MAX を超えるとインデックス計算そのものが
    // 32bit 符号付き整数の範囲でラップし、範囲外読み書きを引き起こしうる。
    // ここでは実際にカーネルが触れる最大インデックス（各積 - 1）が
    // i32 に収まることを起動前に検証する。
    if mk > i32::MAX as usize || kn > i32::MAX as usize || mn > i32::MAX as usize {
        return Err(CudaError::InvalidShape {
            detail: format!(
                "m*k, k*n, m*n must fit in i32 (kernel index arithmetic is 32bit int): \
                 m={m}, n={n}, k={k}, m*k={mk}, k*n={kn}, m*n={mn}"
            ),
        });
    }

    Ok(())
}

/// 出力バッファ `c_dev` の長さが `m*n` と一致することを検証する。
///
/// `launch_tiled_f32`／`launch_wmma_tf32`（`gemm_wmma.rs::launch_f16` も
/// 同様）は `run_*` 系と異なり出力バッファをカーネル起動側で確保せず
/// 呼び出し元から受け取るため、[`validate_gemm_dims`] が検証する
/// 「`a_len`/`b_len` が `m*k`/`k*n` と一致する」だけでは C 側の OOB
/// 書き込みを防げない。PR #349 codex-review 指摘 P0（safe な公開起動 API
/// がバッファ境界検証を省略していた）を受けて追加した、C バッファ専用の
/// 検証。`pub(crate)`: `gemm_wmma.rs::launch_f16` からも呼べるよう
/// クレート内に公開範囲を限定する。
pub(crate) fn validate_output_len(c_len: usize, m: u32, n: u32) -> Result<(), CudaError> {
    let mn = (m as usize)
        .checked_mul(n as usize)
        .ok_or_else(|| CudaError::InvalidShape {
            detail: format!("m*n overflows usize: m={m}, n={n}"),
        })?;
    if c_len != mn {
        return Err(CudaError::InvalidShape {
            detail: format!("c length mismatch: expected {mn} (m*n), actual {c_len}"),
        });
    }
    Ok(())
}

/// tiled カーネル専用の `k` 追加上限検証。
///
/// `kernels::TILED_F16`（`TILE`=32 基準）は各タイル反復で `t * TILE +
/// threadIdx.x`（`threadIdx.x` は最大 `TILE - 1`）を C の `int` 算術で計算
/// し `a_col`／`b_row` を得る。この値は `k` に近い最終タイルで最大
/// `k + TILE - 2` 程度に達しうるため、`k` が `i32::MAX - (TILE - 1)` を
/// 超えると当該算術が i32 の範囲でオーバーフローしうる（実行前ガード。
/// `validate_gemm_dims` の i32 積ガードとは独立に、tiled 固有のタイル
/// インデックス算術を保護する）。
///
/// **`kernels::TILED_F32`（イシュー #1032・`TILED_F32_BK`=16 基準）との
/// 関係**: `TILED_F32` の同種算術（`t * BK + kk`。`kk` は最大 `BK - 1`＝
/// 15）が要求する上限は `i32::MAX - (BK - 1)` であり、`TILE`（32）> `BK`
/// （16）のため本関数（`TILE` 基準）が計算する上限は `TILED_F32` の実際の
/// 必要上限より**厳しい**（より小さい `k` で弾く安全側）。したがって
/// `TILED_F32` に対しても本関数をそのまま流用してよく、`BK` 専用の別関数
/// を新設する必要はない（実装計画 §3.4）。
///
/// `run_tiled_f32`／`run_tiled_f16` からのみ呼ばれ、naive 経路の契約
/// （`validate_gemm_dims` のみ）は変更しない。
pub(crate) fn validate_tiled_k_bound(k: u32) -> Result<(), CudaError> {
    let limit = i32::MAX as u32 - (kernels::TILE - 1);
    if k > limit {
        return Err(CudaError::InvalidShape {
            detail: format!(
                "k must not exceed i32::MAX - (TILE - 1) for tiled kernel tile-index \
                 arithmetic: k={k}, limit={limit}, TILE={}",
                kernels::TILE
            ),
        });
    }
    Ok(())
}

/// バッチ GEMM（[`CudaGemm::run_tiled_f32_batched`]）専用のホスト側形状
/// 検証（イシュー #1716）。driver 非接触の純関数（GPU 不要。`gemm.rs`
/// 内 `#[cfg(test)]` で単体検査する）。
///
/// [`validate_gemm_dims`] は単一（`batch=1` 相当）の `a_len`/`b_len` が
/// `m*k`/`k*n` と一致するかしか見ないため、本関数はまず per-batch の
/// `m*k`/`k*n`/`m*n`（`i32` 上限を含む）検証を [`validate_gemm_dims`] へ
/// 委譲したうえで、`a`/`b`/`c` 各バッファの**総**要素数が
/// `batch * (per-batch 要素数)` と一致すること（`checked_mul`。`usize`
/// オーバーフローは `CudaError::InvalidShape` で拒否）を追加で検証する
/// （REQ-8「シェーダ・カーネル側の手動境界チェックを省略しない」・
/// OWASP A03。`.claude/rules/security.md`）。`k == 0` では per-batch
/// `m*k`/`k*n` がいずれも 0 になり上記 2 検査が自明に通過するため、
/// `c`（出力）側が使う `batch*m*n` の usize／バイトサイズオーバーフロー
/// も `fandhe_ai_tensor_core::checked_gemm_batched_output_len` で別途
/// 検証する（Cursor Bugbot 指摘・PR #1841）。
pub(crate) fn validate_batched_gemm_dims(
    batch: usize,
    a_len: usize,
    b_len: usize,
    m: u32,
    n: u32,
    k: u32,
) -> Result<(), CudaError> {
    let (m_usize, n_usize, k_usize) = (m as usize, n as usize, k as usize);
    let mk = m_usize
        .checked_mul(k_usize)
        .ok_or_else(|| CudaError::InvalidShape {
            detail: format!("m*k overflows usize: m={m}, k={k}"),
        })?;
    let kn = k_usize
        .checked_mul(n_usize)
        .ok_or_else(|| CudaError::InvalidShape {
            detail: format!("k*n overflows usize: k={k}, n={n}"),
        })?;

    // per-batch の形状（`m/n/k` の i32 上限を含む）を単一 GEMM 相当として
    // 検証する。`a_len`/`b_len` はここでは per-batch 長として渡し、実際の
    // 総バッファ長との整合は下記の `batch * mk`/`batch * kn` 検査で行う。
    validate_gemm_dims(mk, kn, m, n, k)?;

    let expected_a_len = batch
        .checked_mul(mk)
        .ok_or_else(|| CudaError::InvalidShape {
            detail: format!("batch*m*k overflows usize: batch={batch}, m={m}, k={k}"),
        })?;
    let expected_b_len = batch
        .checked_mul(kn)
        .ok_or_else(|| CudaError::InvalidShape {
            detail: format!("batch*k*n overflows usize: batch={batch}, k={k}, n={n}"),
        })?;

    // `k == 0` の場合 `mk`/`kn` はいずれも 0 になり上記 2 検査が
    // 自明に通過するため、`run_tiled_f32_batched` の zero-fill 経路
    // （`vec![0.0f32; batch * mn]`）・`alloc_uninit_f32(batch * mn)`
    // が使う `batch*m*n` の usize／バイトサイズオーバーフローを別途
    // 検証する（Cursor Bugbot 指摘・PR #1841。`m*k`/`k*n` の非ゼロ性
    // だけでは `m*n` の大きさを保証しない）。`fandhe_ai_tensor_core`
    // 側の単一情報源 `checked_gemm_batched_output_len`（イシュー
    // #1715・PR #1810）を再利用し、`backend-cpu::CpuBackendOps::
    // gemm_batched` と同じ判定基準に揃える。
    fandhe_ai_tensor_core::checked_gemm_batched_output_len(batch, m_usize, n_usize).map_err(
        |_| CudaError::InvalidShape {
            detail: format!(
                "batch*m*n overflows usize or exceeds allocation byte limit: \
                 batch={batch}, m={m}, n={n}"
            ),
        },
    )?;

    if a_len != expected_a_len {
        return Err(CudaError::InvalidShape {
            detail: format!(
                "batched a length mismatch: expected {expected_a_len} (batch*m*k), \
                 actual {a_len}"
            ),
        });
    }
    if b_len != expected_b_len {
        return Err(CudaError::InvalidShape {
            detail: format!(
                "batched b length mismatch: expected {expected_b_len} (batch*k*n), \
                 actual {b_len}"
            ),
        });
    }
    Ok(())
}

/// WMMA TF32 カーネル固有の `k` 追加上限検証。
///
/// `kernels::WMMA_TF32_F32` は各 K タイル反復で `t * WMMA_TF32_K_TILE +
/// local_col`（`local_col` は最大 `WMMA_TF32_K_TILE - 1`）を C の `int` 算術で
/// 計算するため、`validate_tiled_k_bound`（`kernels::TILE` 基準）と同じ理由で
/// `k` が `i32::MAX - (WMMA_TF32_K_TILE - 1)` を超えると当該算術が i32 の
/// 範囲でオーバーフローしうる。`WMMA_TF32_K_TILE`（8）は `TILE`（32）より小さく
/// 上限自体は緩いが、独立したガードとして分離する（tiled 経路の契約を変更
/// しないため。`run_wmma_tf32` からのみ呼ばれる）。
pub(crate) fn validate_wmma_tf32_k_bound(k: u32) -> Result<(), CudaError> {
    let limit = i32::MAX as u32 - (kernels::WMMA_TF32_K_TILE - 1);
    if k > limit {
        return Err(CudaError::InvalidShape {
            detail: format!(
                "k must not exceed i32::MAX - (WMMA_TF32_K_TILE - 1) for WMMA TF32 \
                 kernel tile-index arithmetic: k={k}, limit={limit}, WMMA_TF32_K_TILE={}",
                kernels::WMMA_TF32_K_TILE
            ),
        });
    }
    Ok(())
}

/// WMMA TF32 opt カーネル固有の `k` 追加上限検証（TASK-11.1d・#63）。
///
/// `kernels_wmma_opt::wmma_tf32_f32_opt_source()` は各 K タイル反復で
/// `t * WMMA_TF32_OPT_K_TILE + local_col`（`local_col` は最大
/// `WMMA_TF32_OPT_K_TILE - 1`）を C の `int` 算術で計算する。実際にカーネルが
/// 計算しうる最大インデックスは `ceil(k / WMMA_TF32_OPT_K_TILE) *
/// WMMA_TF32_OPT_K_TILE - 1`（`k == 0` のときは計算自体が発生しないため 0）
/// であり、これが `i32::MAX` を超えると当該算術が i32 の範囲でオーバー
/// フローしうる。
///
/// レビュー指摘（PR #256・chatgpt-codex-connector）: 当初は `i32::MAX -
/// (WMMA_TF32_OPT_K_TILE - 1)` という定数近似の上限を用いていたが、これは
/// 「あらゆる余り（`k mod WMMA_TF32_OPT_K_TILE`）のうち最悪ケース（余り 1）」
/// を仮定した安全側すぎる近似であり、実際には安全な `k`（例:
/// `k = 2_147_483_633..=2_147_483_640`。最終タイル開始位置が
/// `2_147_483_632` で最大インデックスはちょうど `i32::MAX` に収まり
/// オーバーフローしない）まで `InvalidShape` として拒否していた。ここでは
/// 上記の式をそのまま `u64` 算術で計算し `i32::MAX` と比較することで、
/// 個々の `k` について厳密に安全性を判定する（`WMMA_TF32_OPT_K_TILE` を
/// 将来変更しても定数近似のずれが再発しない）。
///
/// なお `WMMA_TF32_OPT_K_TILE`（16）は `i32::MAX + 1`（`2^31`）の約数の
/// ため、[`validate_gemm_dims`] が既に保証する `k <= i32::MAX` の範囲内では
/// 本関数は理論上常に `Ok` を返す（`ceil(k/16)*16 <= 2^31` が任意の
/// `k <= i32::MAX` で成立するため）。それでも実行時に厳密計算を残すのは、
/// この事実が `WMMA_TF32_OPT_K_TILE` の具体値（2 の冪であること）に依存する
/// 暗黙の前提であり、値の変更時に静かに破綻させないため（`run_wmma_tf32`
/// が opt カーネル選択時にのみ呼ぶ。基本版へフォールバックした場合は
/// 引き続き [`validate_wmma_tf32_k_bound`] を適用する）。
pub(crate) fn validate_wmma_tf32_opt_k_bound(k: u32) -> Result<(), CudaError> {
    let tile = kernels_wmma_opt::WMMA_TF32_OPT_K_TILE as u64;
    let max_computed_index = if k == 0 {
        0
    } else {
        (k as u64).div_ceil(tile) * tile - 1
    };
    if max_computed_index > i32::MAX as u64 {
        return Err(CudaError::InvalidShape {
            detail: format!(
                "k tile-index arithmetic for WMMA TF32 opt kernel would overflow i32: k={k}, \
                 max_computed_index={max_computed_index}, WMMA_TF32_OPT_K_TILE={}",
                kernels_wmma_opt::WMMA_TF32_OPT_K_TILE
            ),
        });
    }
    Ok(())
}

/// WMMA TF32 opt-staged カーネル固有の `k` 追加上限検証（イシュー #500）。
/// [`validate_wmma_tf32_opt_k_bound`] と同型・同じ厳密算術（`ceil(k /
/// WMMA_TF32_STAGED_K_TILE) * WMMA_TF32_STAGED_K_TILE - 1` を `u64` で
/// 計算し `i32::MAX` と比較する）だが、`WMMA_TF32_STAGED_K_TILE` 基準で
/// 独立して検証する（両定数は現状同値〈16〉だが、staged 側の K タイル
/// 拡張時に opt 側の検証と無言で食い違わないよう独立関数として保つ）。
pub(crate) fn validate_wmma_tf32_staged_k_bound(k: u32) -> Result<(), CudaError> {
    let tile = kernels_wmma_opt::WMMA_TF32_STAGED_K_TILE as u64;
    let max_computed_index = if k == 0 {
        0
    } else {
        (k as u64).div_ceil(tile) * tile - 1
    };
    if max_computed_index > i32::MAX as u64 {
        return Err(CudaError::InvalidShape {
            detail: format!(
                "k tile-index arithmetic for WMMA TF32 staged kernel would overflow i32: k={k}, \
                 max_computed_index={max_computed_index}, WMMA_TF32_STAGED_K_TILE={}",
                kernels_wmma_opt::WMMA_TF32_STAGED_K_TILE
            ),
        });
    }
    Ok(())
}

/// WMMA TF32 opt-staged カーネルの cp.async 16 バイト転送粒度が要求する
/// グローバル側整列制約を検証する（`gemm_mma.rs::validate_mma_alignment`
/// の f32 版。f16 は 8 要素/16B、f32 は 4 要素/16B である点のみ異なる）。
///
/// A の行ストライドは `k`、B の行ストライドは `n` であり、共有メモリ側の
/// タイル幅（`WMMA_TF32_STAGED_K_TILE`/`WMMA_TF32_STAGED_BLOCK_N`）が共に
/// 4 の倍数であることと合わせて `k % 4 == 0 && n % 4 == 0` を満たさない
/// 限り、行境界をまたぐ列オフセットが 16 バイト境界からずれうる
/// （`kernels_wmma_opt.rs::WMMA_TF32_F32_STAGED_BODY` 内
/// `LOAD_A_STAGE_GROUP`/`LOAD_B_STAGE_GROUP` コメント「REQ-8」参照）。
/// 満たさない形状は `run_wmma_tf32` が staged 経路を選ばず opt 版へ
/// フォールバックするため、`InvalidShape` ではなく `bool` を返す
/// （`validate_mma_alignment` は独立経路〈`CudaMmaGemm`〉の唯一のゲート
/// のため fail-closed に拒否するが、本関数は 3 段フォールバックの経路
/// 選択条件であり拒否ではなくフォールバックが正しい契約のため）。
pub(crate) fn wmma_tf32_staged_alignment_ok(n: u32, k: u32) -> bool {
    n.is_multiple_of(4) && k.is_multiple_of(4)
}

/// tiled pipeline カーネル（イシュー #1033）の cp.async 16 バイト転送粒度が
/// 要求するグローバル側整列制約を検証する。[`wmma_tf32_staged_alignment_ok`]
/// と同一の根拠（A の行ストライドは `k`、B の行ストライドは `n` であり、
/// 共有メモリ側のタイル幅が 4 の倍数であることと合わせて `k % 4 == 0 &&
/// n % 4 == 0` を満たさない限り 16 バイト境界からずれうる。
/// `kernels_tiled_pipeline.rs` 冒頭コメント「整列制約」参照）。満たさない
/// 形状は `run_tiled_pipeline_f32` が `CudaError::InvalidShape` を返す
/// （`wmma_tf32_staged_alignment_ok` はフォールバック経路選択の条件だが、
/// tiled pipeline は他経路へのフォールバックを持たない単独の選択可能
/// 変種のため fail-closed に拒否する）。
pub(crate) fn tiled_pipeline_alignment_ok(n: u32, k: u32) -> bool {
    n.is_multiple_of(4) && k.is_multiple_of(4)
}

/// tiled pipeline カーネルの cp.async 16 バイト転送粒度が要求する、A
/// バッファ**先頭ポインタ自体**の整列制約を検証する（[`tiled_pipeline_alignment_ok`]
/// が保証するのは行内・行間ストライドの整列のみで、ビュー自体の開始位置は
/// 別問題。codex-review P0／Cursor Bugbot High 指摘・PR #1164）。
///
/// `CudaGemm::launch_tiled_f32_resident` が受け取る `a_dev: &CudaView<'_,
/// f32>` は `fandhe_ai_autodiff::optim::device_store::DeviceParamStore`
/// が保持する 1 本の連結バッファ（cudaMalloc 由来。CUDA ドライバは
/// `cudaMalloc`/`cuMemAlloc` の返すポインタを少なくとも 256 バイト境界に
/// 整列することを保証する）内の任意要素オフセット `a_offset`（要素単位）
/// から切り出した部分ビューであり、そのオフセットが 4 要素（f32 4 個 =
/// 16 バイト）の倍数でない限り、切り出したビューの先頭ポインタ自体が
/// cp.async の 16 バイト境界要求を満たさない（基底バッファが 256 バイト
/// 境界に整列している前提の下で `base + a_offset * 4` が 16 バイト整列
/// となるのは `a_offset % 4 == 0` のときのみ）。`run_tiled_f32`／
/// `launch_tiled_f32` は毎回新規 upload/確保した全体バッファ（`a_offset`
/// は常に 0）のみを渡すため本関数は常に真を返し実質無効化されるが、
/// [`CudaGemm::launch_tiled_f32_resident`] 経由の呼び出しでは実際に非 0
/// オフセットが起こりうるため、[`tiled_f32_kernel_kind`] の判定に
/// `n`/`k` の行整列チェックと独立に組み込む（非整列オフセットでは常に
/// classic へ fail-closed にフォールバックする契約）。
pub(crate) fn tiled_pipeline_offset_aligned(a_offset: usize) -> bool {
    a_offset.is_multiple_of(4)
}

/// バッチ GEMM の A・B の確保先頭からの base offset を、tiled pipeline の cp.async（A・B とも 16 バイト）
/// 整列要件へ照らす純関数（#4563。GPU 非依存でテストできる。`launch_tiled_f32_batched_into` が最初の
/// 起動より前に呼ぶ）。`pipeline_available`（`self.tiled_pipeline.is_some()`）かつ Pipeline 対象形状
/// （[`tiled_pipeline_alignment_ok`]）で、どちらかの base が 4 の倍数でなければ
/// [`CudaError::UnsupportedLaunchLayout`]。pipeline カーネルが無い環境（常に classic 版を選ぶ）と対象外
/// 形状は classic 版で整列を要さず `Ok`（#4573: カーネル選択 [`tiled_f32_kernel_kind`] が Pipeline を
/// 選ぶ条件と揃えた。従来は pipeline 不在でも非整列 base を拒否していた）。
/// カーネル選択は `a_offset` しか見ず B は暗黙に先頭（offset 0）を前提と
/// していたため、B 側の整列をここで明示的に縛る。
pub(crate) fn check_batched_base_alignment(
    pipeline_available: bool,
    a_base: usize,
    b_base: usize,
    n: u32,
    k: u32,
) -> Result<(), CudaError> {
    if pipeline_available
        && tiled_pipeline_alignment_ok(n, k)
        && !(tiled_pipeline_offset_aligned(a_base) && tiled_pipeline_offset_aligned(b_base))
    {
        return Err(CudaError::UnsupportedLaunchLayout {
            detail: format!(
                "batched gemm: base offsets (a={a_base}, b={b_base}) must be multiples of 4 f32 \
                 elements for the cp.async pipeline kernel (n={n}, k={k})"
            ),
        });
    }
    Ok(())
}

/// tiled pipeline カーネル固有の `k` 追加上限検証（イシュー #1033）。
/// [`validate_tiled_k_bound`] と同一の理由（各 K タイル反復で `t * TP_BK +
/// col0`〈`col0` は最大 `TP_BK - 4`〉相当を C の `int` 算術で計算するため、
/// `k` が `i32::MAX - (TP_BK - 1)` を超えると当該算術が i32 の範囲で
/// オーバーフローしうる）で、`TP_BK` 基準に独立して検証する。
pub(crate) fn validate_tiled_pipeline_k_bound(k: u32) -> Result<(), CudaError> {
    let limit = i32::MAX as u32 - (kernels_tiled_pipeline::TP_BK - 1);
    if k > limit {
        return Err(CudaError::InvalidShape {
            detail: format!(
                "k must not exceed i32::MAX - (TP_BK - 1) for tiled pipeline kernel \
                 tile-index arithmetic: k={k}, limit={limit}, TP_BK={}",
                kernels_tiled_pipeline::TP_BK
            ),
        });
    }
    Ok(())
}

/// tiled f32 経路（[`CudaGemm::run_tiled_f32`]／[`CudaGemm::launch_tiled_f32`]／
/// `CudaGemm::launch_tiled_f32_resident` の 3 入口）が実際にどちらの
/// カーネルへ分岐したかを表す（観測用の可観測 API。
/// `wmma_tf32_staged_swizzle_group_width` と同型。イシュー #1137）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TiledF32Kernel {
    /// `kernels::TILED_F32`（32×32 共有メモリタイル・同期ロード。
    /// #1032 レジスタブロッキング版）。
    Classic,
    /// `kernels_tiled_pipeline::gemm_tiled_pipeline_f32`（cp.async 3 stage
    /// パイプライン。#1033・GB10 実測に基づき #1137 で本番結線）。
    Pipeline,
}

/// [`CudaGemm::launch_tiled_f32_pooled`]（イシュー #1182 診断専用）の
/// カーネル選択トグル。用途・`Classic` 固定が必要な理由は同メソッドの
/// doc コメントを参照。[`TiledF32Kernel`]（`select_tiled_f32_kernel` の
/// **結果**を表す可観測型）とは別物で、こちらは**呼び出し前**の選択
/// 指定である。`gemm_reuse_phase_diag_tests`（`#[cfg(test)]` 兄弟
/// モジュール）専用のため `#[cfg(test)]` で本体ビルドから除外する
/// （通常ビルドでの dead-code 化を避ける。`launch_tiled_f32_pooled` も
/// 同様）。
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DiagTiledF32Kernel {
    /// 本番と同じ形状条件付き自動選択（[`CudaGemm::select_tiled_f32_kernel`]
    /// をそのまま呼ぶ）。
    Select,
    /// 常に classic（`tiled_f32`）へ固定する。
    Classic,
}

/// 形状・パイプラインカーネル可用性から tiled f32 経路 3 入口が使う
/// カーネルを決定する純粋関数（GPU 不要。`gemm.rs` 内 `#[cfg(test)]` で
/// 単体検査する。イシュー #1137）。
///
/// パイプラインは cp.async 16 バイト整列制約（[`tiled_pipeline_alignment_ok`]
/// による行内・行間ストライドの整列、および [`tiled_pipeline_offset_aligned`]
/// による A バッファ先頭ポインタ自体の整列。codex-review P0／Cursor
/// Bugbot High 指摘・PR #1164 で `a_offset` 引数を追加）を満たし、かつ
/// `new` 時のコンパイルに成功している（`pipeline_available` が真）場合に
/// のみ選び、それ以外は常に classic へ fail-closed にフォールバックする
/// （非対応環境・非整列形状・非整列オフセットのいずれでも本番既定経路が
/// 壊れないことを保証する契約。`run_tiled_pipeline_f32`
/// の単独選択可能変種としての fail-closed 拒否契約とは異なり、こちらは
/// 常に成功するフォールバックを持つ）。
///
/// `a_offset`（要素単位）は [`CudaGemm::launch_tiled_f32_resident`]
/// 経由でのみ非 0 になりうる（`run_tiled_f32`／`launch_tiled_f32` は
/// 常に全体バッファ＝オフセット 0 を渡す）。
///
/// `k` の追加境界検証は呼び出し元（`run_tiled_f32` 等）が
/// [`validate_tiled_k_bound`]（`TILE`=32 基準）を先に通しており、これは
/// パイプライン側の [`validate_tiled_pipeline_k_bound`]（`TP_BK`=16 基準）
/// より厳しい（同関数のドキュメンテーションコメント参照）ため、本関数は
/// `k` の境界を再検証しない。
pub(crate) fn tiled_f32_kernel_kind(
    pipeline_available: bool,
    a_offset: usize,
    n: u32,
    k: u32,
) -> TiledF32Kernel {
    if pipeline_available
        && tiled_pipeline_offset_aligned(a_offset)
        && tiled_pipeline_alignment_ok(n, k)
    {
        TiledF32Kernel::Pipeline
    } else {
        TiledF32Kernel::Classic
    }
}

/// tiled pipeline カーネル（イシュー #1033・既定 stage 数固定）の
/// [`crate::nvrtc::CudaKernelDescriptor`] を構築する。`kernel_specs` の
/// 固定配列には含めない（本モジュールは #1032 との並行実装衝突回避のため
/// 独立ファイルに切り出した選択可能変種であり、本番必須 5 カーネル・
/// WMMA(TF32) 系 3 カーネルの一覧管理とは別枠で扱う。`kernels_tiled_pipeline.rs`
/// 冒頭コメント「位置づけ・非結線」参照）。
fn tiled_pipeline_descriptor() -> Result<CudaKernelDescriptor, CudaError> {
    CudaKernelDescriptor::new_with_compiled_dims(
        "tiled_pipeline_f32",
        fandhe_ai_tensor_core::dispatch::GemmShape::new(0, 0, 0),
        kernels_tiled_pipeline::TP_BM,
        kernels_tiled_pipeline::TP_BN,
        kernels_tiled_pipeline::TP_BK,
        kernels_tiled_pipeline::TP_DEFAULT_STAGES,
        fandhe_ai_tensor_core::dispatch::DType::F32,
        CompiledDims::DYNAMIC_ALL,
    )
}

/// [`TiledPipelineFunction`] が保持するタイル構成タグ（イシュー #1343）。
///
/// `CudaGemm::select_tiled_f32_kernel`（本番既定経路）・
/// `tiled_pipeline_launch_config`（grid/block 構成の導出）がこのタグを
/// 見て起動 config を決める。64×64（既存・#1033）と 128×64（本イシュー・
/// #1343）はブロックタイル寸法・スレッド当たり担当要素数が異なり、
/// `LaunchConfig` の grid_dim が別式になるため、`TiledPipelineFunction` に
/// 埋め込むことで「別タイル構成のハンドルへ誤って旧タイル用の launch
/// config を適用する」クラスの不整合を型で防ぐ
/// （`kernels_tiled_pipeline_128x64.rs` 冒頭コメント「位置づけ」参照）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TiledPipelineTile {
    /// `kernels_tiled_pipeline::gemm_tiled_pipeline_f32`（64×64×16・4×4
    /// レジスタブロック。イシュー #1033・#1137 で本番結線済み）。
    Bm64Bn64,
    /// `kernels_tiled_pipeline_128x64::gemm_tiled_pipeline_128x64_f32`
    /// （128×64×16・8×4 レジスタブロック・A フラグメント XOR スウィズル。
    /// イシュー #1343。本番結線は
    /// `TILED_PIPELINE_128X64_PRODUCTION_ENABLED` で opt-in ゲート）。
    Bm128Bn64,
}

/// tiled pipeline カーネルのコンパイル済みハンドル（イシュー #1033・
/// codex-review P0〈PR #1071〉対応）。
///
/// [`CudaGemm::launch_tiled_pipeline_f32`] は safe 公開 API でありながら
/// `unsafe { launch(..) }` を行うため、渡された関数ハンドルが
/// `gemm_tiled_pipeline_f32`（`TP_BM`/`TP_BN`/`TP_BK` 固定・
/// `tiled_pipeline_launch_config` が仮定する grid/block 構成・
/// カーネル引数シグネチャ）と一致することを型で保証する必要がある。
/// 生の [`CudaFunction`] を直接引数に取ると、呼び出し元が全く無関係な
/// （別シグネチャ・別 launch config 前提の）関数ハンドルを safe に渡せて
/// しまい、`unsafe` launch 側の GPU 範囲外アクセス等の前提が崩れる。
///
/// 本型はフィールドを非公開にし、[`CudaGemm::compile_tiled_pipeline_variant`]
/// （64×64・公開コンストラクタ）・[`CudaGemm::compile_tiled_pipeline_128x64_variant`]
/// （128×64・イシュー #1343 で追加した公開コンストラクタ）と本モジュール内の
/// `compile_tiled_pipeline`／`compile_tiled_pipeline_128x64`
/// （`CudaGemm::new`／`CudaGemm::new_with_tiled_pipeline_128x64` 経由）以外に
/// 生成手段を持たない。いずれも `tiled_pipeline_descriptor` 系の記述子生成
/// 内で `TP_BM`/`TP_BN`/`TP_BK`（または 128×64 側の `TP128_BM`/`TP128_BN`/
/// `TP128_BK`）固定・対応する `func_name`（`"gemm_tiled_pipeline_f32"` また
/// は `"gemm_tiled_pipeline_128x64_f32"`）を経由してのみ [`CudaFunction`] を
/// 得るため、この型の値は必ず期待するシグネチャ・タイル構成（保持する
/// [`TiledPipelineTile`] タグと整合する側）のカーネルを指すことが構築時点
/// で保証される（検証済みハンドルへの封じ込め）。
///
/// `context_ptr`（codex-review P1 指摘・PR #1071）: 上記のシグネチャ・
/// タイル構成の一致だけでは、`compile_tiled_pipeline_variant` に**別の
/// `CudaDevice`（＝別 GPU・別 `CudaContext`）** を渡して得たハンドルを
/// `CudaGemm::launch_tiled_pipeline_f32`（別インスタンス。別 context の
/// `stream` を保持）へ safe Rust から渡せてしまう不変条件の穴が残る。
/// 複数 GPU・複数 context 利用時にこれを行うと、context 固有の
/// `CUfunction` と、別 context の `stream`／デバイスバッファを混在させた
/// `unsafe` launch に到達し、CUDA driver レベルの未定義動作
/// （invalid device context・実質的な OOB リスク）を招きうる。
/// `Arc<CudaContext>` のポインタ同一性（`context_cache.rs::ContextKey` と
/// 同じ識別方式）をハンドルへ焼き込み、`launch_tiled_pipeline_f32` が
/// 起動直前に `self.stream.context()` と fail-closed に一致検証すること
/// で、非公開フィールドの型保証をシグネチャだけでなく生成元 context にも
/// 拡張する。`CudaFunction` は内部で `Arc<CudaModule>`→`Arc<CudaContext>`
/// を強参照し続けるため（cudarc 0.19.8 `driver::safe::core::CudaFunction`
/// の `module` フィールド）、本型が生存する間はポインタが指す
/// `CudaContext` の再利用（ABA）は起こらない。
// イシュー #2299: `context_ptr` は `launch_tiled_pipeline_f32`（ベンチ
// 専用の常駐 API。`internal-diagnostics` feature 限定）が起動直前の
// context 一致検証にのみ使い、本番既定経路（`select_tiled_pipeline_handle`
// 等）は読まない。タプルフィールドのまま個別に cfg を付けると後続
// フィールドの添字がずれるため、名前付きフィールドへ変更したうえで
// `context_ptr` フィールドのみ feature で gate する（`func`／`tile` は
// 本番既定経路からも読むため無条件）。
pub struct TiledPipelineFunction {
    func: CudaFunction,
    #[cfg(feature = "internal-diagnostics")]
    context_ptr: usize,
    tile: TiledPipelineTile,
}

impl TiledPipelineFunction {
    /// 起動に使う内部の [`CudaFunction`] を返す。本モジュール限定
    /// （呼び出し元が生ハンドルを取り出して検証を迂回できないようにする
    /// ため `pub(crate)` に留める）。
    fn as_cuda_function(&self) -> &CudaFunction {
        &self.func
    }

    /// 生成元 `CudaDevice` の `Arc<CudaContext>` ポインタ同一性識別子。
    /// [`CudaGemm::launch_tiled_pipeline_f32`] が起動直前の context 一致
    /// 検証に使う（型ドキュメントコメント参照）。
    #[cfg(feature = "internal-diagnostics")]
    fn context_ptr(&self) -> usize {
        self.context_ptr
    }

    /// このハンドルが保持するタイル構成タグ（[`TiledPipelineTile`]）。
    /// [`Self::launch_config`] が grid/block 構成を導出するために使う。
    fn tile(&self) -> TiledPipelineTile {
        self.tile
    }

    /// このハンドルのタイル構成に対応する [`LaunchConfig`] を導出する
    /// （[`tiled_pipeline_launch_config`] へ委譲。イシュー #1343 で
    /// 64×64 固定だった呼び出し元〈`run_tiled_pipeline_f32`・
    /// `launch_tiled_pipeline_f32`・`select_tiled_f32_kernel`〉をこの
    /// メソッド経由へ一般化し、128×64 ハンドルでも正しい grid_dim を
    /// 得られるようにする）。
    fn launch_config(&self, m: u32, n: u32) -> LaunchConfig {
        tiled_pipeline_launch_config(self.tile(), m, n)
    }
}

/// tiled pipeline カーネル（既定 stage 数固定）を単独で
/// [`load_function_cached`] 経由でロードする。`compile_wmma_tf32` と同じ
/// 理由（cp.async は sm_80 以降限定で失敗しうる環境が広い）で `CudaGemm::new`
/// の早期 return には合流させず、呼び出し元で `tiled_pipeline_error` として
/// 退避する。
fn compile_tiled_pipeline(device: &CudaDevice) -> Result<TiledPipelineFunction, CudaError> {
    let descriptor = tiled_pipeline_descriptor()?;
    let func = load_function_cached(
        device,
        descriptor,
        kernels_tiled_pipeline::tiled_pipeline_f32_source(),
        "gemm_tiled_pipeline_f32",
    )?;
    // イシュー #2299: `context_ptr` は `internal-diagnostics` feature 限定の
    // 診断経路のみが読むため、feature 無効時は `let` ごと未使用ローカルに
    // なる。フィールド初期化子とあわせて `let` 自体も feature で gate する。
    #[cfg(feature = "internal-diagnostics")]
    let context_ptr = Arc::as_ptr(device.context()) as usize;
    Ok(TiledPipelineFunction {
        func,
        #[cfg(feature = "internal-diagnostics")]
        context_ptr,
        tile: TiledPipelineTile::Bm64Bn64,
    })
}

/// 128×64×16 pipeline カーネル（イシュー #1343）の
/// [`crate::nvrtc::CudaKernelDescriptor`] を構築する。[`tiled_pipeline_descriptor`]
/// の 128×64 版。`kernel_specs` の固定配列には含めない（64×64 版と同じ
/// 理由。`kernels_tiled_pipeline_128x64.rs` 冒頭コメント「位置づけ」参照）。
fn tiled_pipeline_128x64_descriptor() -> Result<CudaKernelDescriptor, CudaError> {
    CudaKernelDescriptor::new_with_compiled_dims(
        "tiled_pipeline_f32_128x64",
        fandhe_ai_tensor_core::dispatch::GemmShape::new(0, 0, 0),
        kernels_tiled_pipeline_128x64::TP128_BM,
        kernels_tiled_pipeline_128x64::TP128_BN,
        kernels_tiled_pipeline_128x64::TP128_BK,
        kernels_tiled_pipeline_128x64::TP128_DEFAULT_STAGES,
        fandhe_ai_tensor_core::dispatch::DType::F32,
        CompiledDims::DYNAMIC_ALL,
    )
}

/// 128×64×16 pipeline カーネル（既定 stage 数固定）を単独でロードする
/// （[`compile_tiled_pipeline`] の 128×64 版）。[`Self::new`](CudaGemm::new)
/// からは [`TILED_PIPELINE_128X64_PRODUCTION_ENABLED`] が `true` の場合に
/// のみ呼ばれ（既定 `false` のため通常は呼ばれない＝コンパイルコスト
/// なし）、それ以外では [`CudaGemm::new_with_tiled_pipeline_128x64`]
/// （`internal-diagnostics` feature 限定の診断入口）からのみ呼ばれる。
fn compile_tiled_pipeline_128x64(device: &CudaDevice) -> Result<TiledPipelineFunction, CudaError> {
    let descriptor = tiled_pipeline_128x64_descriptor()?;
    let func = load_function_cached(
        device,
        descriptor,
        kernels_tiled_pipeline_128x64::tiled_pipeline_128x64_f32_source(),
        "gemm_tiled_pipeline_128x64_f32",
    )?;
    // イシュー #2299: `compile_tiled_pipeline` と同じ理由で `let` を
    // feature gate する。
    #[cfg(feature = "internal-diagnostics")]
    let context_ptr = Arc::as_ptr(device.context()) as usize;
    Ok(TiledPipelineFunction {
        func,
        #[cfg(feature = "internal-diagnostics")]
        context_ptr,
        tile: TiledPipelineTile::Bm128Bn64,
    })
}

/// 128×64×16 pipeline カーネル（イシュー #1343・#1344）の本番結線スイッチ。
///
/// `false`（既定）: [`CudaGemm::new`] は 64×64 版（[`compile_tiled_pipeline`]。
/// `tiled_pipeline` スロット）のみをコンパイルし、128×64 版
/// （`tiled_pipeline_128x64` 第 2 スロット）は一切コンパイルしない（JIT
/// コスト・`run_tiled_f32` 系 3 入口の挙動とも完全に不変）。128×64 版へは
/// `internal-diagnostics` feature 限定の診断入口
/// （[`CudaGemm::new_with_tiled_pipeline_128x64`]・
/// [`CudaGemm::compile_tiled_pipeline_128x64_variant`]）からのみ到達する。
///
/// `true`: 64×64 版に**加えて**128×64 版も第 2 スロットへ追加コンパイル
/// する（「置換」ではなく「追加」意味論。#1343 時点の単一スロット置換
/// 方式から #1344 で拡張）。`select_tiled_f32_kernel` は形状が
/// [`tiled_pipeline_tile_kind`] の閾値（`TILED_PIPELINE_128X64_MIN_M`/
/// `_MIN_N`/`_MIN_K`）を満たす場合のみ 128×64 側へ分岐し、それ以外は
/// 64×64 側を使う。
///
/// GB10 実機での純カーネル時間比較・形状条件付き結線の可否判断はイシュー
/// #1344 で実施した（`docs/perf/cuda-gemm-tiled-pipeline.md`「#1344」節。
/// 実測記録・採否・閾値の根拠を記載）。`true` への切り替えは同節のゲート
/// C（純カーネル時間の優位性）・ゲート D（本番ディスパッチ非後退）の
/// 両方が成立した場合のみ行う（`gemm_auto.rs::
/// MMA_PRIORITY_PRODUCTION_ENABLED` と同型の opt-in ゲート運用）。
pub(crate) const TILED_PIPELINE_128X64_PRODUCTION_ENABLED: bool = true;

/// [`tiled_pipeline_tile_kind`] が 128×64 側を選ぶ N の下限（要素数）。
/// GB10 実機実測（イシュー #1344。`docs/perf/cuda-gemm-tiled-pipeline.md`
/// 「#1344」節ゲート C。N=256/512/1024/2048/4096 の正方形状 5 回中央値
/// 比較）で確定した値。GPU-only 純カーネル時間比（128×64 ÷ 64×64。
/// `pipeline128x64_over_pipeline3_gpu_only`）の中央値は N=1024: 1.050・
/// N=2048: 1.116・N=4096: 1.353（いずれもゲート C の採用基準 ≥1.05 を
/// 満たす）に対し、N=512: 0.992・N=256: 0.678（採用基準未達。とくに
/// N=256 は 128×64 が明確に劣後）だったため、N=1024 を下限とする
/// （`Option<u32>` にする理由: `u32` の下限値 0 を閾値として使うと
/// `n >= 0` が常に真になり `clippy::absurd_extreme_comparisons` に抵触
/// するため、「常に適用」を型で表現する）。受け入れ条件が正方形状
/// （M=N）の比較のみを求めているため、`tiled_pipeline_tile_kind` は M 軸
/// の閾値を持たない（N/K のみで判定。将来 M 軸の非正方形状での優位性
/// 境界が別途実測された場合は M 軸の閾値を追加する）。
pub(crate) const TILED_PIPELINE_128X64_MIN_N: Option<u32> = Some(1024);

/// [`tiled_pipeline_tile_kind`] が 128×64 側を選ぶ K の下限（要素数）。
/// `TILED_PIPELINE_128X64_MIN_N` と同じ理由・実測根拠（実測は M=N=K の
/// 正方形状のみのため N と同値を採用。非正方 K の独立した優位性境界は
/// 未実測）。
pub(crate) const TILED_PIPELINE_128X64_MIN_K: Option<u32> = Some(1024);

/// `tiled_f32_kernel_kind` が [`TiledF32Kernel::Pipeline`] を返した場合に、
/// [`CudaGemm::select_tiled_f32_kernel`] がさらにどちらのタイル構成
/// （[`TiledPipelineTile`]）を使うかを決める GPU 不要の純粋関数
/// （イシュー #1344。`tiled_f32_kernel_kind` と同型の設計: 形状条件を
/// 満たさない、または 128×64 ハンドル自体が未コンパイル
/// （`has_128x64` が偽。[`TILED_PIPELINE_128X64_PRODUCTION_ENABLED`] が
/// `false` の既定状態を含む）場合は常に安全側の 64×64 へ fail-closed
/// フォールバックする）。
///
/// 閾値（`TILED_PIPELINE_128X64_MIN_N`/`_MIN_K`）は 2 軸ともを満たす場合
/// にのみ 128×64 を選ぶ（AND 条件。`None` は無条件で満たす扱い。M 軸を
/// 持たない理由は `TILED_PIPELINE_128X64_MIN_N` のドキュメンテーション
/// コメント参照）。
pub(crate) fn tiled_pipeline_tile_kind(has_128x64: bool, n: u32, k: u32) -> TiledPipelineTile {
    let n_ok = TILED_PIPELINE_128X64_MIN_N.is_none_or(|min| n >= min);
    let k_ok = TILED_PIPELINE_128X64_MIN_K.is_none_or(|min| k >= min);
    if has_128x64 && n_ok && k_ok {
        TiledPipelineTile::Bm128Bn64
    } else {
        TiledPipelineTile::Bm64Bn64
    }
}

/// persistent タイルキュー版 pipeline カーネル（イシュー #1346）が起動
/// する grid のブロック数を、出力タイル総数・実測 SM 数・SM あたり占有
/// 可能 block 数から算出する純関数（GPU 不要。`#[cfg(test)]` で単体検査
/// する）。
///
/// `capacity`（`num_sms * blocks_per_sm`）が `num_tiles` を上回る場合は
/// `num_tiles` に頭打ちする（余分な CTA は 1 回目の `atomicAdd` で即座に
/// `break` するだけで安全だが、無駄な起動オーバーヘッドを避けるため）。
/// 下限は 1（`capacity == 0` の場合でも grid=0 の driver launch エラー
/// を避ける fail-soft な安全弁。`compile_tiled_pipeline_persistent_variant`
/// が `blocks_per_sm == 0` を事前に拒否するため、実際には `num_sms == 0`
/// のような環境要因でのみこの安全弁に到達しうる）。
///
/// イシュー #2299: 本番の呼び出し元（`launch_tiled_pipeline_persistent_f32`）
/// は `internal-diagnostics` feature 限定だが、本関数自体は GPU 非依存の
/// 純関数であるため unit test（下部 `#[cfg(test)]` モジュール）からも
/// feature 無効時に検証する。`any(test, feature)` で両ビルドに含める。
#[cfg(any(test, feature = "internal-diagnostics"))]
pub(crate) fn persistent_grid_blocks(num_tiles: u32, num_sms: u32, blocks_per_sm: u32) -> u32 {
    let capacity = num_sms.saturating_mul(blocks_per_sm);
    capacity.min(num_tiles).max(1)
}

/// persistent タイルキュー版カーネルの出力タイル総数
/// （`ceil(m/BM) * ceil(n/BN)`。`BM`/`BN` は [`TiledPipelineTile`] タグ
/// （`Bm64Bn64` → `TP_BM`/`TP_BN`・`Bm128Bn64` → `TP128_BM`/`TP128_BN`。
/// イシュー #1347 で 128×64 persistent 版〈`kernels_tiled_pipeline_128x64::
/// TP128_KERNEL_PERSISTENT_PREFIX`〉が追加されたのに伴い、従来 64×64
/// 固定だった本関数をタグ引数で一般化した）で決まる）を `u64` 中間精度で
/// 計算し、カーネル側（`TP_KERNEL_PERSISTENT_PREFIX`／
/// `TP128_KERNEL_PERSISTENT_PREFIX`）が `tiles_x * tiles_y` を `int`
/// 算術で計算する前提が破綻しない範囲（`i32::MAX` 以下）に収まることを
/// 検証する純関数（GPU 不要。`validate_tiled_pipeline_k_bound` と同じ
/// 動機のオーバーフロー防止。REQ-8・fail-closed）。`m == 0 || n == 0` は
/// 呼び出し元（`run_tiled_pipeline_persistent_f32`／
/// `launch_tiled_pipeline_persistent_f32`）が早期 return で処理するため
/// 本関数には到達しないが、独立関数として `0` を返す契約にしておく
/// （`u64::from(m) - 1` の桁あふれを避けるため）。
///
/// イシュー #2299: `persistent_grid_blocks` と同じ理由で `any(test,
/// feature)` gate（本番の呼び出し元は `internal-diagnostics` feature
/// 限定だが、純関数自体は unit test から feature 無効時も検証する）。
#[cfg(any(test, feature = "internal-diagnostics"))]
pub(crate) fn persistent_tile_count(
    tile: TiledPipelineTile,
    m: u32,
    n: u32,
) -> Result<u32, CudaError> {
    if m == 0 || n == 0 {
        return Ok(0);
    }
    let (bm, bn) = match tile {
        TiledPipelineTile::Bm64Bn64 => (
            u64::from(kernels_tiled_pipeline::TP_BM),
            u64::from(kernels_tiled_pipeline::TP_BN),
        ),
        TiledPipelineTile::Bm128Bn64 => (
            u64::from(kernels_tiled_pipeline_128x64::TP128_BM),
            u64::from(kernels_tiled_pipeline_128x64::TP128_BN),
        ),
    };
    let tiles_y = (u64::from(m) - 1) / bm + 1;
    let tiles_x = (u64::from(n) - 1) / bn + 1;
    let total = tiles_x * tiles_y;
    if total > u64::from(i32::MAX as u32) {
        return Err(CudaError::InvalidShape {
            detail: format!(
                "persistent tiled pipeline kernel tile count overflows i32 tile-index \
                 arithmetic: m={m}, n={n}, tiles={total}, limit={}",
                i32::MAX
            ),
        });
    }
    Ok(total as u32)
}

/// persistent タイルキュー版 pipeline カーネル（イシュー #1346）の
/// コンパイル済みハンドル。
///
/// [`TiledPipelineFunction`] と異なり、ブロック→出力タイル対応が起動時
/// に固定されず、グローバル atomic カウンタから動的に取得される
/// （`kernels_tiled_pipeline.rs::TP_KERNEL_PERSISTENT_PREFIX` ドキュメン
/// テーションコメント「bit 同一の根拠」参照）ため、保持する情報も異なる:
///
/// - `func`／`context_ptr`: [`TiledPipelineFunction`] と同じ理由（safe な
///   launch API の前提となる `CUfunction`・生成元 context の型的封じ込め。
///   同型ドキュメンテーションコメント参照）。
/// - `tile_counter`: 起動のたびにゼロへリセットする長さ 1 の
///   `CudaSlice<u32>`。[`CudaGemm::launch_tiled_pipeline_persistent_f32`]
///   が起動直前にストリーム順序でゼロ化する。ハンドルへ封じ込めることで
///   呼び出し元が毎回確保し直すコストを避ける。`func` と同じ `CudaDevice`
///   （`compile_tiled_pipeline_persistent_variant`）から確保するため、
///   `context_ptr` の一致検証がこのバッファの context も暗黙に保証する。
/// - `num_sms`／`blocks_per_sm`: grid サイズ（`persistent_grid_blocks`）
///   の算出に使う実測 SM 数・SM あたり占有可能 block 数（またはホスト
///   指定値）。
/// - `tile`（イシュー #1347 追加）: [`TiledPipelineTile`] タグ。
///   `persistent_tile_count`／`persistent_block_threads`・
///   [`CudaGemm::launch_tiled_pipeline_persistent_f32`] の起動 config
///   導出が、64×64（`compile_tiled_pipeline_persistent_variant`）・
///   128×64（`compile_tiled_pipeline_persistent_128x64_variant`）の
///   どちらでコンパイルされたハンドルかをこのタグで判別する
///   （`TiledPipelineFunction` が同じ理由でタグを保持するのと同型。
///   `kernels_tiled_pipeline_128x64.rs` 冒頭コメント「位置づけ」参照）。
///
/// 生成手段は [`CudaGemm::compile_tiled_pipeline_persistent_variant`]
/// （64×64）・[`CudaGemm::compile_tiled_pipeline_persistent_128x64_variant`]
/// （128×64・イシュー #1347）のみ（いずれも `internal-diagnostics`
/// feature 限定の opt-in API。本番既定経路 [`CudaGemm::new`] は本型を
/// 一切生成しない＝コンパイルコストなし）。
///
/// イシュー #2299: 生成手段・利用箇所（`launch_tiled_pipeline_persistent_f32`・
/// `run_tiled_pipeline_persistent_f32`）はすべて既に `internal-diagnostics`
/// feature でゲート済みのため、feature 無効時は本型自体が never
/// constructed（dead code）になる。型定義ごと feature で gate する。
#[cfg(feature = "internal-diagnostics")]
pub struct PersistentTiledPipelineFunction {
    func: CudaFunction,
    context_ptr: usize,
    tile_counter: CudaSlice<u32>,
    num_sms: u32,
    blocks_per_sm: u32,
    tile: TiledPipelineTile,
}

#[cfg(feature = "internal-diagnostics")]
impl PersistentTiledPipelineFunction {
    /// このハンドルが保持するタイル構成タグ（[`TiledPipelineTile`]）。
    /// GB10 実機ベンチ（`examples/gemm_tiled_pipeline_persistent_bench.rs`）
    /// が解決済み構成を表示するための診断用アクセサ（イシュー #1347）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn tile(&self) -> TiledPipelineTile {
        self.tile
    }

    /// このハンドルの起動 grid が使う実測 SM 数（`persistent_grid_blocks`
    /// の引数）。ベンチが解決済み grid 容量を表示するための診断用
    /// アクセサ（イシュー #1347。128×64 が「smem 制約で 2 block/SM」と
    /// 主張するモジュールコメント〈`kernels_tiled_pipeline_128x64.rs`
    /// 冒頭「共有メモリ予算・ステージ範囲」節〉の実測確認・反証に使う）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn num_sms(&self) -> u32 {
        self.num_sms
    }

    /// このハンドルの起動 grid が使う SM あたり占有可能 block 数
    /// （`auto` 解決値、またはホスト指定値。[`Self::num_sms`] と同じ
    /// 動機の診断用アクセサ。イシュー #1347）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn blocks_per_sm(&self) -> u32 {
        self.blocks_per_sm
    }
}

/// persistent タイルキュー版 pipeline カーネルのコンパイル実体（イシュー
/// #1347）。64×64
/// （[`CudaGemm::compile_tiled_pipeline_persistent_variant`]）・128×64
/// （[`CudaGemm::compile_tiled_pipeline_persistent_128x64_variant`]）の
/// 両公開ラッパーが `tile` タグのみを変えて委譲する private 実装。
/// ソース生成・記述子・関数名・占有率照会のブロックスレッド数を
/// `tile` から導出する以外は、分割前の
/// `compile_tiled_pipeline_persistent_variant`（イシュー #1346 実装時点）
/// と同一のロジック（`internal-diagnostics` feature ゲート・エラー契約
/// を含む）。
#[cfg(feature = "internal-diagnostics")]
fn compile_tiled_pipeline_persistent_generic(
    device: &CudaDevice,
    tile: TiledPipelineTile,
    stages: u32,
    blocks_per_sm: Option<u32>,
) -> Result<PersistentTiledPipelineFunction, CudaError> {
    // 既定ステージ数は `LazyLock` キャッシュ済みのソースを使い、それ以外
    // のステージ数はオンデマンド生成（`_with_stages`）する。診断用途
    // （ベンチ・実機自己検証テスト）では既定ステージ数での複数回
    // コンパイルが典型的なため、毎回の文字列再構築コストを避ける
    // （`compile_tiled_pipeline`〈本番経路〉が既定ステージ数専用ソースを
    // 使うのと同じ判断）。
    let (source, block_m, block_n, block_k, func_name, descriptor_label): (
        std::borrow::Cow<'_, str>,
        u32,
        u32,
        u32,
        &'static str,
        &'static str,
    ) = match tile {
        TiledPipelineTile::Bm64Bn64 => {
            let source = if stages == kernels_tiled_pipeline::TP_DEFAULT_STAGES {
                std::borrow::Cow::Borrowed(
                    kernels_tiled_pipeline::tiled_pipeline_persistent_f32_source(),
                )
            } else {
                std::borrow::Cow::Owned(
                    kernels_tiled_pipeline::tiled_pipeline_persistent_f32_source_with_stages(
                        stages,
                    )?,
                )
            };
            (
                source,
                kernels_tiled_pipeline::TP_BM,
                kernels_tiled_pipeline::TP_BN,
                kernels_tiled_pipeline::TP_BK,
                "gemm_tiled_pipeline_persistent_f32",
                "tiled_pipeline_f32_persistent_variant",
            )
        }
        TiledPipelineTile::Bm128Bn64 => {
            let source = if stages == kernels_tiled_pipeline_128x64::TP128_DEFAULT_STAGES {
                std::borrow::Cow::Borrowed(
                    kernels_tiled_pipeline_128x64::tiled_pipeline_128x64_persistent_f32_source(),
                )
            } else {
                std::borrow::Cow::Owned(
                    kernels_tiled_pipeline_128x64::tiled_pipeline_128x64_persistent_f32_source_with_stages(
                        stages,
                    )?,
                )
            };
            (
                source,
                kernels_tiled_pipeline_128x64::TP128_BM,
                kernels_tiled_pipeline_128x64::TP128_BN,
                kernels_tiled_pipeline_128x64::TP128_BK,
                "gemm_tiled_pipeline_128x64_persistent_f32",
                "tiled_pipeline_f32_128x64_persistent_variant",
            )
        }
    };
    let descriptor = CudaKernelDescriptor::new_with_compiled_dims(
        descriptor_label,
        fandhe_ai_tensor_core::dispatch::GemmShape::new(0, 0, 0),
        block_m,
        block_n,
        block_k,
        stages,
        fandhe_ai_tensor_core::dispatch::DType::F32,
        CompiledDims::DYNAMIC_ALL,
    )?;
    let func = load_function_cached(device, descriptor, &source, func_name)?;

    let num_sms =
        device
            .multiprocessor_count()
            .ok_or_else(|| CudaError::TiledPipelineUnavailable {
                detail: "persistent tiled pipeline kernel requires \
                         CudaDevice::multiprocessor_count() (SM count query failed or \
                         unsupported on this device)"
                    .to_string(),
            })?;

    let block_threads = persistent_block_threads(tile);
    let blocks_per_sm = match blocks_per_sm {
        Some(0) => {
            return Err(CudaError::InvalidKernelConfig {
                detail: "compile_tiled_pipeline_persistent_generic blocks_per_sm must not \
                         be 0 (would produce a grid of 0 blocks)"
                    .to_string(),
            });
        }
        Some(v) => v,
        None => {
            let occupancy =
                func.occupancy_max_active_blocks_per_multiprocessor(block_threads, 0, None)?;
            if occupancy == 0 {
                return Err(CudaError::TiledPipelineUnavailable {
                    detail: "persistent tiled pipeline kernel occupancy query returned 0 \
                             active blocks per multiprocessor"
                        .to_string(),
                });
            }
            occupancy
        }
    };

    let context_ptr = Arc::as_ptr(device.context()) as usize;
    // 起動のたびに `launch_tiled_pipeline_persistent_f32` がストリーム
    // 順序でゼロ化するため確保時点の初期値は問わないが、`alloc_zeros`
    // で決定的な値にしておく（`internal-diagnostics` 限定の診断 API
    // のため過度な最適化はしない）。
    let tile_counter = device.stream().alloc_zeros::<u32>(1)?;

    Ok(PersistentTiledPipelineFunction {
        func,
        context_ptr,
        tile_counter,
        num_sms,
        blocks_per_sm,
        tile,
    })
}

/// VJP 専用 NT/TN 転置入口（イシュー #1214）の GPU 側 smem 転置カーネル
/// （`kernels_transpose::transpose_smem_source_f32(false)`。パディングの
/// み変種。swizzle 変種は #601 での A/B が未計測のため選ばない。
/// `docs/perf/cuda-gemm-transpose-ab.md` §2）を [`load_function_cached`]
/// 経由でロードする。`compile_tiled_pipeline` と同じ理由（`transpose.rs::
/// CudaTranspose::new` の 7 カーネル一括コンパイルとは独立に、`CudaGemm::
/// new` の早期 return には合流させず呼び出し元で `transpose_smem_f32_error`
/// として退避する）。
fn compile_transpose_smem_f32(device: &CudaDevice) -> Result<CudaFunction, CudaError> {
    let descriptor = CudaKernelDescriptor::new_with_compiled_dims(
        "transpose_smem_f32",
        fandhe_ai_tensor_core::dispatch::GemmShape::new(0, 0, 0),
        kernels_transpose::TRANSPOSE_TILE,
        kernels_transpose::TRANSPOSE_TILE,
        1,
        1,
        fandhe_ai_tensor_core::dispatch::DType::F32,
        CompiledDims::DYNAMIC_ALL,
    )?;
    load_function_cached(
        device,
        descriptor,
        &kernels_transpose::transpose_smem_source_f32(false),
        "transpose_smem_f32",
    )
}

/// [`wmma_tf32_launch_config`] の tiled pipeline 版。ブロックタイル
/// `kernels_tiled_pipeline::TP_BM/TP_BN`（64×64）を単位に `div_ceil` で
/// グリッドを構築する。ブロック次元は `TP_BLOCK_THREADS`（256）の 1 次元
/// （カーネル内で `tx = tid % TP_THREADS_X`・`ty = tid / TP_THREADS_X` へ
/// 分解する契約。`kernels_tiled_pipeline.rs` 参照）。末尾ブロックの余剰は
/// カーネル内の手動境界チェック（REQ-8）に委ねる契約は他 GEMM カーネルと
/// 共通。
/// イシュー #1343: `tile` タグ（[`TiledPipelineTile`]）に応じてブロック
/// タイル寸法・スレッド数を切り替える（従来は 64×64 固定だったが、128×64
/// 版〈#1343〉の追加に伴い一般化した。`TiledPipelineFunction::launch_config`
/// 経由でのみ呼ぶ契約とし、呼び出し元がタグと無関係な寸法を誤って選べない
/// ようにする）。末尾ブロックの余剰はカーネル内の手動境界チェック
/// （REQ-8）に委ねる契約はいずれのタイルでも共通。
fn tiled_pipeline_launch_config(tile: TiledPipelineTile, m: u32, n: u32) -> LaunchConfig {
    let (block_m, block_n, block_threads) = match tile {
        TiledPipelineTile::Bm64Bn64 => (
            kernels_tiled_pipeline::TP_BM,
            kernels_tiled_pipeline::TP_BN,
            kernels_tiled_pipeline::TP_BLOCK_THREADS,
        ),
        TiledPipelineTile::Bm128Bn64 => (
            kernels_tiled_pipeline_128x64::TP128_BM,
            kernels_tiled_pipeline_128x64::TP128_BN,
            kernels_tiled_pipeline_128x64::TP128_BLOCK_THREADS,
        ),
    };
    let grid_dim = (n.div_ceil(block_n), m.div_ceil(block_m), 1);
    LaunchConfig {
        grid_dim,
        block_dim: (block_threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// persistent タイルキュー版カーネルのブロックあたりスレッド数を
/// [`TiledPipelineTile`] タグから導出する（イシュー #1347。
/// `compile_tiled_pipeline_persistent_variant`／
/// `compile_tiled_pipeline_persistent_128x64_variant` の占有率照会・
/// `launch_tiled_pipeline_persistent_f32` の起動 `block_dim` の双方が本
/// 関数を単一の真実源として使う。現状どちらのタイルも 256 だが、
/// `tiled_pipeline_launch_config` と同じ理由で「値が偶然一致している」
/// ことに暗黙に依存せず、タグ経由で明示的に導出する）。
///
/// イシュー #2299: 呼び出し元 2 箇所（`compile_tiled_pipeline_persistent_
/// generic`・`launch_tiled_pipeline_persistent_f32`）はいずれも
/// `internal-diagnostics` feature 限定のため、feature 無効時は dead code。
#[cfg(feature = "internal-diagnostics")]
fn persistent_block_threads(tile: TiledPipelineTile) -> u32 {
    match tile {
        TiledPipelineTile::Bm64Bn64 => kernels_tiled_pipeline::TP_BLOCK_THREADS,
        TiledPipelineTile::Bm128Bn64 => kernels_tiled_pipeline_128x64::TP128_BLOCK_THREADS,
    }
}

// =====================================================================
// Stream-K（最終 wave 限定・固定順序 fixup。イシュー #1358）。
// =====================================================================
//
// `kernels_tiled_pipeline.rs`（Stream-K 本体・fixup カーネルソース）の
// ホスト側ハンドル・配布計画・起動 API。全て `internal-diagnostics`
// feature（既定 off）限定の opt-in 診断 API であり、本番既定経路
// （[`CudaGemm::new`]）は本節の型・関数を一切生成しない。

/// Stream-K 配布計画（出力タイル総数 `T`・grid 容量 `G`・K タイル数
/// `nk` から算出する GPU 不要の純粋データ）。
///
/// `full_tiles`（先頭 `F` 個。1 CTA が K 全体を担当する従来どおりの
/// タイル）と `remainder_tiles`（末尾 `R` 個。K 反復を `q` 幅ずつ
/// `sk_units` 個の SK 単位へ平坦配布するタイル）への分割・各 SK 単位の
/// 幅（`q`）・部分和スロットのストライド（`max_contributors`）を保持
/// する。生成は `streamk_plan`（`pub(crate)`。crate 内部限定のため doc link 化しない）
/// のみ。
///
/// # 決定性への関わり
///
/// 本構造体自体は数値計算を一切行わない（`u32` の整数のみ）。
/// `kernels_tiled_pipeline::TP_SK_KERNEL_PREFIX`（private const。doc link 化しない）
/// ドキュメンテーション
/// コメント「決定性の根拠」参照。
// イシュー #2299: 生成関数 `streamk_plan` の本番呼び出し元は
// `internal-diagnostics` feature 限定の起動経路だが、本構造体・
// `streamk_plan` 自体は GPU 非依存の純データ・純関数のため unit test
// からも feature 無効時に検証する（`any(test, feature)`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(any(test, feature = "internal-diagnostics"))]
pub struct StreamKPlan {
    /// 出力タイル総数 `T`（`persistent_tile_count`（private fn）と同じ
    /// `ceil(m/TP_BM) * ceil(n/TP_BN)`）。
    pub num_tiles: u32,
    /// grid 容量 `G`（`num_sms * blocks_per_sm`。`persistent_grid_blocks`
    /// （private fn）と異なり `num_tiles` へ頭打ちしない生値）。
    pub grid_capacity: u32,
    /// K タイル数 `nk`（`ceil(k / TP_BK)`。`k == 0` は 0）。
    pub num_k_tiles: u32,
    /// 先頭 `F` 個。1 CTA が K 全体を担当する full タイル数。
    pub full_tiles: u32,
    /// 末尾 `R` 個。K 反復を分割する残タイル数（0 なら非活性）。
    pub remainder_tiles: u32,
    /// SK 単位あたりの平坦 K タイル幅 `q`（非活性時は 0）。
    pub q: u32,
    /// SK 単位数 `U`（非活性時は 0）。
    pub sk_units: u32,
    /// 部分和スロットのタイルあたりストライド `MAXC`（非活性時は 0）。
    pub max_contributors: u32,
    /// 起動する grid のブロック数（`min(grid_capacity, total_units)` の
    /// 下限 1 クランプ。`persistent_grid_blocks`（private fn）と同じ判断）。
    pub grid_blocks: u32,
    /// タイル取得ループが配る単位総数（`full_tiles + sk_units`）。
    pub total_units: u32,
}

#[cfg(any(test, feature = "internal-diagnostics"))]
impl StreamKPlan {
    /// 残タイルの K 分割が実際に発生する（`remainder_tiles > 0`）かを
    /// 返す。`false` の場合、[`CudaGemm::launch_tiled_pipeline_streamk_f32`]
    /// は fixup カーネルの起動を省略する（全タイルが full タイル単位で
    /// `c` へ直接書かれるため、fixup が読む部分和が存在しない）。
    pub fn is_active(&self) -> bool {
        self.remainder_tiles > 0
    }
}

/// [`StreamKPlan`] を算出する GPU 不要の純関数（`#[cfg(test)]` の
/// ホストシミュレータテストで単位列の網羅性・一意性を検証する）。
///
/// `num_tiles`（`T`）・`grid_capacity`（`G`）・`num_k_tiles`（`nk`）から
/// [`kernels_tiled_pipeline`] モジュール冒頭コメント「Stream-K」節・
/// `TP_SK_KERNEL_PREFIX` ドキュメンテーションコメントと同一の整数演算で
/// 配布計画を導出する。`grid_capacity == 0` は
/// [`CudaGemm::compile_tiled_pipeline_streamk_variant`] が SM 数照会・
/// 占有率照会を経て渡すため実際には到達しないが、独立関数として
/// `CudaError::InvalidKernelConfig` を返す契約にしておく（fail-closed。
/// `persistent_grid_blocks` が同種の 0 除算防止を安全弁で行うのと異なり、
/// 本関数は `Result` を返せるため明示的に拒否する）。
///
/// `num_tiles == 0 || num_k_tiles == 0` は非活性（`remainder_tiles == 0`）
/// として扱い、[`CudaGemm::launch_tiled_pipeline_streamk_f32`]・
/// [`CudaGemm::run_tiled_pipeline_streamk_f32`] の `m == 0 || n == 0 || k
/// == 0` 早期 return 契約と整合させる（`persistent_tile_count` が
/// `m == 0 || n == 0` で `0` を返す契約と同型）。
///
/// 全ての中間計算は `u64` で行い、カーネル引数として渡す `int`
/// パラメータ（`full_tiles`／`total_units`／`q`／`max_contributors`／
/// `remainder_tiles`）・部分和スロット総数×`TP_BM*TP_BN` の `usize` 容量
/// が `i32::MAX` を超える場合は `CudaError::InvalidShape` で拒否する
/// （REQ-8・fail-closed。`persistent_tile_count` の同種オーバーフロー
/// 防止と同じ判断）。
///
/// イシュー #2299: `StreamKPlan` と同じ理由で `any(test, feature)` gate。
#[cfg(any(test, feature = "internal-diagnostics"))]
pub(crate) fn streamk_plan(
    num_tiles: u32,
    grid_capacity: u32,
    num_k_tiles: u32,
) -> Result<StreamKPlan, CudaError> {
    if grid_capacity == 0 {
        return Err(CudaError::InvalidKernelConfig {
            detail: "streamk_plan: grid_capacity must not be 0".to_string(),
        });
    }

    let t = u64::from(num_tiles);
    let g = u64::from(grid_capacity);
    let nk = u64::from(num_k_tiles);

    // 非活性となる 3 通り（`num_tiles == 0`／`num_k_tiles == 0`／
    // `T mod G == 0`〈端数タイルなし〉／`Q >= nk`〈平坦分割が単一タイル
    // 内に収まりタイル境界と完全整列するため split-K として無意味〉）を
    // 単一の `inactive` 分岐へ集約する（本ファイル冒頭コメント §3.1
    // 点 2〜3 の論証）。
    let inactive = |total: u64, g: u64| -> Result<StreamKPlan, CudaError> {
        let grid_blocks = total.min(g).max(1);
        Ok(StreamKPlan {
            num_tiles,
            grid_capacity,
            num_k_tiles,
            full_tiles: u32_from_u64_bounded(total, "streamk_plan full_tiles")?,
            remainder_tiles: 0,
            q: 0,
            sk_units: 0,
            max_contributors: 0,
            grid_blocks: u32_from_u64_bounded(grid_blocks, "streamk_plan grid_blocks")?,
            total_units: u32_from_u64_bounded(total, "streamk_plan total_units")?,
        })
    };

    if t == 0 || nk == 0 {
        return inactive(t, g);
    }

    let r = t % g;
    if r == 0 {
        return inactive(t, g);
    }

    let flat = r * nk;
    // ceil(flat / g)。`g >= 1` は関数冒頭で検証済み。
    let q = flat.div_ceil(g);
    if q == 0 || q >= nk {
        // Q >= nk: 平坦分割は各 SK 単位がちょうど 1 タイルに整列し
        // split-K として意味を持たない（本ファイル冒頭コメント §3.1
        // 点 3 の論証）。R := 0 として非活性へフォールバックする。
        return inactive(t, g);
    }

    let full_tiles = t - r;
    let u = flat.div_ceil(q);
    let total_units = full_tiles + u;
    // MAXC = floor((nk-1)/q) + 2（本ファイル冒頭コメント §3.1 点 5 の
    // 上限式。C(r) の実最大値以上であることをホストシミュレータテスト
    // が全域探索で確認する）。
    let max_contributors = (nk - 1) / q + 2;

    // REQ-8・fail-closed: 部分和スロット総数（`remainder_tiles *
    // max_contributors`）が [`CudaGemm::compile_tiled_pipeline_streamk_variant`]
    // が確保するバッファ容量（`3 * grid_capacity` スロット。§3.1 点 6
    // `R*MAXC < 3G` の証明）を超えないことを検査する。理論上は常に
    // 成立するはずだが、証明の実装ミスを検出する安全弁として起動前に
    // 検査する（実際のバッファ長との突合は
    // `CudaGemm::compile_tiled_pipeline_streamk_variant`／
    // `launch_tiled_pipeline_streamk_f32` 側で別途行う）。
    let total_slots = r * max_contributors;
    if total_slots > 3 * g {
        return Err(CudaError::InvalidShape {
            detail: format!(
                "streamk_plan: computed slot count {total_slots} exceeds the proven upper \
                 bound 3*grid_capacity={} (num_tiles={num_tiles}, grid_capacity={grid_capacity}, \
                 num_k_tiles={num_k_tiles}); this indicates a logic error in the distribution \
                 plan, not an environment condition",
                3 * g
            ),
        });
    }

    let grid_blocks = total_units.min(g).max(1);

    Ok(StreamKPlan {
        num_tiles,
        grid_capacity,
        num_k_tiles,
        full_tiles: u32_from_u64_bounded(full_tiles, "streamk_plan full_tiles")?,
        remainder_tiles: u32_from_u64_bounded(r, "streamk_plan remainder_tiles")?,
        q: u32_from_u64_bounded(q, "streamk_plan q")?,
        sk_units: u32_from_u64_bounded(u, "streamk_plan sk_units")?,
        max_contributors: u32_from_u64_bounded(max_contributors, "streamk_plan max_contributors")?,
        grid_blocks: u32_from_u64_bounded(grid_blocks, "streamk_plan grid_blocks")?,
        total_units: u32_from_u64_bounded(total_units, "streamk_plan total_units")?,
    })
}

/// `u64` 中間値を `i32::MAX` 以下（カーネル `int` 引数として安全に渡せる
/// 範囲）で `u32` へ変換する。[`persistent_tile_count`] の同種オーバー
/// フロー検査と同じ判断（REQ-8・fail-closed）。
///
/// イシュー #2299: `StreamKPlan`／`streamk_plan` と同じ理由で
/// `any(test, feature)` gate。
#[cfg(any(test, feature = "internal-diagnostics"))]
fn u32_from_u64_bounded(value: u64, context: &str) -> Result<u32, CudaError> {
    if value > u64::from(i32::MAX as u32) {
        return Err(CudaError::InvalidShape {
            detail: format!(
                "{context}: value {value} overflows i32 (kernel launch argument bound, limit={})",
                i32::MAX
            ),
        });
    }
    Ok(value as u32)
}

/// `kernels_tiled_pipeline::TP_SK_KERNEL_PREFIX`／
/// `kernels_tiled_pipeline::TP_SK_FIXUP_KERNEL`（いずれも private const。doc link 化
/// しない）のコンパイル済みハンドル
/// （イシュー #1358）。64×64 タイル固定（`kernels_tiled_pipeline::TP_BM`／
/// `TP_BN`。128×64 版は対象外。実装計画 §2「対象外」）。
///
/// - `sk_func`／`fixup_func`: 同一ソース（Stream-K 本体・fixup 両方を
///   含む 1 コンパイル単位）から `func_name` のみ変えてロードした 2 個の
///   `CudaFunction`（[`CudaGemm::compile_tiled_pipeline_streamk_variant`] 参照）。
/// - `context_ptr`: [`PersistentTiledPipelineFunction`] と同じ理由
///   （生成元 context の型的封じ込め）。
/// - `unit_counter`: `PersistentTiledPipelineFunction::tile_counter`（private field。
///   doc link 化しない）と
///   同じ役割（起動ごとにゼロ化する `unsigned int` カウンタ 1 個）。
/// - `partials`: 部分和バッファ。長さ固定 `3 * grid_capacity * TP_BM *
///   TP_BN`（`grid_capacity = num_sms * blocks_per_sm`）floats。`R*MAXC
///   < 3*grid_capacity` の証明（`streamk_plan`（`pub(crate)`）ドキュメンテーション
///   コメント参照）により、任意の形状で per-launch 再確保・memset なしに
///   使い回せる（`unit_counter` のみ起動ごとにゼロ化する。`partials` は
///   各起動で書かれるスロットが必ず先に書かれてから読まれるため memset
///   不要。実装計画 §3.1 点 6・advisor 指摘）。
/// - `num_sms`／`blocks_per_sm`: [`PersistentTiledPipelineFunction`] と
///   同じ意味（`grid_capacity = num_sms * blocks_per_sm`）。
///
/// イシュー #2299: 生成手段（`compile_tiled_pipeline_streamk_variant`）・
/// 利用箇所（`launch_tiled_pipeline_streamk_f32`・
/// `run_tiled_pipeline_streamk_f32`）はすべて `internal-diagnostics`
/// feature 限定のため、feature 無効時は本型自体が dead code。
#[cfg(feature = "internal-diagnostics")]
pub struct StreamKTiledPipelineFunction {
    sk_func: CudaFunction,
    fixup_func: CudaFunction,
    context_ptr: usize,
    unit_counter: CudaSlice<u32>,
    partials: CudaSlice<f32>,
    num_sms: u32,
    blocks_per_sm: u32,
}

#[cfg(feature = "internal-diagnostics")]
impl StreamKTiledPipelineFunction {
    /// このハンドルの起動 grid 容量（`num_sms * blocks_per_sm`。
    /// [`StreamKPlan::grid_capacity`] に渡す値）。ベンチ・実機自己検証
    /// テストが配布計画を事前計算するための診断用アクセサ
    /// （[`PersistentTiledPipelineFunction::num_sms`] と同じ動機）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn grid_capacity(&self) -> u32 {
        self.num_sms.saturating_mul(self.blocks_per_sm)
    }

    /// このハンドルが確保した部分和バッファの容量（要素数。診断用。
    /// `3 * grid_capacity() * TP_BM * TP_BN`）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn partials_capacity_len(&self) -> usize {
        self.partials.len()
    }
}

/// [`StreamKTiledPipelineFunction`] をコンパイルする（イシュー #1358）。
/// `compile_tiled_pipeline_persistent_generic` と同じロジック
/// （ソース生成の `LazyLock` 既定ステージ最適化・SM 数照会・占有率照会・
/// `blocks_per_sm` 明示指定）に加え、Stream-K 固有の 2 点を行う:
///
/// 1. Stream-K 本体・fixup の 2 関数を同一ソース・同一記述子で
///    `load_function_cached`（`crate::module_cache` の private fn）へ 2 回渡す。ソース・記述子（キー）が
///    同一のため 2 回目の呼び出しは（プロセス内 LRU がヒットしていれば）
///    モジュール再コンパイルなしで `func_name` 違いの関数ロードのみに
///    なる（`module_cache.rs::load_function_cached` のキャッシュキーが
///    `descriptor` と `source` のみに依存する契約。advisor 指摘: fixup
///    にも同一記述子を使うことでキャッシュヒットを活かす）。
/// 2. 部分和バッファ `partials`（`3 * grid_capacity * TP_BM * TP_BN`
///    floats。[`StreamKTiledPipelineFunction`] ドキュメンテーション
///    コメント参照）を確保する。`u64` で確保サイズを計算し `usize` へ
///    収まることを検証する（REQ-8・fail-closed）。
///
/// **公開面ゲート**: `compile_tiled_pipeline_persistent_variant` と同じ
/// `internal-diagnostics` feature（既定 off）でゲートする。
#[cfg(feature = "internal-diagnostics")]
impl CudaGemm {
    pub fn compile_tiled_pipeline_streamk_variant(
        device: &CudaDevice,
        stages: u32,
        blocks_per_sm: Option<u32>,
    ) -> Result<StreamKTiledPipelineFunction, CudaError> {
        let source: std::borrow::Cow<'_, str> = if stages
            == kernels_tiled_pipeline::TP_DEFAULT_STAGES
        {
            std::borrow::Cow::Borrowed(kernels_tiled_pipeline::tiled_pipeline_streamk_f32_source())
        } else {
            std::borrow::Cow::Owned(
                kernels_tiled_pipeline::tiled_pipeline_streamk_f32_source_with_stages(stages)?,
            )
        };

        let descriptor = CudaKernelDescriptor::new_with_compiled_dims(
            "tiled_pipeline_f32_streamk_variant",
            fandhe_ai_tensor_core::dispatch::GemmShape::new(0, 0, 0),
            kernels_tiled_pipeline::TP_BM,
            kernels_tiled_pipeline::TP_BN,
            kernels_tiled_pipeline::TP_BK,
            stages,
            fandhe_ai_tensor_core::dispatch::DType::F32,
            CompiledDims::DYNAMIC_ALL,
        )?;
        // 同一ソース・同一記述子で 2 回ロードする（本関数ドキュメンテーション
        // コメント点 1 参照）。
        let sk_func = load_function_cached(
            device,
            descriptor.clone(),
            &source,
            "gemm_tiled_pipeline_streamk_f32",
        )?;
        let fixup_func = load_function_cached(
            device,
            descriptor,
            &source,
            "gemm_tiled_pipeline_streamk_fixup_f32",
        )?;

        let num_sms =
            device
                .multiprocessor_count()
                .ok_or_else(|| CudaError::TiledPipelineUnavailable {
                    detail: "streamk tiled pipeline kernel requires \
                             CudaDevice::multiprocessor_count() (SM count query failed or \
                             unsupported on this device)"
                        .to_string(),
                })?;

        let block_threads = kernels_tiled_pipeline::TP_BLOCK_THREADS;
        let blocks_per_sm = match blocks_per_sm {
            Some(0) => {
                return Err(CudaError::InvalidKernelConfig {
                    detail: "compile_tiled_pipeline_streamk_variant blocks_per_sm must not be 0 \
                             (would produce a grid of 0 blocks)"
                        .to_string(),
                });
            }
            Some(v) => v,
            None => {
                let occupancy = sk_func.occupancy_max_active_blocks_per_multiprocessor(
                    block_threads,
                    0,
                    None,
                )?;
                if occupancy == 0 {
                    return Err(CudaError::TiledPipelineUnavailable {
                        detail: "streamk tiled pipeline kernel occupancy query returned 0 active \
                                 blocks per multiprocessor"
                            .to_string(),
                    });
                }
                occupancy
            }
        };

        let grid_capacity_u64 = u64::from(num_sms) * u64::from(blocks_per_sm);
        // partials 容量 = 3 * grid_capacity * TP_BM * TP_BN（[`streamk_plan`]
        // が証明する R*MAXC < 3*grid_capacity の上限。u64 で計算してから
        // usize へ収まることを検証する）。
        let partials_elems_u64 = grid_capacity_u64
            .checked_mul(3)
            .and_then(|v| v.checked_mul(u64::from(kernels_tiled_pipeline::TP_BM)))
            .and_then(|v| v.checked_mul(u64::from(kernels_tiled_pipeline::TP_BN)))
            .ok_or_else(|| CudaError::InvalidShape {
                detail: format!(
                    "compile_tiled_pipeline_streamk_variant: partials buffer element count \
                     overflows u64 (num_sms={num_sms}, blocks_per_sm={blocks_per_sm})"
                ),
            })?;
        let partials_elems =
            usize::try_from(partials_elems_u64).map_err(|_| CudaError::InvalidShape {
                detail: format!(
                    "compile_tiled_pipeline_streamk_variant: partials buffer element count \
                 {partials_elems_u64} does not fit in usize on this platform"
                ),
            })?;

        let context_ptr = Arc::as_ptr(device.context()) as usize;
        // 起動のたびに `launch_tiled_pipeline_streamk_f32` がストリーム順序で
        // ゼロ化するため確保時点の初期値は問わないが、`alloc_zeros` で
        // 決定的な値にしておく（`compile_tiled_pipeline_persistent_generic`
        // と同じ判断）。
        let unit_counter = device.stream().alloc_zeros::<u32>(1)?;
        // `partials` はスロットが必ず先に書かれてから読まれる契約
        // （[`StreamKTiledPipelineFunction`] ドキュメンテーションコメント
        // 参照）のため memset は不要だが、確保時点の値を決定的にしておく
        // 判断は `unit_counter` と揃える（診断 API のため過度な最適化はしない）。
        let partials = device.stream().alloc_zeros::<f32>(partials_elems)?;

        Ok(StreamKTiledPipelineFunction {
            sk_func,
            fixup_func,
            context_ptr,
            unit_counter,
            partials,
            num_sms,
            blocks_per_sm,
        })
    }
}

/// [`kernel_specs`] の要素型。診断・ログ用ラベル（`label`）・NVRTC ソース
/// （`source`）・ロードする関数名（`func_name`）に加え、イシュー #1024 で
/// `module_cache`／NVRTC ディスクキャッシュへ結線するためのキー識別
/// メタデータ（`block_m`/`block_n`/`block_k`/`stages`/`dtype`）を持つ。
///
/// `block_*`/`stages` は実際の起動パラメータ（[`launch_config`] 等が別途
/// 保持する）ではなく、[`crate::nvrtc::CudaKernelDescriptor`] のキャッシュ
/// キーを一意にするための識別メタデータに過ぎない（一意性の本体は
/// [`Self::descriptor`] が保持する `source` 全文＋`kernel_name`。
/// `CudaKernelDescriptor` ドキュメンテーションコメント「フィールドは
/// private + getter とし」節参照）。
#[derive(Debug, Clone, Copy)]
pub(crate) struct GemmKernelSpec {
    pub(crate) label: &'static str,
    pub(crate) source: &'static str,
    pub(crate) func_name: &'static str,
    block_m: u32,
    block_n: u32,
    block_k: u32,
    stages: u32,
    dtype: fandhe_ai_tensor_core::dispatch::DType,
}

impl GemmKernelSpec {
    /// `self` から [`crate::nvrtc::CudaKernelDescriptor`] を導出する
    /// （イシュー #1024）。`CudaGemm::new` が構築する各カーネルは shape
    /// 特化を行わない（同一 device 上では常に同一ソース・同一パラメータ
    /// でコンパイルする）ため、`shape` は全次元 sentinel `0`・
    /// `compiled_dims` は [`CompiledDims::DYNAMIC_ALL`] を渡す
    /// （`kernels_mma.rs::RenderedMmaKernel::cache_descriptor` が
    /// shape 特化ありの場合に個別次元を `Static`/`Dynamic` へ振り分けるのと
    /// 対照的に、本経路は形状非依存の固定カーネルのみを扱うため常に
    /// 全次元動的固定でよい）。
    pub(crate) fn descriptor(&self) -> Result<CudaKernelDescriptor, CudaError> {
        CudaKernelDescriptor::new_with_compiled_dims(
            self.label,
            fandhe_ai_tensor_core::dispatch::GemmShape::new(0, 0, 0),
            self.block_m,
            self.block_n,
            self.block_k,
            self.stages,
            self.dtype,
            CompiledDims::DYNAMIC_ALL,
        )
    }
}

/// `CudaGemm::new` が 1 回の構築で NVRTC コンパイル・ロードする 8 カーネル
/// の [`GemmKernelSpec`] 組の**唯一の真実源**。
///
/// 順序は naive f32/f16・tiled f32/f16・tiled_bias_act_f32（先頭 5 件、
/// `?` 早期 return に合流する必須カーネル）・wmma_tf32・wmma_tf32_opt・
/// wmma_tf32_staged（末尾 3 件、失敗を `Option` へ退避するフォールバック
/// カーネル）の順に固定する。先頭 5 件は [`CudaGemm::new`] が本関数の
/// スライスを直接ループして [`crate::module_cache::load_function_cached`]
/// （イシュー #1024。module_cache／NVRTC ディスクキャッシュ経由）を呼ぶ
/// ため実装上ずれようがなく、末尾 3 件は [`compile_wmma_tf32`]／
/// [`compile_wmma_tf32_opt`]／[`compile_wmma_tf32_staged`] がそれぞれ本関数
/// の対応要素を取得する（これらは失敗を `Option` へ退避するフォールバック
/// 方式のため、先頭 5 件と同じ単純ループへは合流させない。個別関数化の
/// 理由は各関数のドキュメンテーションコメント参照）。
///
/// `crates/backend-cuda/src/init_cost_diag_tests.rs`（イシュー #926 の
/// フェーズ分解診断テスト）も本関数をそのまま呼び出し、8 カーネルの
/// 内訳を個別計測する。以前は同テストファイル側に本関数と同一内容を
/// 手作業で複製していたが、本番側でカーネルの追加・削除・ソース差し替え
/// が起きても診断側の一覧が追従せず乖離しうるため、単一の `pub(crate)`
/// 関数へ統合した（Review #945 P2 指摘）。
pub(crate) fn kernel_specs() -> [GemmKernelSpec; 8] {
    use fandhe_ai_tensor_core::dispatch::DType;
    [
        GemmKernelSpec {
            label: "naive_f32",
            source: kernels::NAIVE_F32,
            func_name: "gemm_naive_f32",
            block_m: NAIVE_BLOCK_DIM.0,
            block_n: NAIVE_BLOCK_DIM.1,
            block_k: 1,
            stages: 1,
            dtype: DType::F32,
        },
        GemmKernelSpec {
            label: "naive_f16",
            source: kernels::NAIVE_F16,
            func_name: "gemm_naive_f16",
            block_m: NAIVE_BLOCK_DIM.0,
            block_n: NAIVE_BLOCK_DIM.1,
            block_k: 1,
            stages: 1,
            dtype: DType::F16,
        },
        GemmKernelSpec {
            label: "tiled_f32",
            source: kernels::TILED_F32,
            func_name: "gemm_tiled_f32",
            block_m: kernels::TILED_F32_BM,
            block_n: kernels::TILED_F32_BN,
            block_k: kernels::TILED_F32_BK,
            stages: 1,
            dtype: DType::F32,
        },
        GemmKernelSpec {
            label: "tiled_f16",
            source: kernels::TILED_F16,
            func_name: "gemm_tiled_f16",
            block_m: kernels::TILE,
            block_n: kernels::TILE,
            block_k: kernels::TILE,
            stages: 1,
            dtype: DType::F16,
        },
        GemmKernelSpec {
            label: "tiled_bias_act_f32",
            source: kernels::TILED_BIAS_ACT_F32,
            func_name: "gemm_tiled_bias_act_f32",
            block_m: kernels::TILED_F32_BM,
            block_n: kernels::TILED_F32_BN,
            block_k: kernels::TILED_F32_BK,
            stages: 1,
            dtype: DType::F32,
        },
        GemmKernelSpec {
            label: "wmma_tf32",
            source: kernels::WMMA_TF32_F32,
            func_name: "gemm_wmma_tf32",
            block_m: kernels::WMMA_TF32_BLOCK_M,
            block_n: kernels::WMMA_TF32_BLOCK_N,
            block_k: kernels::WMMA_TF32_K_TILE,
            stages: 1,
            dtype: DType::F32,
        },
        GemmKernelSpec {
            label: "wmma_tf32_opt",
            source: kernels_wmma_opt::wmma_tf32_f32_opt_source(),
            func_name: "gemm_wmma_tf32_opt",
            block_m: kernels_wmma_opt::WMMA_TF32_OPT_BLOCK_M,
            block_n: kernels_wmma_opt::WMMA_TF32_OPT_BLOCK_N,
            block_k: kernels_wmma_opt::WMMA_TF32_OPT_K_TILE,
            stages: 1,
            dtype: DType::F32,
        },
        GemmKernelSpec {
            label: "wmma_tf32_staged",
            source: kernels_wmma_opt::wmma_tf32_f32_staged_source(),
            func_name: "gemm_wmma_tf32_staged",
            block_m: kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_M,
            block_n: kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_N,
            block_k: kernels_wmma_opt::WMMA_TF32_STAGED_K_TILE,
            stages: kernels_wmma_opt::WMMA_TF32_STAGED_STAGES,
            dtype: DType::F32,
        },
    ]
}

/// WMMA(TF32) カーネル（[`kernel_specs`] index 5）を単独で
/// [`load_function_cached`]（module_cache／NVRTC ディスクキャッシュ経由。
/// イシュー #1024）経由でロードする。`CudaGemm::new` から呼ばれ、戻り値の
/// `Err` は naive/tiled 4 カーネルの `?` 早期 return には合流させず、
/// 呼び出し元で `wmma_tf32_error` として退避する（[`CudaGemm::wmma_tf32`]
/// フィールドのドキュメンテーションコメント参照。レビュー指摘 #62）。
fn compile_wmma_tf32(device: &CudaDevice) -> Result<CudaFunction, CudaError> {
    let spec = kernel_specs()[5];
    load_function_cached(device, spec.descriptor()?, spec.source, spec.func_name)
}

/// `kernels::WMMA_TF32_BLOCK_M`／`WMMA_TF32_BLOCK_N`（ブロックタイル一辺）を
/// 単位に `m`/`n` を `div_ceil` で包含するグリッド次元を構築する。
///
/// naive/tiled 版の [`launch_config`] は「ブロック次元（スレッド形状）＝
/// タイル一辺」の 1:1 対応を前提にグリッドを導出するが、WMMA カーネルは
/// スレッド形状（[`WMMA_TF32_BLOCK_DIM`]、4 warp を 1 次元 128 スレッドに
/// 束ねた形）とタイル一辺（32×32、2×2 warp グリッド）が異なるため、
/// 専用のグリッド計算関数として分離する。末尾ブロックの余剰スレッドは
/// カーネル内の手動境界チェック（REQ-8）に委ねる契約は共通。
fn wmma_tf32_launch_config(m: u32, n: u32) -> LaunchConfig {
    let grid_dim = (
        n.div_ceil(kernels::WMMA_TF32_BLOCK_N),
        m.div_ceil(kernels::WMMA_TF32_BLOCK_M),
        1,
    );
    LaunchConfig {
        grid_dim,
        block_dim: WMMA_TF32_BLOCK_DIM,
        shared_mem_bytes: 0,
    }
}

/// `kernels::TILED_F32_BM`／`TILED_F32_BN`（ブロックタイル一辺）を単位に
/// `m`/`n` を `div_ceil` で包含するグリッド次元を構築する（イシュー
/// #1032）。
///
/// [`wmma_tf32_launch_config`] と同じ理由（該当コメント参照）: レジスタ
/// ブロッキング版 tiled f32 カーネルはスレッド形状（[`TILED_F32_BLOCK_DIM`]、
/// 16x16=256 スレッド）とタイル一辺（64×64）が「ブロック次元＝タイル
/// 一辺」の旧 [`launch_config`] 前提から外れるため、専用のグリッド計算
/// 関数として分離する。末尾ブロックの余剰はカーネル内の手動境界チェック
/// （REQ-8）に委ねる契約は共通。
fn tiled_f32_launch_config(m: u32, n: u32) -> LaunchConfig {
    let grid_dim = (
        n.div_ceil(kernels::TILED_F32_BN),
        m.div_ceil(kernels::TILED_F32_BM),
        1,
    );
    LaunchConfig {
        grid_dim,
        block_dim: TILED_F32_BLOCK_DIM,
        shared_mem_bytes: 0,
    }
}

/// WMMA(TF32) opt カーネル（[`kernel_specs`] index 6）を単独で
/// [`load_function_cached`] 経由でロードする。[`compile_wmma_tf32`] と
/// 同じ理由（レビュー指摘 #62 の踏襲）で `CudaGemm::new` の早期 return には
/// 合流させず、呼び出し元で `wmma_tf32_opt_error` として退避する。
fn compile_wmma_tf32_opt(device: &CudaDevice) -> Result<CudaFunction, CudaError> {
    let spec = kernel_specs()[6];
    load_function_cached(device, spec.descriptor()?, spec.source, spec.func_name)
}

/// [`wmma_tf32_launch_config`] の opt 版。ブロックタイル
/// `kernels_wmma_opt::WMMA_TF32_OPT_BLOCK_M/N`（64×64）を単位に `div_ceil`
/// でグリッドを構築する。末尾ブロックの余剰は opt カーネル内の手動境界
/// チェック（REQ-8）に委ねる契約は基本版と共通。
fn wmma_tf32_opt_launch_config(m: u32, n: u32) -> LaunchConfig {
    let grid_dim = (
        n.div_ceil(kernels_wmma_opt::WMMA_TF32_OPT_BLOCK_N),
        m.div_ceil(kernels_wmma_opt::WMMA_TF32_OPT_BLOCK_M),
        1,
    );
    LaunchConfig {
        grid_dim,
        block_dim: WMMA_TF32_OPT_BLOCK_DIM,
        shared_mem_bytes: 0,
    }
}

/// WMMA(TF32) opt-staged カーネル（イシュー #500・[`kernel_specs`] index 7）
/// を単独で [`load_function_cached`] 経由でロードする。
/// [`compile_wmma_tf32_opt`] と同じ理由で `CudaGemm::new` の早期 return には
/// 合流させず、呼び出し元で `wmma_tf32_staged_error` として退避する。
fn compile_wmma_tf32_staged(device: &CudaDevice) -> Result<CudaFunction, CudaError> {
    let spec = kernel_specs()[7];
    load_function_cached(device, spec.descriptor()?, spec.source, spec.func_name)
}

/// [`compile_wmma_tf32_staged`]（[`kernel_specs`] index 7）と同一のブロック
/// タイル・段数メタデータを流用しつつ `kernel_name` のみ
/// `"wmma_tf32_staged_swizzle"` へ差し替えた
/// [`crate::nvrtc::CudaKernelDescriptor`] を構築する。
///
/// swizzle 変種は `group_width`（実行時に `device.multiprocessor_count()`
/// から導出。[`CudaGemm::new`] 参照）によってソース文字列が変わるため
/// [`kernel_specs`] の固定配列には含めない。`kernel_name` を base
/// （`"wmma_tf32_staged"`）と分けるのは、同一 `kernel_name`・異なる
/// `source` のキーが `CudaKernelCacheKey` の `Hash`/`Eq`（`source` を含む）
/// 上は別エントリになる（ソース全文比較のため誤ヒットはしない）ものの、
/// ディスクキャッシュのディレクトリ命名（`kernel.<name>.<hash>`）が
/// base と衝突しないようにするため（イシュー #1024）。
fn wmma_tf32_staged_swizzle_descriptor() -> Result<CudaKernelDescriptor, CudaError> {
    let base = kernel_specs()[7];
    CudaKernelDescriptor::new_with_compiled_dims(
        "wmma_tf32_staged_swizzle",
        fandhe_ai_tensor_core::dispatch::GemmShape::new(0, 0, 0),
        base.block_m,
        base.block_n,
        base.block_k,
        base.stages,
        base.dtype,
        CompiledDims::DYNAMIC_ALL,
    )
}

/// [`wmma_tf32_opt_launch_config`] の staged 版。ブロックタイル
/// `kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_M/N`（64×64。既存 opt 版と
/// 同一）を単位に `div_ceil` でグリッドを構築する。
fn wmma_tf32_staged_launch_config(m: u32, n: u32) -> LaunchConfig {
    let grid_dim = (
        n.div_ceil(kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_N),
        m.div_ceil(kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_M),
        1,
    );
    LaunchConfig {
        grid_dim,
        block_dim: WMMA_TF32_STAGED_BLOCK_DIM,
        shared_mem_bytes: 0,
    }
}

impl CudaGemm {
    /// `device` 上で naive／tiled GEMM カーネル（f32/f16 各 2 種）を NVRTC
    /// コンパイルし保持するハンドルを構築する。
    ///
    /// 手順: `kernels::{NAIVE_F32,NAIVE_F16,TILED_F32,TILED_F16}` を
    /// `device.arch()` 向けに `nvrtc::compile_ptx` でコンパイル →
    /// `device.context().load_module()` →
    /// `load_function("gemm_naive_f32"/"gemm_naive_f16"/"gemm_tiled_f32"/
    /// "gemm_tiled_f16")`。カーネルコンパイル自体は `CudaDevice::new` と
    /// 同じく `libnvrtc` 不在時に `CudaError::NvrtcUnavailable` を返す
    /// （`compile_ptx` のプローブゲートを経由。panic しない）。
    ///
    /// WMMA(TF32) カーネル（`kernels::WMMA_TF32_F32`）のコンパイル・ロードは
    /// 上記 4 カーネルとは独立に扱う（レビュー指摘 #62）。`#include <mma.h>`
    /// の解決失敗や compute capability 8.0 未満といった、naive/tiled より
    /// 広い環境で失敗しうるため、失敗しても `new` 全体を `Err` にせず
    /// `wmma_tf32` を `None`・detail を `wmma_tf32_error` に保持する
    /// （`Self::wmma_tf32` フィールドのドキュメンテーションコメント
    /// 参照）。これにより NVRTC が `<mma.h>` を解決できない・compute
    /// capability 8.0 未満の環境でも naive/tiled 4 カーネルは引き続き
    /// 使用可能なままになる。f16 WMMA 経路（`gemm_wmma.rs::CudaWmmaGemm::new`。
    /// #61）は NVRTC コンパイルを試みる前に `device.compute_capability()` で
    /// cc≥7.0 を検査し `CudaError::TensorCoreUnsupported` を返す事前ゲート
    /// 方式だが、本経路は事前ゲートを設けず NVRTC コンパイル結果（成功／
    /// 失敗）のみで可否を判定する事後判定方式を採る。TF32 WMMA が要求する
    /// cc≥8.0 は `m16n16k8` TF32 fragment 命令が非対応アーキテクチャ向け
    /// PTX を生成しようとした際に NVRTC が拒否することで間接的に検査される
    /// （実機での網羅検証は未実施。`docs/cuda-tensor-core-design.md` 参照）。
    pub fn new(device: &CudaDevice) -> Result<Self, CudaError> {
        // naive f32/f16・tiled f32/f16・tiled_bias_act_f32（イシュー #599。
        // epilogue 融合カーネルも naive/tiled と同様 `#include` を使わず全
        // compute capability で成立するため、WMMA(TF32) 系のような Option
        // 化・失敗の退避は行わず、`new` の早期 return（`?`）に合流させる）の
        // 5 カーネルは [`kernel_specs`]（本番・イシュー #926 診断テストの
        // 双方が参照する単一の真実源。Review #945 P2 指摘）の先頭 5 要素を
        // [`load_function_cached`]（module_cache／NVRTC ディスクキャッシュ
        // 経由。イシュー #1024）でロードする（固定長配列の直接インデックス
        // 参照のため、本番経路で禁止される `unwrap`/`expect` を要素取得に
        // 必要としない。`.claude/rules/coding-rust.md`）。
        let specs = kernel_specs();

        let spec = specs[0];
        let naive_f32 =
            load_function_cached(device, spec.descriptor()?, spec.source, spec.func_name)?;

        let spec = specs[1];
        let naive_f16 =
            load_function_cached(device, spec.descriptor()?, spec.source, spec.func_name)?;

        let spec = specs[2];
        let tiled_f32 =
            load_function_cached(device, spec.descriptor()?, spec.source, spec.func_name)?;

        let spec = specs[3];
        let tiled_f16 =
            load_function_cached(device, spec.descriptor()?, spec.source, spec.func_name)?;

        let spec = specs[4];
        let tiled_bias_act_f32 =
            load_function_cached(device, spec.descriptor()?, spec.source, spec.func_name)?;

        // `kernels::WMMA_TF32_F32` はブロックタイル（M/N=32）を warp タイル
        // （WMMA_TF32_FRAG=16）の 2x2 グリッドに割ることを前提にしており、
        // `WMMA_TF32_THREADS`（128 = 4 warp）ともこの分割数と対応する。この
        // 不変条件はカーネルソースの定数変更で壊れうるため、実行時条件に
        // 依存しないコンパイル時 const アサーションで機械検査する
        // （レビュー指摘 #62: `debug_assert_eq!` は release ビルドで消え、
        // かつ CUDA 非搭載の通常 CI ではこの `new` 自体が実行されないため、
        // 従来の位置では実質的に検査されていなかった）。
        const _: () = assert!(kernels::WMMA_TF32_BLOCK_M.is_multiple_of(kernels::WMMA_TF32_FRAG));
        const _: () = assert!(kernels::WMMA_TF32_BLOCK_N.is_multiple_of(kernels::WMMA_TF32_FRAG));
        const _: () = assert!(
            (kernels::WMMA_TF32_BLOCK_M / kernels::WMMA_TF32_FRAG)
                * (kernels::WMMA_TF32_BLOCK_N / kernels::WMMA_TF32_FRAG)
                * 32
                == kernels::WMMA_TF32_THREADS
        );

        // `<mma.h>` は NVRTC 組み込みで解決できないため、include_paths なしの
        // 初回試行は失敗し `nvrtc::compile_ptx` の 2 段目フォールバック
        // （`CUDA_INCLUDE_PATH` または既知候補パス）を経由する契約
        // （`nvrtc.rs` ドキュメンテーションコメント・設計メモ 3.2 節「NVRTC
        // ヘッダ問題」参照。本モジュールは `compile_ptx` に手を加えない）。
        // 上記 4 カーネルと異なり `?` で早期 return せず、失敗を
        // `wmma_tf32_error` に退避して naive/tiled の可用性から切り離す
        // （`Self::wmma_tf32` フィールドのドキュメンテーションコメント参照）。
        let (wmma_tf32, wmma_tf32_error) = match compile_wmma_tf32(device) {
            Ok(func) => (Some(func), None),
            Err(e) => (None, Some(e.to_string())),
        };

        // TASK-11.1d（#63）: `kernels_wmma_opt::wmma_tf32_f32_opt_source()` はブロック
        // タイル（M/N=64）を warp タイル（WARP_TILE=32）の 2x2 グリッドに
        // 割ることを前提にしており、`WMMA_TF32_OPT_THREADS`（128 = 4 warp）
        // ともこの分割数と対応する。上記 `WMMA_TF32_BLOCK_M/N` const アサー
        // ションと同じ理由（レビュー指摘 #62 の踏襲）でコンパイル時に検査
        // する。
        const _: () = assert!(
            kernels_wmma_opt::WMMA_TF32_OPT_BLOCK_M
                .is_multiple_of(kernels_wmma_opt::WMMA_TF32_OPT_WARP_TILE)
        );
        const _: () = assert!(
            kernels_wmma_opt::WMMA_TF32_OPT_BLOCK_N
                .is_multiple_of(kernels_wmma_opt::WMMA_TF32_OPT_WARP_TILE)
        );
        const _: () = assert!(
            (kernels_wmma_opt::WMMA_TF32_OPT_BLOCK_M / kernels_wmma_opt::WMMA_TF32_OPT_WARP_TILE)
                * (kernels_wmma_opt::WMMA_TF32_OPT_BLOCK_N
                    / kernels_wmma_opt::WMMA_TF32_OPT_WARP_TILE)
                * 32
                == kernels_wmma_opt::WMMA_TF32_OPT_THREADS
        );
        // warp タイル（32）は fragment 辺（16）のちょうど 2 倍でなければ
        // ならない（レジスタブロッキング 2×2 の前提。`WMMA_TF32_OPT_FRAG_ROWS`
        // ／`WMMA_TF32_OPT_FRAG_COLS`＝2 とカーネルソース側の固定値に対応）。
        const _: () = assert!(
            kernels_wmma_opt::WMMA_TF32_OPT_WARP_TILE == kernels_wmma_opt::WMMA_TF32_OPT_FRAG * 2
        );
        // 共有メモリ K タイル（16）は fragment K（8）のちょうど 2 倍でなければ
        // ならない（カーネルソース側の `WMMA_TF32_OPT_K_SUBSTEPS`＝2 固定値
        // に対応）。
        const _: () = assert!(
            kernels_wmma_opt::WMMA_TF32_OPT_K_TILE == kernels_wmma_opt::WMMA_TF32_OPT_FRAG_K * 2
        );
        // パディング後の行幅は f32 の `ldm` 制約（4 の倍数）を満たさなければ
        // ならない（`kernels_wmma_opt.rs` 冒頭ドキュメントコメント
        // 「アライメント」参照）。
        const _: () = assert!(kernels_wmma_opt::WMMA_TF32_OPT_A_PAD.is_multiple_of(4));
        const _: () = assert!(kernels_wmma_opt::WMMA_TF32_OPT_B_PAD.is_multiple_of(4));

        let (wmma_tf32_opt, wmma_tf32_opt_error) = match compile_wmma_tf32_opt(device) {
            Ok(func) => (Some(func), None),
            Err(e) => (None, Some(e.to_string())),
        };

        // イシュー #500: `kernels_wmma_opt::wmma_tf32_f32_staged_source()`
        // は既存 TF32 opt と同一のブロックタイル（64）・warp タイル（32）
        // 分割・レジスタブロッキング（2×2）前提を持つ。上記
        // `WMMA_TF32_OPT_BLOCK_M/N` 系 const アサーションと同じ理由
        // （レビュー指摘 #62 の踏襲）でコンパイル時に検査する。
        const _: () = assert!(
            kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_M
                .is_multiple_of(kernels_wmma_opt::WMMA_TF32_STAGED_WARP_TILE)
        );
        const _: () = assert!(
            kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_N
                .is_multiple_of(kernels_wmma_opt::WMMA_TF32_STAGED_WARP_TILE)
        );
        const _: () = assert!(
            (kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_M
                / kernels_wmma_opt::WMMA_TF32_STAGED_WARP_TILE)
                * (kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_N
                    / kernels_wmma_opt::WMMA_TF32_STAGED_WARP_TILE)
                * 32
                == kernels_wmma_opt::WMMA_TF32_STAGED_THREADS
        );
        const _: () = assert!(
            kernels_wmma_opt::WMMA_TF32_STAGED_WARP_TILE
                == kernels_wmma_opt::WMMA_TF32_STAGED_FRAG * 2
        );
        const _: () = assert!(
            kernels_wmma_opt::WMMA_TF32_STAGED_K_TILE
                == kernels_wmma_opt::WMMA_TF32_STAGED_FRAG_K * 2
        );
        const _: () = assert!(kernels_wmma_opt::WMMA_TF32_STAGED_A_PAD.is_multiple_of(4));
        const _: () = assert!(kernels_wmma_opt::WMMA_TF32_STAGED_B_PAD.is_multiple_of(4));
        const _: () = assert!(kernels_wmma_opt::WMMA_TF32_STAGED_STAGES >= 2);

        let (wmma_tf32_staged, wmma_tf32_staged_error) = match compile_wmma_tf32_staged(device) {
            Ok(func) => (Some(func), None),
            Err(e) => (None, Some(e.to_string())),
        };

        // イシュー #856: `wmma_tf32_staged`（base）のコンパイルに成功し、
        // かつ SM 数が実測できた場合のみ swizzle 変種を追加コンパイルする
        // （`gemm_mma.rs::CudaMmaGemm::new` の `mma_f16_swizzle` 分岐と同型の
        // fail-soft 判断。swizzle はあくまで L2 再利用の性能最適化であり
        // base の可用性とは独立であるべきため、ソース生成・NVRTC
        // コンパイルいずれの失敗も `new` 全体の `Err` へ波及させない）。
        let (
            wmma_tf32_staged_swizzle,
            wmma_tf32_staged_swizzle_group_width,
            wmma_tf32_staged_swizzle_error,
        ) = match (&wmma_tf32_staged, device.multiprocessor_count()) {
            (Some(_), Some(num_sms)) => {
                let group_width = crate::swizzle::select_swizzle_group_width(
                    num_sms,
                    kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_M,
                    kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_N,
                );
                match kernels_wmma_opt::wmma_tf32_f32_staged_source_with_swizzle(group_width)
                    .and_then(|src| {
                        let descriptor = wmma_tf32_staged_swizzle_descriptor()?;
                        load_function_cached(device, descriptor, &src, "gemm_wmma_tf32_staged")
                    }) {
                    Ok(func) => (Some(func), Some(group_width), None),
                    Err(e) => (None, None, Some(e.to_string())),
                }
            }
            _ => (None, None, None),
        };

        // イシュー #1033: `kernels_tiled_pipeline::tiled_pipeline_f32_source()`
        // の cp.async パイプライン契約（`TP_STAGES >= 2` 等）は同モジュール側の
        // コンパイル時 const assert が保証するため、ここでは追加の const
        // アサーションを重複させない（`kernels_tiled_pipeline.rs` 冒頭の
        // 契約検査群を単一の真実源とする）。
        //
        // イシュー #1344: 64×64 版は常にコンパイルする（第 2 スロット方式
        // への変更後は「置換」ではなく「追加」意味論のため、const の値に
        // 依らず本番既定経路の土台として不変）。
        let (tiled_pipeline, tiled_pipeline_error) = match compile_tiled_pipeline(device) {
            Ok(func) => (Some(func), None),
            Err(e) => (None, Some(e.to_string())),
        };

        // イシュー #1344: `TILED_PIPELINE_128X64_PRODUCTION_ENABLED`
        // （既定 `false`）が有効化された場合のみ、128×64 版を
        // `tiled_pipeline` とは独立の第 2 スロットへ追加でコンパイルする
        // （既定 `false` では一切コンパイルされない＝JIT コスト・
        // `select_tiled_f32_kernel` の分岐先とも完全不変。GB10 実機での
        // 純カーネル時間比較・形状条件付き結線の可否判断は
        // `docs/perf/cuda-gemm-tiled-pipeline.md`「#1344」節参照）。
        // イシュー #2299: `tiled_pipeline_128x64_error` フィールドは
        // `internal-diagnostics` feature 限定の診断経路のみが読むため、
        // feature 無効時は `let` の右辺・変数ごと feature で分ける
        // （`Result::ok()` で `Option<TiledPipelineFunction>` だけを
        // 残し、失敗理由の文字列化は行わない）。
        #[cfg(feature = "internal-diagnostics")]
        let (tiled_pipeline_128x64, tiled_pipeline_128x64_error) =
            if TILED_PIPELINE_128X64_PRODUCTION_ENABLED {
                match compile_tiled_pipeline_128x64(device) {
                    Ok(func) => (Some(func), None),
                    Err(e) => (None, Some(e.to_string())),
                }
            } else {
                (None, None)
            };
        #[cfg(not(feature = "internal-diagnostics"))]
        let tiled_pipeline_128x64 = if TILED_PIPELINE_128X64_PRODUCTION_ENABLED {
            compile_tiled_pipeline_128x64(device).ok()
        } else {
            None
        };

        // イシュー #1214: VJP 専用 NT/TN 転置入口の smem 転置カーネル。
        // 上記 `wmma_tf32`／`tiled_pipeline` 系と同じ fail-soft 方針
        // （`transpose_smem_f32_error` フィールドのドキュメンテーション
        // コメント参照）。
        let (transpose_smem_f32, transpose_smem_f32_error) =
            match compile_transpose_smem_f32(device) {
                Ok(func) => (Some(func), None),
                Err(e) => (None, Some(e.to_string())),
            };

        let allocator = context_cache::cached_allocator(device)?;

        Ok(Self {
            stream: device.stream().clone(),
            ordinal: device.ordinal(),
            allocator,
            h2d_staging: Arc::new(Mutex::new(H2dStagingCache::new())),
            device_workspace: Mutex::new(GemmDeviceWorkspace::default()),
            workspace_epoch: std::sync::atomic::AtomicU64::new(0),
            naive_f32,
            naive_f16,
            tiled_f32,
            tiled_f16,
            tiled_bias_act_f32,
            wmma_tf32,
            wmma_tf32_error,
            wmma_tf32_opt,
            wmma_tf32_opt_error,
            wmma_tf32_staged,
            wmma_tf32_staged_error,
            wmma_tf32_staged_swizzle,
            wmma_tf32_staged_swizzle_group_width,
            wmma_tf32_staged_swizzle_error,
            tiled_pipeline,
            tiled_pipeline_error,
            tiled_pipeline_128x64,
            #[cfg(feature = "internal-diagnostics")]
            tiled_pipeline_128x64_error,
            transpose_smem_f32,
            transpose_smem_f32_error,
        })
    }

    /// `device` 上で、L2 再利用のためのタイル→SM 割り当てスウィズル
    /// （イシュー #741。f16 経路の #499・`gemm_mma.rs::
    /// CudaMmaGemm::new_with_swizzle` と同一設計）を明示指定の
    /// `group_width` で TF32 opt-staged カーネルへ**強制適用**した変種を
    /// NVRTC コンパイルし保持するハンドルを構築する（**診断用・明示幅
    /// 指定の入口**。[`new`](Self::new)（本番既定コンストラクタ。イシュー
    /// #856 で GB10 実機 A/B（§7.4.1 サイズ条件付き新基準で採用）を根拠に
    /// サイズ条件付き適用を結線済み）とは異なり、本コンストラクタは
    /// 形状・SM 数の判定を経ずに指定幅を全サイズへ強制適用するため、A/B
    /// 計測・bit 一致検証で候補幅 `{8, 16}` を個別に指定・強制適用したい
    /// 場合の用途に限定される。`gemm_mma.rs::CudaMmaGemm::new_with_swizzle`
    /// と同型の位置づけ）。
    ///
    /// 手順: [`new`](Self::new) で通常構築した後、`wmma_tf32_staged`
    /// スロットのみを `kernels_wmma_opt::
    /// wmma_tf32_f32_staged_source_with_swizzle(group_width)` のコンパイル
    /// 結果へ差し替える。naive/tiled・WMMA 基本版・opt 版の各スロットは
    /// [`new`](Self::new) の構築結果をそのまま保持し、swizzle 変種の
    /// コンパイル失敗の影響を受けない。**`new` が独立に構築したサイズ
    /// 条件付き動的変種（`wmma_tf32_staged_swizzle`）は破棄し
    /// `wmma_tf32_staged_swizzle_group_width` のみへ明示指定の
    /// `group_width` を保持する**（`should_launch_wmma_tf32_staged_swizzle`
    /// の `None` 分岐が形状に関わらず常に `true` を返すようにするため。
    /// 破棄しないと、サイズ条件付き適用条件を満たす形状で `new` 由来の
    /// 動的幅（本関数の明示指定と異なりうる）へ黙ってすり替わり、A/B
    /// 計測が意図した固定幅を計測できなくなる）。
    ///
    /// **変種のコンパイル失敗は base へ黙ってフォールバックせず `Err` を
    /// 返す**（`run_wmma_tf32` の 3 段選択のように `None` へ退避すると、
    /// 実験経路のつもりで呼んだ A/B ベンチが気づかず base（無 swizzle）を
    /// 計測してしまう A/A 誤認を招くため。fail-closed な安全側判断）。
    ///
    /// 返す [`CudaGemm`] は [`new`](Self::new) が返すものと同一の型・API
    /// （`run_wmma_tf32` 含む）を持ち、grid/block 構成・形状検証・整列
    /// 判定（`wmma_tf32_staged_alignment_ok`）・K 上限検証
    /// （`validate_wmma_tf32_staged_k_bound`）はブロックタイル定数
    /// （`WMMA_TF32_STAGED_BLOCK_M`/`_N`）を変更しないため共有できる
    /// （swizzle はブロックがどの `(m_block, n_block)` を担当するかの
    /// 割り当てのみを変え、各出力要素のアキュムレート順序・ブロックあたり
    /// の計算内容は変えない）。
    ///
    /// 任意ソースを受ける公開 API（`new_with_source` 型）は意図的に作らず、
    /// `group_width: u32` のみを受けてカプセル化する
    /// （`kernels_wmma_opt.rs` 側で固定文字列アンカーの `replacen` と数値
    /// `format!` 埋め込みのみを行う契約を維持し、外部入力を直接カーネル
    /// ソースへ流し込む経路を作らない。`.claude/rules/security.md` A03
    /// インジェクション対策）。`group_width < 2` は
    /// `kernels_wmma_opt::wmma_tf32_f32_staged_source_with_swizzle` が
    /// `CudaError::InvalidShape` で拒否する。
    ///
    /// **`internal-diagnostics` feature（既定 off）でのみコンパイルされる**
    /// （`gemm_mma.rs::CudaMmaGemm::new_with_swizzle` と同じ feature ゲート
    /// 方針。`Cargo.toml` の `[features]` 参照）。
    /// `examples/gemm_wmma_tf32_swizzle_bench.rs`（`Cargo.toml` の
    /// `required-features` で同 feature を要求）・bit 一致テスト
    /// （本ファイル下部 `wmma_tf32_staged_swizzle_variant_matches_base_
    /// bit_exact_output`）専用の入口（`docs/perf/cuda-gemm-swizzle-ab.md`
    /// §7 参照）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn new_with_tf32_staged_swizzle(
        device: &CudaDevice,
        group_width: u32,
    ) -> Result<Self, CudaError> {
        let mut gemm = Self::new(device)?;

        let arch = device.arch();
        let src = kernels_wmma_opt::wmma_tf32_f32_staged_source_with_swizzle(group_width)?;
        let ptx = compile_ptx(&src, arch)?;
        let wmma_tf32_staged = device
            .context()
            .load_module(ptx)?
            .load_function("gemm_wmma_tf32_staged")?;

        gemm.wmma_tf32_staged = Some(wmma_tf32_staged);
        gemm.wmma_tf32_staged_error = None;
        // イシュー #856: `wmma_tf32_staged` 自体を明示指定の group_width で
        // 強制変種へ差し替えたため、`new`（本番既定コンストラクタ）由来の
        // サイズ条件付き動的変種（`wmma_tf32_staged_swizzle`）は破棄し
        // `wmma_tf32_staged_swizzle_group_width` のみへ group_width を保持
        // する（`should_launch_wmma_tf32_staged_swizzle` の `None` 分岐が
        // これを見て形状に関わらず常に `true` を返し、`func`〈= 上記で
        // 差し替えた強制変種〉が選ばれる。`gemm_mma.rs::CudaMmaGemm::
        // new_with_swizzle` の `mma_f16_swizzle: None`／
        // `swizzle_group_width: Some(_)` と同型の設計）。これを怠ると
        // `new` が偶然この device で選んだ動的幅（例: 8）が、本関数が
        // 明示指定した幅（例: 16）を形状によっては黙って上書きしてしまい、
        // A/B 計測が意図した固定幅を計測できなくなる（本関数ドキュメント
        // コメント「A/A 誤認」節と同じ懸念の裏返し）。
        gemm.wmma_tf32_staged_swizzle = None;
        gemm.wmma_tf32_staged_swizzle_group_width = Some(group_width);
        gemm.wmma_tf32_staged_swizzle_error = None;
        Ok(gemm)
    }

    /// `device` 上で、L2 再利用のためのタイル→SM 割り当てスウィズル
    /// （イシュー #1034。TF32 opt-staged 経路の #741・f16 mma.sync 経路の
    /// #499 と同一設計）を明示指定の `group_width` で **本番既定 f32 経路
    /// （`TILED_F32`）** へ**強制適用**した変種を NVRTC コンパイルし保持
    /// するハンドルを構築する（**診断用・明示幅指定の入口**。
    /// [`new_with_tf32_staged_swizzle`](Self::new_with_tf32_staged_swizzle)
    /// と同型の位置づけ）。
    ///
    /// **本番既定コンストラクタ（[`new`](Self::new)）への結線は本イシュー
    /// のスコープ外**（実装計画 §2「本番結線を本ランで行わない判断」・
    /// §7「スコープ外」(a)）。`new`・`run_tiled_f32`／`launch_tiled_f32`
    /// は本コンストラクタが返す変種を経由しない限り一切影響を受けない。
    /// ncu による L2 ヒット率実測・N=4096 改善値・サイズ条件付き適用への
    /// ユーザー承認を DGX Spark 実機セッションで得てから、`swizzle.rs::
    /// should_apply_swizzle` 相当のサイズ条件付き適用を `new` へ結線する
    /// 判断へ進める（f16 経路の先例〈#740 差し戻し→#775/#782 実機ゲート
    /// 後に `new` へ昇格〉と同じ安全側の順序）。
    ///
    /// 手順: [`new`](Self::new) で通常構築した後、`tiled_f32` スロット
    /// のみを `kernels::tiled_f32_source_with_swizzle(group_width)` の
    /// コンパイル結果へ差し替える。naive・tiled_f16・tiled_bias_act_f32・
    /// WMMA 系の各スロットは [`new`](Self::new) の構築結果をそのまま
    /// 保持し、swizzle 変種のコンパイル失敗の影響を受けない。
    ///
    /// `tiled_f32` は（`wmma_tf32_staged` と異なり）`Option` ではなく
    /// 必須 `CudaFunction` フィールドのため、`wmma_tf32_staged_swizzle`
    /// のような「動的変種を破棄する」後始末は不要（`new` はそもそも
    /// `tiled_f32` へのサイズ条件付き動的変種を構築しない。上記「スコープ
    /// 外」節参照）。
    ///
    /// **変種のコンパイル失敗は base へ黙ってフォールバックせず `Err` を
    /// 返す**（`new_with_tf32_staged_swizzle` と同じ理由。A/B ベンチが
    /// 気づかず base〈無 swizzle〉を計測してしまう A/A 誤認を防ぐ
    /// fail-closed な安全側判断）。
    ///
    /// 返す [`CudaGemm`] は [`new`](Self::new) が返すものと同一の型・API
    /// （`run_tiled_f32`／`launch_tiled_f32` 含む）を持つ。grid/block
    /// 構成（`TILED_BLOCK_DIM`）・形状検証（`validate_gemm_dims`／
    /// `validate_tiled_k_bound`）はブロックタイル定数（`kernels::TILE`）を
    /// 変更しないため共有できる（swizzle はブロックがどの `(m_block,
    /// n_block)` を担当するかの割り当てのみを変え、各出力要素の積和順序・
    /// 手動境界チェックの要否は変えない。`kernels::
    /// tiled_f32_source_with_swizzle` ドキュメンテーションコメント参照）。
    ///
    /// 任意ソースを受ける公開 API（`new_with_source` 型）は意図的に作らず
    /// `group_width: u32` のみを受ける（`new_with_tf32_staged_swizzle` と
    /// 同じ理由。`.claude/rules/security.md` A03 インジェクション対策）。
    /// `group_width < 2` は `kernels::tiled_f32_source_with_swizzle` が
    /// `CudaError::InvalidShape` で拒否する。
    ///
    /// **`internal-diagnostics` feature（既定 off）でのみコンパイルされる**
    /// （`new_with_tf32_staged_swizzle` と同じ feature ゲート方針）。
    /// `examples/gemm_tiled_f32_swizzle_bench.rs`（`Cargo.toml` の
    /// `required-features` で同 feature を要求）・bit 一致テスト（本ファイル
    /// 下部 `tiled_f32_swizzle_variant_matches_base_bit_exact_output`）専用の
    /// 入口。
    #[cfg(feature = "internal-diagnostics")]
    pub fn new_with_tiled_f32_swizzle(
        device: &CudaDevice,
        group_width: u32,
    ) -> Result<Self, CudaError> {
        let mut gemm = Self::new(device)?;

        let arch = device.arch();
        let src = kernels::tiled_f32_source_with_swizzle(group_width)?;
        let ptx = compile_ptx(&src, arch)?;
        let tiled_f32 = device
            .context()
            .load_module(ptx)?
            .load_function("gemm_tiled_f32")?;

        gemm.tiled_f32 = tiled_f32;
        // イシュー #1137: `run_tiled_f32` 系 3 入口は #1137 以降 cp.async
        // パイプライン版へ形状条件付きで分岐しうるため（`select_tiled_f32_kernel`）、
        // swizzle 変種を差し替えたままだと、整列形状の呼び出しが swizzle
        // 適用前の classic パイプライン相当のパイプラインカーネルへ流れて
        // しまい、A/B ベンチ・bit 一致テストが「swizzle が効いていない」
        // ことに気づかず base 扱いしてしまう A/A 誤認が起きる
        // （`new_with_tf32_staged_pads` と同じ fail-closed 判断）。
        // パイプラインスロットを強制的に無効化し、swizzle 変種は必ず
        // classic 側（差し替え済み `tiled_f32`）で起動されるようにする。
        gemm.tiled_pipeline = None;
        gemm.tiled_pipeline_error = Some(
            "disabled by tiled_f32 swizzle variant (issue #1137 A/A confound guard)".to_string(),
        );
        // イシュー #1344: 第 2 スロット（128×64）も同じ A/A 混同ガードで
        // 無効化する（`TILED_PIPELINE_128X64_PRODUCTION_ENABLED` が
        // 有効化された将来の状態でも、本診断コンストラクタは classic 側
        // 固定を保証する契約を保つ）。
        gemm.tiled_pipeline_128x64 = None;
        gemm.tiled_pipeline_128x64_error = Some(
            "disabled by tiled_f32 swizzle variant (issue #1137 A/A confound guard)".to_string(),
        );
        Ok(gemm)
    }

    /// `device` 上で、`wmma_tf32_staged` の SMEM パディング幅（`a_pad`/
    /// `b_pad`）のみを差し替えた変種を NVRTC コンパイルし保持するハンドルを
    /// 構築する（イシュー #743・`kernels_wmma_opt::
    /// wmma_tf32_f32_staged_source_with_pads` 参照。**opt-in・未計測の
    /// 実験実装**）。[`new_with_tf32_staged_swizzle`](Self::new_with_tf32_staged_swizzle)
    /// と同じ設計（`new` で通常構築した後 `wmma_tf32_staged` スロットのみ
    /// 差し替え、変種のコンパイル失敗は base へフォールバックせず `Err` を
    /// 返す。理由も同じ: A/B ベンチが気づかず base を計測してしまう
    /// A/A 誤認を防ぐ fail-closed 判断）。
    ///
    /// `a_pad`/`b_pad` の妥当性検査（4 要素倍数・下限・SMEM 予算内）は
    /// `kernels_wmma_opt::wmma_tf32_f32_staged_source_with_pads` が
    /// 経由する `validate_wmma_tf32_staged_config` に委譲する。
    ///
    /// **`internal-diagnostics` feature（既定 off）でのみコンパイルされる**
    /// （swizzle 版と同じ feature ゲート方針）。唯一の呼び出し元は
    /// `gemm.rs` 内の `#[ignore]` 付き bit 一致テスト（本ファイル下部
    /// 参照）であり、ncu 計測経路は `gemm_profile_target --b-pad`
    /// （`diagnostics::render_wmma_tf32_staged` 経由。本関数は不使用）。
    /// 実機 A/B 計測後に採用確定した段階で `WMMA_TF32_STAGED_B_PAD`
    /// （本番既定値）を書き換える判断へつなげる（`docs/perf/
    /// cuda-gemm-wmma-tf32-staged-bank-conflict.md` 参照）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn new_with_tf32_staged_pads(
        device: &CudaDevice,
        a_pad: u32,
        b_pad: u32,
    ) -> Result<Self, CudaError> {
        let mut gemm = Self::new(device)?;

        let arch = device.arch();
        let src = kernels_wmma_opt::wmma_tf32_f32_staged_source_with_pads(a_pad, b_pad)?;
        let ptx = compile_ptx(&src, arch)?;
        let wmma_tf32_staged = device
            .context()
            .load_module(ptx)?
            .load_function("gemm_wmma_tf32_staged")?;

        gemm.wmma_tf32_staged = Some(wmma_tf32_staged);
        gemm.wmma_tf32_staged_error = None;
        // イシュー #856: `Self::new(device)?` が独立に構築した swizzle 変種
        // （パディング無変更のソースから導出。本関数が差し替えた pad 変種
        // とは異なるカーネル）を破棄する。破棄しない場合、サイズ条件付き
        // 適用条件を満たす形状（M=N=K>=4096 の正方形）では
        // `should_launch_wmma_tf32_staged_swizzle` が `wmma_tf32_staged_
        // swizzle`（pad 無変更の swizzle 変種）を選んでしまい、この関数が
        // 意図する「指定した a_pad/b_pad の効果を計測する」契約を裏切る
        // （`new_with_tf32_staged_swizzle` の同型是正コメント参照）。
        gemm.wmma_tf32_staged_swizzle = None;
        gemm.wmma_tf32_staged_swizzle_group_width = None;
        gemm.wmma_tf32_staged_swizzle_error = None;
        Ok(gemm)
    }

    /// `device` 上で、`wmma_tf32_staged` の swizzle 変種を**常に**保持しない
    /// ハンドルを構築する（`gemm_mma.rs::CudaMmaGemm::new_without_swizzle`
    /// の TF32 staged 版。イシュー #856）。
    ///
    /// [`new`](Self::new)（本番既定コンストラクタ。SM 数実測に成功した
    /// device では `wmma_tf32_staged_swizzle` を `Some` に持ちうる）とは
    /// 独立に、**常に**swizzle 無適用の base（`wmma_tf32_staged`）へアクセス
    /// するための明示的な入口。手順: [`new`](Self::new) で通常構築した後、
    /// `wmma_tf32_staged_swizzle`/`wmma_tf32_staged_swizzle_group_width`/
    /// `wmma_tf32_staged_swizzle_error` を明示的に `None` へ破棄する
    /// （`should_launch_wmma_tf32_staged_swizzle` の `None` 分岐は
    /// `wmma_tf32_staged_swizzle_group_width.is_some()` を見るため、これで
    /// 形状に関わらず常に base が選ばれる）。
    ///
    /// **導入理由（A/A 誤認の回避）**: `examples/gemm_wmma_tf32_swizzle_bench.rs`
    /// の base 計測腕は元々 `CudaGemm::new`（本番既定コンストラクタ）を
    /// 使っていたが、イシュー #856 の本番結線後は `new` 自体が SM 数実測
    /// 成功時に swizzle 変種を追加コンパイルし、`launch_wmma_tf32` が
    /// M=N=K=4096 級正方形では自動的にその変種を選ぶようになった。base 腕を
    /// `new` のままにすると、4096（採否判定の根拠となった唯一のサイズ）で
    /// base 腕自身が swizzle 変種を計測してしまい、`swizzle_g8_over_base`
    /// が ~1.0 に潰れる A/A 誤認が生じる（`new_with_tf32_staged_swizzle`
    /// ドキュメンテーションコメント「A/A 誤認」節と同型の懸念が、結線後は
    /// base 腕側にも生じるようになったための追加対応）。本コンストラクタを
    /// base 腕に使うことで、`new` の内部状態（SM 数実測の成否）に関わらず
    /// 常に swizzle 無適用の base を計測できるようにする。
    ///
    /// **`internal-diagnostics` feature（既定 off）でのみコンパイルされる**
    /// （`gemm_mma.rs::CudaMmaGemm::new_without_swizzle` と同じ feature
    /// ゲート方針）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn new_without_tf32_staged_swizzle(device: &CudaDevice) -> Result<Self, CudaError> {
        let mut gemm = Self::new(device)?;
        gemm.wmma_tf32_staged_swizzle = None;
        gemm.wmma_tf32_staged_swizzle_group_width = None;
        gemm.wmma_tf32_staged_swizzle_error = None;
        Ok(gemm)
    }

    /// `device` 上で、`run_wmma_tf32` の 3 段選択（staged→opt→basic）を
    /// **opt 版に強制**したハンドルを構築する（イシュー #994）。
    ///
    /// 呼び出し元は `examples/wmma_tolerance_probe.rs` の
    /// `--tf32-kernel opt`（`internal-diagnostics` feature 限定）のみ。
    /// `docs/perf/cuda-tensor-core-tolerance-evaluation.md` §2.1 の TF32
    /// 実測は TASK-11.1c 時点の基本版カーネルを対象としており、
    /// TASK-11.1d（#63）で追加された opt 版（`Self::wmma_tf32_opt`）は
    /// 未計測だった。本コンストラクタは `run_wmma_tf32` の 3 段選択から
    /// staged 経路を除外することで、公開 API を経由しつつ常に opt 版が
    /// 選ばれる状態を作る（`new_without_tf32_staged_swizzle`・
    /// `new_with_tf32_staged_swizzle` と同じ「`new` で通常構築した後に
    /// スロットを差し替える」設計）。
    ///
    /// 手順: [`new`](Self::new) で通常構築した後、`wmma_tf32_staged`／
    /// `wmma_tf32_staged_swizzle`／`wmma_tf32_staged_swizzle_group_width`
    /// を `None` に、`wmma_tf32_staged_error`／
    /// `wmma_tf32_staged_swizzle_error` を診断専用の理由文字列に差し替える
    /// （`tf32_kernel_availability_header` が理由付きで `staged=no (…)` を
    /// 表示できるようにする）。`run_wmma_tf32` は staged が `None` のため
    /// 常に opt 分岐（`self.wmma_tf32_opt.as_ref()`）へ進む。
    ///
    /// **fail-closed（A/A 誤認防止）**: `wmma_tf32_opt.is_none()`
    /// （opt 版がこの device でコンパイル・ロードに失敗している）場合は
    /// `basic` へ黙ってフォールバックせず `CudaError::WmmaUnavailable` を
    /// 返す。黙って `Ok` を返すと「opt 版を計測したつもりが実際は basic を
    /// 計測していた」誤認を招く（`new_with_tf32_staged_swizzle`
    /// ドキュメンテーションコメント「A/A 誤認」節と同じ判断）。
    ///
    /// **`internal-diagnostics` feature（既定 off）でのみコンパイルされる**
    /// （REQ-11「明示切替 API を公開面に置かない」を維持するため。既定
    /// ビルドの公開 API 面は変更しない）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn new_tf32_opt_only(device: &CudaDevice) -> Result<Self, CudaError> {
        let mut gemm = Self::new(device)?;

        if gemm.wmma_tf32_opt.is_none() {
            return Err(CudaError::WmmaUnavailable {
                detail: format!(
                    "new_tf32_opt_only: opt kernel unavailable, cannot force opt path \
                     (reason: {})",
                    gemm.wmma_tf32_opt_error
                        .as_deref()
                        .unwrap_or("unknown reason")
                ),
            });
        }

        gemm.wmma_tf32_staged = None;
        gemm.wmma_tf32_staged_error =
            Some("disabled by CudaGemm::new_tf32_opt_only (diagnostic)".to_string());
        gemm.wmma_tf32_staged_swizzle = None;
        gemm.wmma_tf32_staged_swizzle_group_width = None;
        gemm.wmma_tf32_staged_swizzle_error =
            Some("disabled by CudaGemm::new_tf32_opt_only (diagnostic)".to_string());
        Ok(gemm)
    }

    /// `device` 上で、`run_wmma_tf32` の 3 段選択を**基本版（`wmma_tf32`）に
    /// 強制**したハンドルを構築する（イシュー #994。
    /// [`new_tf32_opt_only`](Self::new_tf32_opt_only) の basic 版）。
    ///
    /// 呼び出し元は `examples/wmma_tolerance_probe.rs` の
    /// `--tf32-kernel basic`（`internal-diagnostics` feature 限定）のみ。
    ///
    /// 手順: staged 系スロット（`wmma_tf32_staged`／
    /// `wmma_tf32_staged_swizzle`／`wmma_tf32_staged_swizzle_group_width`）
    /// を無効化したうえで、さらに `wmma_tf32_opt` を `None`・
    /// `wmma_tf32_opt_error` を診断専用の理由文字列に差し替える。
    /// `run_wmma_tf32` は staged・opt がいずれも `None` のため常に basic
    /// 分岐（`self.wmma_tf32.as_ref()`）へ進む。
    ///
    /// **fail-closed（A/A 誤認防止）**: `wmma_tf32.is_none()`（基本版
    /// カーネル自体がこの device で使用不能）の場合は `CudaError::
    /// WmmaUnavailable` を返す（[`new_tf32_opt_only`](Self::new_tf32_opt_only)
    /// と同じ判断。basic を計測するつもりで実は何も実行できない状態を
    /// 静かに通さない）。
    ///
    /// **`internal-diagnostics` feature（既定 off）でのみコンパイルされる**
    /// （[`new_tf32_opt_only`](Self::new_tf32_opt_only) と同じ理由）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn new_tf32_basic_only(device: &CudaDevice) -> Result<Self, CudaError> {
        let mut gemm = Self::new(device)?;

        gemm.wmma_tf32_staged = None;
        gemm.wmma_tf32_staged_error =
            Some("disabled by CudaGemm::new_tf32_basic_only (diagnostic)".to_string());
        gemm.wmma_tf32_staged_swizzle = None;
        gemm.wmma_tf32_staged_swizzle_group_width = None;
        gemm.wmma_tf32_staged_swizzle_error =
            Some("disabled by CudaGemm::new_tf32_basic_only (diagnostic)".to_string());

        if gemm.wmma_tf32.is_none() {
            return Err(CudaError::WmmaUnavailable {
                detail: format!(
                    "new_tf32_basic_only: basic kernel unavailable, cannot force basic path \
                     (reason: {})",
                    gemm.wmma_tf32_error.as_deref().unwrap_or("unknown reason")
                ),
            });
        }

        gemm.wmma_tf32_opt = None;
        gemm.wmma_tf32_opt_error =
            Some("disabled by CudaGemm::new_tf32_basic_only (diagnostic)".to_string());
        Ok(gemm)
    }

    /// naive f32 GEMM を実行する。C = A @ B（`m x k` @ `k x n`）。
    ///
    /// ホスト側形状検証（`validate_gemm_dims`）を先行させた後、
    /// 16x16 ブロック・`div_ceil` グリッドで `Self::run_f32_kernel` を呼ぶ
    /// （PoC-v2-3 `run_f32` を踏襲。計測用 `Duration` は返さない。
    /// モジュールコメント「PoC からの変更点」参照）。
    pub fn run_naive_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<Vec<f32>, CudaError> {
        validate_gemm_dims(a.len(), b.len(), m, n, k)?;
        self.run_f32_kernel(
            &self.naive_f32,
            a,
            b,
            m,
            n,
            k,
            launch_config(m, n, NAIVE_BLOCK_DIM),
        )
    }

    /// naive f16 GEMM を実行する。入出力は `half::f16`、GPU 内部アキュムレート
    /// は f32（`kernels::NAIVE_F16` 参照）。手順は [`Self::run_naive_f32`] と同一。
    pub fn run_naive_f16(
        &self,
        a: &[f16],
        b: &[f16],
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<Vec<f16>, CudaError> {
        validate_gemm_dims(a.len(), b.len(), m, n, k)?;
        self.run_f16_kernel(&self.naive_f16, a, b, m, n, k, NAIVE_BLOCK_DIM)
    }

    /// tiled f32 経路 3 入口（[`Self::run_tiled_f32`]／[`Self::launch_tiled_f32`]／
    /// [`Self::launch_tiled_f32_resident`]）が共通で使うカーネル選択
    /// （イシュー #1137）。[`tiled_f32_kernel_kind`]（純粋関数）の判定を
    /// `self.tiled_pipeline` の実体（`Option<TiledPipelineFunction>`）と
    /// 突き合わせ、`&CudaFunction` と対応する `LaunchConfig` の組を返す。
    ///
    /// `self.tiled_pipeline` は `Self::new` で `self.stream` と同じ
    /// `CudaDevice` に対してコンパイルされる（[`compile_tiled_pipeline`]
    /// 参照）ため、[`Self::launch_tiled_pipeline_f32`]（外部から任意の
    /// `TiledPipelineFunction` を受け取る公開 API）と異なり、本メソッドは
    /// context 一致検証を行わない（常に self 由来で自己無矛盾）。
    ///
    /// `tiled_f32_kernel_kind` が `Pipeline` を返す場合は
    /// `pipeline_available` 引数（`self.tiled_pipeline.is_some()`）が
    /// 真であることが判定条件に含まれるため、通常経路では
    /// `self.tiled_pipeline` は必ず `Some` になる。ただし本番経路で
    /// `unwrap`/`expect` によるパニックを避ける規約
    /// （`.claude/rules/coding-rust.md`「エラーは型付きエラーとし、
    /// 本番経路で `unwrap()` / `expect()` を使わない」）に従い、
    /// `None` の場合も `if let` で fail-closed に classic 版へ
    /// フォールバックする（codex-review P1 指摘・PR #1164。理論上
    /// 到達しない防御的分岐であり、`tiled_f32_kernel_kind` 自体の契約は
    /// 変えない）。
    ///
    /// `a_offset`（要素単位。[`tiled_f32_kernel_kind`] 参照）は
    /// [`Self::launch_tiled_f32_resident`] のみ非 0 を渡しうる。
    fn select_tiled_f32_kernel(
        &self,
        a_offset: usize,
        m: u32,
        n: u32,
        k: u32,
    ) -> (&CudaFunction, LaunchConfig) {
        let kind = tiled_f32_kernel_kind(self.tiled_pipeline.is_some(), a_offset, n, k);
        if let (TiledF32Kernel::Pipeline, Some(func64)) = (kind, self.tiled_pipeline.as_ref()) {
            let func = self.select_tiled_pipeline_handle(func64, n, k);
            TILED_PIPELINE_LAUNCH_COUNT.with(|c| c.set(c.get() + 1));
            if func.tile() == TiledPipelineTile::Bm128Bn64 {
                TILED_PIPELINE_128X64_LAUNCH_COUNT.with(|c| c.set(c.get() + 1));
            }
            (func.as_cuda_function(), func.launch_config(m, n))
        } else {
            (&self.tiled_f32, tiled_f32_launch_config(m, n))
        }
    }

    /// [`Self::select_tiled_f32_kernel`] が `Pipeline` と判定した形状
    /// （＝`self.tiled_pipeline` が `Some`）に対して、第 1 スロット
    /// （既定では常に 64×64。`new_with_tiled_pipeline_128x64` 診断経由
    /// では 128×64 に差し替わっている——`tiled_pipeline_128x64` フィールド
    /// のドキュメンテーションコメント「診断専用の
    /// `new_with_tiled_pipeline_128x64`」参照）と第 2 スロット（128×64。
    /// [`TILED_PIPELINE_128X64_PRODUCTION_ENABLED`] が `true` の場合のみ
    /// 追加コンパイル）のどちらを実際に起動するかを 1 箇所で決める
    /// （イシュー #1344・codex-review P2 指摘・PR #1385）。
    ///
    /// **`tiled_pipeline_tile_for`（照会 API）との整合**: 従来
    /// `select_tiled_f32_kernel` と `tiled_pipeline_tile_for` はそれぞれ
    /// 独立に `tiled_pipeline_tile_kind(self.tiled_pipeline_128x64.is_some(),
    /// n, k)` を呼んでいたため、`new_with_tiled_pipeline_128x64` 経由
    /// （第 1 スロット自体が 128×64 へ差し替わっている）で N/K が
    /// `TILED_PIPELINE_128X64_MIN_N`/`_MIN_K` 未満の形状（例:
    /// N=K=512）を照会すると、`tiled_pipeline_tile_kind` は閾値未達
    /// として `Bm64Bn64` を返す一方、`select_tiled_f32_kernel` は
    /// `func64`（＝差し替え後の実体は 128×64 ハンドル）をそのまま使う
    /// ため実際には 128×64 が起動される、という不一致があった。本
    /// メソッドへ選択ロジックを一本化し、`tiled_pipeline_tile_for` は
    /// 本メソッドが返したハンドル自身の `tile()` タグ（＝実際に起動
    /// されるハンドルの真の構成）を返すことで、照会結果と実起動が
    /// 常に一致することを保証する。
    fn select_tiled_pipeline_handle<'a>(
        &'a self,
        func64: &'a TiledPipelineFunction,
        n: u32,
        k: u32,
    ) -> &'a TiledPipelineFunction {
        // イシュー #1344: `tiled_pipeline` が既に Pipeline 側と判定
        // された形状に対して、第 2 スロット（128×64）が利用可能かつ
        // 閾値条件を満たす場合のみそちらへ分岐する。第 2 スロットが
        // `None` になるのは `TILED_PIPELINE_128X64_PRODUCTION_ENABLED`
        // が `false`（既定でない特殊ビルド）の場合、または
        // `compile_tiled_pipeline_128x64` が実行時に失敗した場合のみ
        // （`TILED_PIPELINE_128X64_PRODUCTION_ENABLED = true` の現行
        // 既定では `Self::new` が `tiled_pipeline_128x64` を
        // `tiled_pipeline` とは独立にコンパイルするため、
        // `new_with_tiled_pipeline_128x64` 診断経由〈内部で
        // `Self::new` を呼んだうえで `tiled_pipeline` フィールドのみ
        // 128×64 へ差し替える〉でも `tiled_pipeline_128x64` は
        // 通常どおり `Some`（＝第 1 スロットと同じ 128×64 ハンドル）
        // になりうる）。`None` の場合は常に `func64`（＝実際に
        // `self.tiled_pipeline` に入っているハンドル。既定は 64×64、
        // 診断経由では 128×64）をそのまま使う fail-closed
        // フォールバックで、`func.tile()` は選択されたハンドル自身の
        // タグを見るため launch config は常に整合し、既存の T7〜T11
        // （`new_with_tiled_pipeline_128x64` 経由）の契約も変えない。
        let tile_kind = tiled_pipeline_tile_kind(self.tiled_pipeline_128x64.is_some(), n, k);
        if tile_kind == TiledPipelineTile::Bm128Bn64 {
            self.tiled_pipeline_128x64.as_ref().unwrap_or(func64)
        } else {
            func64
        }
    }

    /// `select_tiled_f32_kernel` の判定結果のみを、実際の起動を
    /// 伴わずに照会する（テスト・ベンチ・診断が事前に分岐先を確認できる
    /// ようにするための公開 API。`wmma_tf32_opt_available` と同じ理由）。
    /// `run_tiled_f32`／`launch_tiled_f32`（常にオフセット 0 の全体
    /// バッファ）の分岐先照会用のため `a_offset` 引数は取らない
    /// （`internal-diagnostics` feature 限定。`TiledF32Kernel` 冒頭
    /// ドキュメンテーションコメント「公開範囲」参照。codex-review P1
    /// 指摘・PR #1164）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn tiled_f32_kernel_for(&self, n: u32, k: u32) -> TiledF32Kernel {
        tiled_f32_kernel_kind(self.tiled_pipeline.is_some(), 0, n, k)
    }

    /// `Self::select_tiled_f32_kernel` が実際に選ぶタイル構成
    /// （[`TiledPipelineTile`]）を、起動を伴わずに照会する（イシュー
    /// #1344。`tiled_f32_kernel_for` の一段詳細版——`Pipeline` と判定
    /// された場合に 64×64／128×64 のどちらへ分岐するかまで返す）。
    /// `TiledF32Kernel::Classic` と判定される形状では `None` を返す
    /// （`a_offset` は常に 0 の入口〈`run_tiled_f32`／`launch_tiled_f32`〉
    /// 向けの照会のため引数に取らない。`tiled_f32_kernel_for` と同じ
    /// 理由。`tiled_pipeline_tile_kind` が M 軸の閾値を持たないため本
    /// メソッドも `m` を取らない）。
    ///
    /// **実起動との整合（codex-review P2 指摘・PR #1385）**: `Pipeline`
    /// と判定された場合の分岐先は、`select_tiled_f32_kernel` と同じ
    /// `Self::select_tiled_pipeline_handle` を呼んで得たハンドル自身の
    /// `tile()` タグを返す（閾値を独立に再計算しない）。これにより、
    /// `new_with_tiled_pipeline_128x64`（第 1 スロット自体が 128×64 へ
    /// 差し替わっている診断インスタンス）に対して閾値未満の形状
    /// （例: N=K=512）を照会しても、実際に起動されるハンドル（この
    /// 場合は差し替え後の 128×64）と一致した結果を返す
    /// （`select_tiled_pipeline_handle` のドキュメンテーションコメント
    /// 「`tiled_pipeline_tile_for`（照会 API）との整合」参照）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn tiled_pipeline_tile_for(&self, n: u32, k: u32) -> Option<TiledPipelineTile> {
        match self.tiled_f32_kernel_for(n, k) {
            TiledF32Kernel::Classic => None,
            TiledF32Kernel::Pipeline => {
                // `tiled_f32_kernel_for` が `Pipeline` を返した以上
                // `self.tiled_pipeline` は必ず `Some`（`tiled_f32_kernel_kind`
                // の契約。`select_tiled_f32_kernel` の `if let` パターンと
                // 同じ前提）。ここでも本番経路と同じく `unwrap`/`expect`
                // でパニックさせず、理論上到達しない `None` は
                // fail-closed に `None`（Classic 相当の照会結果）へ
                // 落とす（`.claude/rules/coding-rust.md`）。
                self.tiled_pipeline
                    .as_ref()
                    .map(|func64| self.select_tiled_pipeline_handle(func64, n, k).tile())
            }
        }
    }

    /// `Self::tiled_pipeline_128x64` スロット（第 2 スロット。
    /// `TILED_PIPELINE_128X64_PRODUCTION_ENABLED` が `true` の場合の
    /// み `Self::new` が追加コンパイルする）が実際にコンパイル済みかを
    /// 返す（`tiled_pipeline_available` の 128×64 版。イシュー #1344・
    /// codex-review P2 指摘・PR #1385。テストが「本番結線が有効か」
    /// （＝閾値以上の形状で 128×64 を選びうる環境か）と「選択ロジック
    /// 自体が壊れているか」を区別できるようにするための可観測点。
    /// `internal-diagnostics` feature 限定）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn tiled_pipeline_128x64_available(&self) -> bool {
        self.tiled_pipeline_128x64.is_some()
    }

    /// tiled f32 GEMM を実行する。C = A @ B（`m x k` @ `k x n`）。
    ///
    /// ホスト側形状検証は naive 版と同じ `validate_gemm_dims` に加え、
    /// tiled カーネル固有のタイルインデックス算術を保護する
    /// `validate_tiled_k_bound` を経由する（モジュールコメント
    /// 「PoC からの変更点」3 参照）。イシュー #1032 のレジスタブロッキング
    /// 刷新版カーネル（`kernels::TILED_F32`）を既定とし、cp.async 16
    /// バイト整列形状（`n % 4 == 0 && k % 4 == 0`）かつ `new` 時のコン
    /// パイルに成功している場合は cp.async 3 stage パイプライン版
    /// （`kernels_tiled_pipeline::gemm_tiled_pipeline_f32`）へ形状条件付き
    /// で分岐する（`select_tiled_f32_kernel`。GB10 実測に基づく
    /// 本番結線判断はイシュー #1137・`docs/perf/cuda-gemm-tiled-pipeline.md`
    /// 参照）。非整列形状・コンパイル失敗環境では常に classic 版へ
    /// fail-closed にフォールバックするため、呼び出し元から見た挙動・
    /// 検証契約（`validate_gemm_dims`・`validate_tiled_k_bound`）は変わらない。
    pub fn run_tiled_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<Vec<f32>, CudaError> {
        validate_gemm_dims(a.len(), b.len(), m, n, k)?;
        validate_tiled_k_bound(k)?;
        let (func, cfg) = self.select_tiled_f32_kernel(0, m, n, k);
        self.run_f32_kernel(func, a, b, m, n, k, cfg)
    }

    /// バッチ GEMM（`ops.rs::CudaBackendOps::gemm_batched_fp32_strict_impl`
    /// が呼ぶ本体。イシュー #1716）: `a`（`batch * m * k` 要素・行優先の
    /// `[batch, m, k]` 連結バッファ）・`b`（`batch * k * n` 要素・
    /// `[batch, k, n]`）から、各バッチ `i` について `C_i = A_i @ B_i` を
    /// 計算し `[batch, m, n]` の連結出力を返す「バッチループ方式」
    /// （`gridDim.z` によるバッチ化カーネルではない。#1716 実装計画 §8
    /// スコープ外）。
    ///
    /// # 数値契約（bit 同一）
    ///
    /// A・B を [`Self::upload_h2d_new`] で 1 回ずつ H2D し、出力を
    /// [`crate::pool::CudaAllocator::alloc_uninit_f32`] で 1 本だけ確保
    /// したうえで、各バッチを [`Self::launch_tiled_f32_resident`]
    /// （既存の検証済み起動・カーネル選択をそのまま再利用。新規
    /// `unsafe` は追加しない）で起動する。[`select_tiled_f32_kernel`]
    /// の cp.async パイプライン版選択は `a_offset % 4 == 0`（本メソッドの
    /// 呼び出しパターンでは `a_offset = i * m * k`）と
    /// `n % 4 == 0 && k % 4 == 0`（`tiled_pipeline_alignment_ok`）の両方
    /// を要求する。後者が成立する形状では `k % 4 == 0` から
    /// `i * m * k` も `i * k * n` も 4 の倍数になる（`n` 側の条件には
    /// 依存しない）ため、整列形状では全バッチが per-batch（offset 0）と
    /// 同じパイプライン版、非整列形状では全バッチが classic 版を選び、
    /// per-batch 呼び出し（[`Self::run_tiled_f32`] をバッチ回数分呼ぶ
    /// 既定合成実装。`fandhe_ai_tensor_core::gemm_batched_via_per_batch_gemm_fp32_strict`
    /// が経由する経路）と**同一カーネル・同一累積順序**になる。これは
    /// `gemm.rs` 内 `#[cfg(test)]`
    /// （`tiled_f32_kernel_kind_is_uniform_across_batch_offsets_when_aligned`
    /// 等）が固定する。
    ///
    /// # `alloc_uninit_f32` の適用根拠
    ///
    /// 各バッチの起動は出力ビュー `[i*mn, (i+1)*mn)` の全 `m*n` 要素を
    /// カーネル内の書き込みガード（`kernels.rs`／`kernels_tiled_pipeline*.rs`
    /// の `if (row < m && col < n)` 相当。REQ-8）内で必ず書き切り、
    /// バッチ間でビューが重複・欠落なくバッファを分割するため、確保直後
    /// の未初期化領域は起動完了までに全て上書きされ露出しない
    /// （`docs/backend-cuda-pool-allocator-decision.md` §「`alloc_uninit`
    /// の適用」の確認済みケースに準じる。`run_f32_kernel` の同種コメント
    /// 参照）。
    ///
    /// 早期 return（driver 非接触。[`Self::run_f32_kernel`] の `m==0 ||
    /// n==0`／`k==0` 契約とバッチ版として揃える）: `batch == 0 || m == 0
    /// || n == 0` は空ベクタ、`k == 0` は `batch*m*n` 要素の全 0 ベクタを
    /// 返す。
    pub(crate) fn run_tiled_f32_batched(
        &self,
        a: &[f32],
        b: &[f32],
        batch: usize,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<Vec<f32>, CudaError> {
        validate_batched_gemm_dims(batch, a.len(), b.len(), m, n, k)?;
        validate_tiled_k_bound(k)?;

        if batch == 0 || m == 0 || n == 0 {
            return Ok(Vec::new());
        }
        // `validate_batched_gemm_dims` が `batch*m*n` の usize/バイト
        // サイズオーバーフローを既に拒否済みのため、ここでの `mn`／
        // `batch*mn` の乗算は安全に行える。
        let mn = (m as usize) * (n as usize);
        if k == 0 {
            return Ok(vec![0.0f32; batch * mn]);
        }

        self.with_driver_call(|| {
            let a_dev = self.upload_h2d_new(a)?;
            let b_dev = self.upload_h2d_new(b)?;
            let mut c_dev = self.allocator.alloc_uninit_f32(batch * mn)?;

            // 途中の起動失敗でも先行バッチの完了を必ず待ってから drop するため、`?` でその場から
            // 抜けず `Result` を保持する（PR #1841 Cursor Bugbot 指摘対応）。ループ本体は
            // 常駐チェーンの MultiheadAttention（#4507）と共有する `launch_tiled_f32_batched_into`。
            let a_arg = BasedArg::whole(&a_dev);
            let b_arg = BasedArg::whole(&b_dev);
            let launch_result = {
                let mut c_arg = CudaArgMut::View(c_dev.as_view_mut());
                self.launch_tiled_f32_batched_into(&a_arg, &b_arg, &mut c_arg, batch, (m, n, k))
            };

            // 設計判断 A（`launch_tiled_f32_nt_into` 等の doc comment
            // 参照）と同じ根拠: `a_dev`／`b_dev`（`CudaSlice`）・`c_dev`
            // （`PooledCudaHandle`。`Drop` はストリーム順序保証を持たず
            // 即座にプールへ返却される）は、起動失敗で早期 `break` した
            // 場合でも先行バッチのカーネルがまだ書き込み中（非同期
            // 起動）でありうる。`?` で即座に関数を抜けてクロージャの
            // スコープ終了に伴い `a_dev`／`b_dev`／`c_dev` を drop させる
            // と、in-flight のカーネルが書き込み中のメモリを後続の
            // 別確保が再利用しうる（use-after-free／race）。そのため
            // 成功・失敗いずれの経路でも drop 前に必ず同期し、同期
            // 自体が失敗した場合はそちらを優先してエラーとして返す。
            self.stream.synchronize()?;
            launch_result?;

            // 同期点は上記で確保済みのため、以降の readback は既に
            // 完了しているバッファへのアクセスであり安全（#1013 と
            // 同じ設計）。
            crate::memory::readback(&self.stream, &c_dev.as_view())
        })
    }

    /// 連結バッファ上のバッチ GEMM `c[i] = a[i] @ b[i]`（`i in 0..batch`）を、バッチごとの
    /// [`Self::launch_tiled_f32_resident`] 起動として積むだけで行う（H2D・D2H・同期なし）。ホスト版
    /// [`Self::run_tiled_f32_batched`] と常駐チェーンの MultiheadAttention（#4507）が共有する。
    /// 本関数に `unsafe` はない（起動は `launch_tiled_f32_resident` が担う）。
    ///
    /// `a`・`b` は [`BasedArg`]（確保先頭からの offset をビューと一体で保持する型。#4563。自己申告の offset を
    /// 受けない）で、`a`・`b`・`c` は各ビューの先頭から `batch*m*k`・`batch*k*n`・`batch*m*n` 要素を
    /// 等値で持たなければならない。Pipeline 対象形状（`tiled_pipeline_alignment_ok(n, k)`）で `a`・`b` の
    /// base offset が 4 の倍数でないときは、起動前に [`CudaError::UnsupportedLaunchLayout`] で拒否する
    /// （[`check_batched_base_alignment`]）。`c` は要素ごとのスカラー store のため整列を要しない。
    /// `a`・`b` と `c` は別バッファでなければならない（カーネルの `__restrict__`）。実行時のポインタ比較は
    /// 入れず（`device_ptr` は multi-stream mode でストリーム待ちを伴う）、借用規則と呼び出し元の確保方式
    /// （ホスト版は新規確保、MHA はワークスペースの別スロット）で静的に保証する（監査記録 §23）。
    /// 現在の呼び出し元はすべて base 0 を渡す。
    ///
    /// 以下は従来どおり。[`validate_batched_gemm_dims`]・出力長の検査を再実行し、呼び出し元の事前検査に
    /// 頼らない。`a_offset = i * m * k` を `select_tiled_f32_kernel` の cp.async
    /// 整列判定へそのまま渡すため、ホスト版（同じ連結バッファ先頭からの起動）と同一カーネル・同一
    /// 累積順序になる。`batch == 0 || m == 0 || n == 0` は何も起動せず `Ok`。`k == 0` は出力を全 0 に
    /// する処理を呼び出し元が持つため、本関数は [`CudaError::InvalidShape`] で拒否する。
    ///
    /// 途中のバッチで起動が失敗すると、先行バッチは既にストリームに積まれている。呼び出し元は失敗時にも
    /// 同期してからバッファを drop すること（use-after-free の防止。ホスト版はその規律を持つ）。
    pub(crate) fn launch_tiled_f32_batched_into(
        &self,
        a: &BasedArg<'_>,
        b: &BasedArg<'_>,
        c: &mut CudaArgMut<'_>,
        batch: usize,
        (m, n, k): (u32, u32, u32),
    ) -> Result<(), CudaError> {
        validate_batched_gemm_dims(batch, a.arg().len(), b.arg().len(), m, n, k)?;
        validate_tiled_k_bound(k)?;
        if batch == 0 || m == 0 || n == 0 {
            return Ok(());
        }
        if k == 0 {
            return Err(CudaError::InvalidShape {
                detail: "launch_tiled_f32_batched_into: k == 0 must be handled by the caller"
                    .to_string(),
            });
        }
        // 起動前（最初の起動・出力書き込みより前）に A・B の確保先頭からの offset を cp.async の整列要件へ
        // 照らす（#4563。§22.3-1 の所有者決定と同じ扱い: staging せず `UnsupportedLaunchLayout`）。
        check_batched_base_alignment(
            self.tiled_pipeline.is_some(),
            a.base_offset(),
            b.base_offset(),
            n,
            k,
        )?;
        let mk = (m as usize) * (k as usize);
        let kn = (k as usize) * (n as usize);
        let mn = (m as usize) * (n as usize);
        // `validate_batched_gemm_dims` が `batch*m*n` の usize オーバーフローを拒否済み。
        if c.len() != batch * mn {
            return Err(CudaError::InvalidShape {
                detail: format!(
                    "batched gemm output length mismatch: batch*m*n={}, c.len()={}",
                    batch * mn,
                    c.len()
                ),
            });
        }
        for i in 0..batch {
            let a_view = a.sub(i * mk, mk)?;
            let b_view = b.sub(i * kn, kn)?;
            let mut c_view = c.sub_view_mut(i * mn, mn)?;
            self.launch_tiled_f32_resident(&a_view, b_view.arg(), &mut c_view, m, n, k)?;
        }
        Ok(())
    }

    /// [`Self::run_tiled_f32`] と同じ選択（`select_tiled_f32_kernel`）
    /// を、`internal-diagnostics` feature 限定で常に classic 版
    /// （`kernels::TILED_F32`）へ強制した版。診断・A/B ベンチ
    /// （`examples/gemm_tiled_pipeline_bench.rs`）・bit 一致テスト
    /// （`tests/cpu_cuda_tiled_pipeline_parity.rs`）の base 側入口として使う
    /// （イシュー #1137）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn run_tiled_f32_classic(
        &self,
        a: &[f32],
        b: &[f32],
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<Vec<f32>, CudaError> {
        validate_gemm_dims(a.len(), b.len(), m, n, k)?;
        validate_tiled_k_bound(k)?;
        self.run_f32_kernel(
            &self.tiled_f32,
            a,
            b,
            m,
            n,
            k,
            tiled_f32_launch_config(m, n),
        )
    }

    /// tiled f16 GEMM を実行する。手順は [`Self::run_tiled_f32`] と同一。
    pub fn run_tiled_f16(
        &self,
        a: &[f16],
        b: &[f16],
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<Vec<f16>, CudaError> {
        validate_gemm_dims(a.len(), b.len(), m, n, k)?;
        validate_tiled_k_bound(k)?;
        self.run_f16_kernel(&self.tiled_f16, a, b, m, n, k, TILED_BLOCK_DIM)
    }

    /// イシュー #1033: `kernels_tiled_pipeline::tiled_pipeline_f32_source()`
    /// を実行する。[`Self::run_tiled_f32`] の**選択可能な変種**（本番既定
    /// 経路は置き換えない。`kernels_tiled_pipeline.rs` 冒頭コメント
    /// 「位置づけ・非結線」参照）。
    ///
    /// ホスト側形状検証は `validate_gemm_dims` に加え、
    /// `validate_tiled_pipeline_k_bound`・cp.async 16 バイト整列検証
    /// （`tiled_pipeline_alignment_ok`。満たさない形状は
    /// `CudaError::InvalidShape` を返す。フォールバック経路を持たない
    /// 単独の選択可能変種のため fail-closed に拒否する契約）を経由する。
    /// カーネル自体が使用不能（`new` 時のコンパイル失敗。cp.async は
    /// sm_80 以降限定）な場合は `CudaError::TiledPipelineUnavailable` を
    /// 返す。
    pub fn run_tiled_pipeline_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<Vec<f32>, CudaError> {
        validate_gemm_dims(a.len(), b.len(), m, n, k)?;
        validate_tiled_pipeline_k_bound(k)?;
        if !tiled_pipeline_alignment_ok(n, k) {
            return Err(CudaError::InvalidShape {
                detail: format!(
                    "tiled pipeline kernel requires n % 4 == 0 && k % 4 == 0 \
                     (cp.async 16-byte transfer granularity): n={n}, k={k}"
                ),
            });
        }
        // codex-review P2 指摘（PR #1071）: 形状検証（`validate_gemm_dims`・
        // `validate_tiled_pipeline_k_bound`・整列検証）を先に完了させ、
        // `m == 0 || n == 0`（他の `run_*_f32` 系と同じ正当な no-op 形状。
        // 本関数コメント「ホスト側形状検証」参照）を `self.tiled_pipeline`
        // ハンドル参照より前に判定する。従来は逆順だったため、cp.async
        // 非対応環境（sm_80 未満・NVRTC コンパイル失敗等で `tiled_pipeline`
        // が `None`）では正当なゼロ次元入力まで
        // `CudaError::TiledPipelineUnavailable` として拒否されていた。
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }
        let func =
            self.tiled_pipeline
                .as_ref()
                .ok_or_else(|| CudaError::TiledPipelineUnavailable {
                    detail: self.tiled_pipeline_error.clone().unwrap_or_else(|| {
                        "tiled pipeline kernel unavailable for an unknown reason".to_string()
                    }),
                })?;
        self.run_f32_kernel(
            func.as_cuda_function(),
            a,
            b,
            m,
            n,
            k,
            func.launch_config(m, n),
        )
    }

    /// [`Self::run_tiled_pipeline_f32`] が使用可能かを返す（`new` 時の
    /// cp.async カーネルコンパイルに成功しているか）。`wmma_tf32_opt_available`
    /// と同じ理由（形状に依らない静的な可用性照会 API。テスト・bench
    /// example が実行前に判定できるようにするため）で公開する。
    pub fn tiled_pipeline_available(&self) -> bool {
        self.tiled_pipeline.is_some()
    }

    /// [`Self::tiled_pipeline_available`] が `false` の場合の失敗理由
    /// （`wmma_tf32_opt_unavailable_reason` と同じ理由で公開する）。
    pub fn tiled_pipeline_unavailable_reason(&self) -> Option<&str> {
        self.tiled_pipeline_error.as_deref()
    }

    /// `device` 上で任意のステージ数（2〜4）の tiled pipeline カーネルを
    /// オンデマンドでコンパイルする（イシュー #1033・
    /// `examples/gemm_tiled_pipeline_bench.rs` の 3 vs 4 stage 比較専用。
    /// `kernels_tiled_pipeline.rs` 冒頭コメント「stages=4 版はベンチ用途に
    /// 限りオンデマンドでコンパイルする」参照）。本番オブジェクト
    /// （[`new`](Self::new) が保持する既定ステージ数固定の
    /// `Self::tiled_pipeline`）の初期化コストには影響しない独立した
    /// コンパイル経路であり、`&self` を取らない（`CudaGemm` の状態に
    /// 触れず `device` のみから完結するため）。
    ///
    /// **公開面ゲート（codex-review P1 指摘・PR #1071）**: 本関数はベンチ
    /// 専用（`examples/gemm_tiled_pipeline_bench.rs`）であり本番ディスパッチ
    /// 経路（`run_tiled_pipeline_f32`・既定 `run_tiled_f32`）からは呼ばれ
    /// ない。`SpecializedMmaKernelHandle::compile`（`gemm_auto.rs`）と同じ
    /// `internal-diagnostics` feature（既定 off）でゲートし、通常ビルドの
    /// 安定した公開 API 面から除外する（`lib.rs` の `TiledPipelineFunction`
    /// re-export コメント参照）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn compile_tiled_pipeline_variant(
        device: &CudaDevice,
        stages: u32,
    ) -> Result<TiledPipelineFunction, CudaError> {
        let source = kernels_tiled_pipeline::tiled_pipeline_f32_source_with_stages(stages)?;
        let descriptor = CudaKernelDescriptor::new_with_compiled_dims(
            "tiled_pipeline_f32_variant",
            fandhe_ai_tensor_core::dispatch::GemmShape::new(0, 0, 0),
            kernels_tiled_pipeline::TP_BM,
            kernels_tiled_pipeline::TP_BN,
            kernels_tiled_pipeline::TP_BK,
            stages,
            fandhe_ai_tensor_core::dispatch::DType::F32,
            CompiledDims::DYNAMIC_ALL,
        )?;
        let func = load_function_cached(device, descriptor, &source, "gemm_tiled_pipeline_f32")?;
        let context_ptr = Arc::as_ptr(device.context()) as usize;
        Ok(TiledPipelineFunction {
            func,
            context_ptr,
            tile: TiledPipelineTile::Bm64Bn64,
        })
    }

    /// 128×64×16 pipeline カーネル（イシュー #1343）の任意ステージ数
    /// （`kernels_tiled_pipeline_128x64::TP128_MIN_STAGES`..=
    /// `kernels_tiled_pipeline_128x64::TP128_MAX_STAGES`）変種を
    /// オンデマンドでコンパイルする（[`Self::compile_tiled_pipeline_variant`]
    /// の 128×64 版。`examples/gemm_tiled_pipeline_bench.rs` の段数比較・
    /// A/B 計測用途。`&self` を取らない理由・公開面ゲートの理由は同メソッド
    /// と同一）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn compile_tiled_pipeline_128x64_variant(
        device: &CudaDevice,
        stages: u32,
    ) -> Result<TiledPipelineFunction, CudaError> {
        let source =
            kernels_tiled_pipeline_128x64::tiled_pipeline_128x64_f32_source_with_stages(stages)?;
        let descriptor = CudaKernelDescriptor::new_with_compiled_dims(
            "tiled_pipeline_f32_128x64_variant",
            fandhe_ai_tensor_core::dispatch::GemmShape::new(0, 0, 0),
            kernels_tiled_pipeline_128x64::TP128_BM,
            kernels_tiled_pipeline_128x64::TP128_BN,
            kernels_tiled_pipeline_128x64::TP128_BK,
            stages,
            fandhe_ai_tensor_core::dispatch::DType::F32,
            CompiledDims::DYNAMIC_ALL,
        )?;
        let func = load_function_cached(
            device,
            descriptor,
            &source,
            "gemm_tiled_pipeline_128x64_f32",
        )?;
        let context_ptr = Arc::as_ptr(device.context()) as usize;
        Ok(TiledPipelineFunction {
            func,
            context_ptr,
            tile: TiledPipelineTile::Bm128Bn64,
        })
    }

    /// persistent タイルキュー版 pipeline カーネル（イシュー #1346）の
    /// 任意ステージ数変種を `device` 上でオンデマンドでコンパイルする
    /// （64×64 版。[`Self::compile_tiled_pipeline_variant`] と同じく
    /// `&self` を取らず `device` のみから完結し、本番オブジェクト
    /// （[`new`](Self::new)）の初期化コストには一切影響しない）。
    ///
    /// `blocks_per_sm`: grid サイズ（`persistent_grid_blocks`）の SM
    /// あたり block 数。`Some(v)`（`v >= 1`）は明示指定（`Some(1)` は
    /// 「grid = SM 数」を意味する。イシュー #1346 の受け入れ条件が挙げる
    /// 構成）。`Some(0)` は `CudaError::InvalidKernelConfig` を返す
    /// （grid=0 の driver launch エラーを未然に防ぐ）。`None` は
    /// `cudarc` の `occupancy_max_active_blocks_per_multiprocessor`
    /// （`CU_OCCUPANCY_DEFAULT` フラグ・動的共有メモリ 0 バイト。本カーネル
    /// は動的共有メモリを使わない）で占有可能 block 数を実測する。
    /// SM 数（[`crate::device::CudaDevice::multiprocessor_count`]）の取得
    /// に失敗する環境、または占有率実測が `0` を返す環境では
    /// `CudaError::TiledPipelineUnavailable` を返す（fail-closed。grid=0
    /// の起動へ進めないための拒否）。
    ///
    /// タイルキューカウンタ（`tile_counter`）は本関数の中で `device` から
    /// 長さ 1 の `CudaSlice<u32>` として確保し、返すハンドルへ封じ込める
    /// （[`PersistentTiledPipelineFunction`] ドキュメンテーションコメント
    /// 参照）。
    ///
    /// 実装本体は `compile_tiled_pipeline_persistent_generic`（イシュー
    /// #1347 で 128×64 版〈[`Self::compile_tiled_pipeline_persistent_128x64_variant`]〉
    /// と共通化した private ヘルパー）へ委譲する薄いラッパー。
    ///
    /// **公開面ゲート**: [`Self::compile_tiled_pipeline_variant`] と同じ
    /// `internal-diagnostics` feature（既定 off）でゲートし、通常ビルドの
    /// 安定した公開 API 面から除外する。
    #[cfg(feature = "internal-diagnostics")]
    pub fn compile_tiled_pipeline_persistent_variant(
        device: &CudaDevice,
        stages: u32,
        blocks_per_sm: Option<u32>,
    ) -> Result<PersistentTiledPipelineFunction, CudaError> {
        compile_tiled_pipeline_persistent_generic(
            device,
            TiledPipelineTile::Bm64Bn64,
            stages,
            blocks_per_sm,
        )
    }

    /// persistent タイルキュー版 128×64×16 pipeline カーネル（イシュー
    /// #1347）の任意ステージ数変種を `device` 上でオンデマンドで
    /// コンパイルする（[`Self::compile_tiled_pipeline_persistent_variant`]
    /// の 128×64 版。パラメータ・エラー契約は同一で、タイル構成のみが
    /// 異なる）。
    ///
    /// **公開面ゲート**: [`Self::compile_tiled_pipeline_persistent_variant`]
    /// と同じ `internal-diagnostics` feature（既定 off）でゲートする。
    #[cfg(feature = "internal-diagnostics")]
    pub fn compile_tiled_pipeline_persistent_128x64_variant(
        device: &CudaDevice,
        stages: u32,
        blocks_per_sm: Option<u32>,
    ) -> Result<PersistentTiledPipelineFunction, CudaError> {
        compile_tiled_pipeline_persistent_generic(
            device,
            TiledPipelineTile::Bm128Bn64,
            stages,
            blocks_per_sm,
        )
    }

    /// [`new`](Self::new) が保持する既定 3 stage の `Self::tiled_pipeline`
    /// が実際にどちらのタイル構成（[`TiledPipelineTile`]）でコンパイル
    /// されているかを返す（既定は常に `Some(Bm64Bn64)`。
    /// `TILED_PIPELINE_128X64_PRODUCTION_ENABLED` が有効化されない限り
    /// `Bm128Bn64` にはならない。[`Self::new_with_tiled_pipeline_128x64`]
    /// 経由で構築したインスタンスでは `Some(Bm128Bn64)` になる。cp.async
    /// 非対応環境等でコンパイル自体に失敗している場合は `None`。診断・
    /// テスト専用の可観測点のため `internal-diagnostics` feature 限定）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn tiled_pipeline_tile(&self) -> Option<TiledPipelineTile> {
        self.tiled_pipeline
            .as_ref()
            .map(TiledPipelineFunction::tile)
    }

    /// [`Self::new`] と同じ手順で構築したうえで、`tiled_pipeline` スロット
    /// を 128×64 版（イシュー #1343。`compile_tiled_pipeline_128x64`）へ
    /// 差し替えた診断専用インスタンスを返す。
    ///
    /// `run_tiled_f32` 系 3 入口（`Self::select_tiled_f32_kernel`）は
    /// `self.tiled_pipeline` を直接参照するため、本コンストラクタで得た
    /// インスタンスに対しては cp.async 16 バイト整列形状（`n % 4 == 0 &&
    /// k % 4 == 0`）で自動的に 128×64 カーネルへ分岐する（#1344 の GB10
    /// 実機比較・`tests/cpu_cuda_tiled_pipeline_parity.rs` の bit 一致
    /// 自己検証が使う経路）。`TILED_PIPELINE_128X64_PRODUCTION_ENABLED`
    /// の値には依存しない（常に 128×64 をコンパイルする明示的な opt-in
    /// 経路であり、本番既定 [`Self::new`] の挙動は変えない）。
    ///
    /// 128×64 カーネルのコンパイルに失敗した場合は `CudaError`（NVRTC・
    /// module ロード起因のエラー種別。`compile_tiled_pipeline_128x64` が
    /// 返すものをそのまま伝播）を返す（fail-closed。`Self::new` 自体は
    /// 64×64 版のコンパイル失敗を早期 return に合流させない fail-soft
    /// 方針だが、本コンストラクタは診断用途で「呼び出し元が明示的に
    /// 128×64 を要求した」ことが前提のため、失敗を握りつぶさず即座に
    /// 伝える）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn new_with_tiled_pipeline_128x64(device: &CudaDevice) -> Result<Self, CudaError> {
        let mut gemm = Self::new(device)?;
        let func = compile_tiled_pipeline_128x64(device)?;
        gemm.tiled_pipeline = Some(func);
        gemm.tiled_pipeline_error = None;
        Ok(gemm)
    }

    /// デバイス常駐済みの A/B/C バッファに対して、任意のコンパイル済み
    /// tiled pipeline カーネル（既定 3 stage の `Self::tiled_pipeline`、
    /// または [`Self::compile_tiled_pipeline_variant`] が返す任意段数の
    /// 変種）を起動し、完了を待たずに投入する（`#1013` の非同期投入契約。
    /// [`Self::launch_tiled_f32`] と同じ「GPU 実行のみ」区間をベンチ計測
    /// できるよう公開する）。
    ///
    /// ホスト側形状検証は [`Self::run_tiled_pipeline_f32`] と同一
    /// （`validate_gemm_dims`・`validate_tiled_pipeline_k_bound`・
    /// cp.async 16 バイト整列検証）に加え、デバイスバッファ長
    /// （`a_dev`/`b_dev`/`c_dev`）が `m/n/k` と 1:1 対応することを起動前に
    /// 検証する（`launch_tiled_f32` と同じ「safe な公開 API である以上、
    /// 呼び出し元の契約違反から独立して GPU 側 OOB を防ぐ」判断）。
    ///
    /// **context 一致検証（codex-review P1 指摘・PR #1071）**: `func` が
    /// `self.stream`（＝この `CudaGemm` を構築した `CudaDevice`）と同じ
    /// `CudaContext` から生成されたことを [`TiledPipelineFunction`] の
    /// `context_ptr`（型ドキュメントコメント参照）で fail-closed に検証
    /// する。複数 GPU・複数 `CudaContext` 利用時に、別 context で
    /// `compile_tiled_pipeline_variant` して得たハンドルをこのインスタンス
    /// へ渡すと、context 固有の `CUfunction` と本インスタンスの
    /// `stream`／デバイスバッファを混在させた `unsafe` launch に到達し
    /// うる（invalid device context・実質的な UB／OOB リスク）ため、
    /// 起動前に一致しなければ `CudaError::TiledPipelineContextMismatch`
    /// を返し `unsafe` launch へ到達させない。
    ///
    /// **バッファ生成元 context の検証（codex-review P0 指摘・PR #1071）**:
    /// 上記の `func` 検証だけでは、公開引数 `a_dev`/`b_dev`/`c_dev`
    /// （いずれも safe な [`CudaSlice`]）が同じ context 由来かどうかを
    /// 保証できない。`CudaSlice` はどの `CudaDevice`／`CudaContext` で
    /// 確保したものでも safe Rust から本関数へ渡せてしまうため、
    /// 呼び出し元が別の `CudaDevice`（＝別 `CudaGemm`）で確保した
    /// `CudaSlice` を（長さだけ `m/n/k` と一致させて）この
    /// `CudaGemm`（別 context の `stream`）へ渡すと、context 固有の
    /// デバイスポインタと本インスタンスの `stream` を混在させた
    /// `unsafe` launch に到達し、invalid device context・実質的な
    /// UB／OOB リスクを招く。`CudaSlice::context()`
    /// （cudarc 0.19.8 `driver::safe::core::CudaSlice::context`）が
    /// 返す `Arc<CudaContext>` のポインタ同一性を `self.stream.context()`
    /// と `func` 側と同じ fail-closed 方式で検証し、3 バッファのいずれか
    /// が不一致なら `CudaError::TiledPipelineContextMismatch` を返して
    /// `unsafe` launch へ到達させない。
    ///
    /// **`m == 0 || n == 0`（codex-review P1 指摘・PR #1071）**:
    /// `validate_gemm_dims` は naive/tiled 系（`run_f32_kernel` 冒頭コメント
    /// 参照）と同じくこの形状を正当な no-op として受理するが、そのまま
    /// `tiled_pipeline_launch_config` を呼ぶと grid_dim の x（n 由来）また
    /// は y（m 由来）が 0 になり driver launch へ進んでしまう。
    /// `run_tiled_pipeline_f32` は早期 return で空の結果を返す一方、本関数
    /// （常駐 API）はこれまで検証後に無条件で launch config を構築して
    /// いたため、ゼロ次元形状で `CUDA_ERROR_INVALID_VALUE` 等になり得た。
    /// `validate_output_len` の直後（launch config 構築前）で no-op を
    /// `Ok(())` として返し、`c_dev`（論理長 0）に触れず・カーネルを起動
    /// せずに `run_tiled_pipeline_f32` と同じ契約へ揃える。
    ///
    /// **公開面ゲート（codex-review P1 指摘・PR #1071）**: 本関数は
    /// `compile_tiled_pipeline_variant` と同じくベンチ専用の常駐 API
    /// （`examples/gemm_tiled_pipeline_bench.rs`）であり本番ディスパッチ
    /// 経路からは呼ばれない。同じ `internal-diagnostics` feature（既定
    /// off）でゲートする（`lib.rs` の `TiledPipelineFunction` re-export
    /// コメント参照）。
    #[cfg(feature = "internal-diagnostics")]
    #[allow(clippy::too_many_arguments)]
    pub fn launch_tiled_pipeline_f32(
        &self,
        func: &TiledPipelineFunction,
        a_dev: &GuardedSlice<f32>,
        b_dev: &GuardedSlice<f32>,
        c_dev: &mut GuardedSlice<f32>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), CudaError> {
        let self_context_ptr = Arc::as_ptr(self.stream.context()) as usize;
        if func.context_ptr() != self_context_ptr {
            return Err(CudaError::TiledPipelineContextMismatch {
                detail: "TiledPipelineFunction was compiled against a different CudaContext \
                         (different CudaDevice/GPU) than this CudaGemm instance's stream; \
                         refusing to launch across mismatched CUDA contexts"
                    .to_string(),
            });
        }
        // codex-review P0 指摘（PR #1071）: `func` の context 一致検証だけ
        // では、safe な `CudaSlice` 引数が別 `CudaDevice`／`CudaContext`
        // 由来である可能性を排除できない（長さの一致のみでは検出不能）。
        // `CudaSlice::context()` のポインタ同一性を `self_context_ptr` と
        // 個別に fail-closed 検証し、混在した `unsafe` launch を防ぐ
        // （関数ドキュメントコメント「バッファ生成元 context の検証」参照）。
        // `GuardedSlice::as_raw`（crate 内部限定）で内部の `CudaSlice` へ
        // アクセスする（`memory.rs::GuardedSlice` ドキュメンテーション
        // コメント「公開アクセス面」参照。codex-review P0 再指摘対応・
        // PR #1390 再々々修正）。
        for (name, buf_context_ptr) in [
            ("a_dev", Arc::as_ptr(a_dev.as_raw().context()) as usize),
            ("b_dev", Arc::as_ptr(b_dev.as_raw().context()) as usize),
            ("c_dev", Arc::as_ptr(c_dev.as_raw().context()) as usize),
        ] {
            if buf_context_ptr != self_context_ptr {
                return Err(CudaError::TiledPipelineContextMismatch {
                    detail: format!(
                        "{name} was allocated on a different CudaContext (different \
                         CudaDevice/GPU) than this CudaGemm instance's stream; refusing \
                         to launch across mismatched CUDA contexts"
                    ),
                });
            }
        }
        validate_gemm_dims(a_dev.as_raw().len(), b_dev.as_raw().len(), m, n, k)?;
        validate_tiled_pipeline_k_bound(k)?;
        if !tiled_pipeline_alignment_ok(n, k) {
            return Err(CudaError::InvalidShape {
                detail: format!(
                    "tiled pipeline kernel requires n % 4 == 0 && k % 4 == 0 \
                     (cp.async 16-byte transfer granularity): n={n}, k={k}"
                ),
            });
        }
        validate_output_len(c_dev.as_raw().len(), m, n)?;
        if m == 0 || n == 0 {
            return Ok(());
        }

        let cfg = func.launch_config(m, n);
        let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

        // codex-review P0 指摘対応（PR #1390 是正）: `Self::with_driver_call`
        // 参照。
        //
        // SAFETY: `run_f32_kernel`／`launch_tiled_f32` と同一の根拠。
        // カーネル引数（a_dev/b_dev/c_dev・m_i/n_i/k_i）は上記で検証済みの
        // m/n/k と 1:1 対応し、カーネル内の手動境界チェック（cp.async
        // src_size ゼロ充填・エピローグ guarded store。
        // `kernels_tiled_pipeline.rs` 冒頭コメント「REQ-8」参照）と合わせて
        // OOB 読み書きが起きない根拠とする。
        self.with_driver_call(|| {
            unsafe {
                self.stream
                    .launch_builder(func.as_cuda_function())
                    .arg(a_dev.as_raw())
                    .arg(b_dev.as_raw())
                    .arg(c_dev.as_raw_mut())
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&k_i)
                    .launch(cfg)?;
            }
            // 非同期投入契約（#1013）。完了保証は呼び出し元の次の同期点
            // （`download_f32`／明示 `synchronize`）へ委ねる。
            Ok(())
        })
    }

    /// デバイス常駐済みの A/B/C バッファに対して persistent タイルキュー版
    /// pipeline カーネル（イシュー #1346・
    /// [`Self::compile_tiled_pipeline_persistent_variant`] が返す
    /// ハンドル）を起動し、完了を待たずに投入する（[`Self::
    /// launch_tiled_pipeline_f32`] と同じ「GPU 実行のみ」区間をベンチ
    /// 計測できるよう公開する非同期投入契約〈#1013〉）。
    ///
    /// ホスト側形状検証・context 一致検証（`func`・`a_dev`/`b_dev`/`c_dev`
    /// の 4 者いずれも `self.stream` と同じ `CudaContext` 由来であること）
    /// は [`Self::launch_tiled_pipeline_f32`] と同一の理由・同一の手順
    /// （codex-review P0/P1 指摘・PR #1071 の対応をそのまま踏襲）。
    /// `func.tile_counter` は `compile_tiled_pipeline_persistent_variant`
    /// が `func` と同じ `device` から確保しているため、`func` の
    /// context 一致検証がこのバッファの context も暗黙に保証する
    /// （[`PersistentTiledPipelineFunction`] ドキュメンテーションコメント
    /// 参照。個別の context 検証は不要）。
    ///
    /// 起動前に `self.stream.memset_zeros(&mut func.tile_counter)` で
    /// カウンタをストリーム順序でゼロ化してから起動する（CUDA のストリー
    /// ム内順序実行契約により、この memset はカーネル起動より必ず先に
    /// GPU 上で完了する。明示的な同期は不要。#1013 と同じ前提）。
    ///
    /// grid サイズは `persistent_grid_blocks`（`func.num_sms` ×
    /// `func.blocks_per_sm`、出力タイル総数
    /// `persistent_tile_count` に頭打ち）で決まり、ブロック次元は
    /// `kernels_tiled_pipeline::TP_BLOCK_THREADS` 固定 1 次元（非
    /// persistent 版と同じスレッド分解契約。`kernels_tiled_pipeline.rs`
    /// 参照）。
    ///
    /// **公開面ゲート**: [`Self::launch_tiled_pipeline_f32`] と同じ
    /// `internal-diagnostics` feature（既定 off）でゲートする。
    #[cfg(feature = "internal-diagnostics")]
    #[allow(clippy::too_many_arguments)]
    pub fn launch_tiled_pipeline_persistent_f32(
        &self,
        func: &mut PersistentTiledPipelineFunction,
        a_dev: &GuardedSlice<f32>,
        b_dev: &GuardedSlice<f32>,
        c_dev: &mut GuardedSlice<f32>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), CudaError> {
        let self_context_ptr = Arc::as_ptr(self.stream.context()) as usize;
        if func.context_ptr != self_context_ptr {
            return Err(CudaError::TiledPipelineContextMismatch {
                detail: "PersistentTiledPipelineFunction was compiled against a different \
                         CudaContext (different CudaDevice/GPU) than this CudaGemm instance's \
                         stream; refusing to launch across mismatched CUDA contexts"
                    .to_string(),
            });
        }
        // `GuardedSlice::as_raw`（crate 内部限定）参照:
        // `launch_tiled_pipeline_f32` ドキュメンテーションコメント。
        for (name, buf_context_ptr) in [
            ("a_dev", Arc::as_ptr(a_dev.as_raw().context()) as usize),
            ("b_dev", Arc::as_ptr(b_dev.as_raw().context()) as usize),
            ("c_dev", Arc::as_ptr(c_dev.as_raw().context()) as usize),
        ] {
            if buf_context_ptr != self_context_ptr {
                return Err(CudaError::TiledPipelineContextMismatch {
                    detail: format!(
                        "{name} was allocated on a different CudaContext (different \
                         CudaDevice/GPU) than this CudaGemm instance's stream; refusing \
                         to launch across mismatched CUDA contexts"
                    ),
                });
            }
        }
        validate_gemm_dims(a_dev.as_raw().len(), b_dev.as_raw().len(), m, n, k)?;
        validate_tiled_pipeline_k_bound(k)?;
        if !tiled_pipeline_alignment_ok(n, k) {
            return Err(CudaError::InvalidShape {
                detail: format!(
                    "persistent tiled pipeline kernel requires n % 4 == 0 && k % 4 == 0 \
                     (cp.async 16-byte transfer granularity): n={n}, k={k}"
                ),
            });
        }
        validate_output_len(c_dev.as_raw().len(), m, n)?;
        if m == 0 || n == 0 {
            return Ok(());
        }

        let num_tiles = persistent_tile_count(func.tile, m, n)?;
        let grid_blocks = persistent_grid_blocks(num_tiles, func.num_sms, func.blocks_per_sm);
        let cfg = LaunchConfig {
            grid_dim: (grid_blocks, 1, 1),
            // イシュー #1347: ブロックスレッド数を `func.tile`
            // （[`TiledPipelineTile`]）から導出する（従来は 64×64 固定
            // `TP_BLOCK_THREADS` だったが、128×64 persistent 版
            // 〈`TP128_BLOCK_THREADS`〉の追加に伴い一般化。真実源は
            // コンパイル時にカーネルソースへ埋め込んだ `TP*_BLOCK_THREADS`
            // と同一の [`persistent_block_threads`]）。
            block_dim: (persistent_block_threads(func.tile), 1, 1),
            shared_mem_bytes: 0,
        };
        let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

        // codex-review P0 指摘対応（PR #1390 是正）: `Self::with_driver_call`
        // 参照。ストリーム順序でのゼロ化（メソッドコメント「起動前に」
        // 参照）もカーネル起動と同じ排他区間に含める。
        //
        // SAFETY: `launch_tiled_pipeline_f32` と同一の根拠。カーネル引数
        // （a_dev/b_dev/c_dev・m_i/n_i/k_i・tile_counter）は上記で検証済み
        // の m/n/k と 1:1 対応し、カーネル内の手動境界チェック（cp.async
        // src_size ゼロ充填・エピローグ guarded store。非 persistent 版と
        // 共有の `TP_TILE_CORE`）と合わせて OOB 読み書きが起きない根拠と
        // する。タイル取得ループの `break` 判定（`tile_u >=
        // (unsigned int)num_tiles`）はカーネル側で unsigned 比較のため、
        // 余分に起動された CTA も範囲外タイルへは到達しない。
        //
        // `&func.func`（不変借用）と `&mut func.tile_counter`（可変借用）
        // は構造体の異なるフィールドへの直接アクセスであり、借用検査器は
        // これらを独立した借用として扱う（`func.as_cuda_function()` の
        // ような `&self` 経由のアクセサを介さず直接フィールドへアクセス
        // することで、`func` 全体の借用に潰れないようにしている）。
        self.with_driver_call(|| {
            self.stream.memset_zeros(&mut func.tile_counter)?;
            unsafe {
                self.stream
                    .launch_builder(&func.func)
                    .arg(a_dev.as_raw())
                    .arg(b_dev.as_raw())
                    .arg(c_dev.as_raw_mut())
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&k_i)
                    .arg(&mut func.tile_counter)
                    .launch(cfg)?;
            }
            // 非同期投入契約（#1013）。完了保証は呼び出し元の次の同期点
            // （`download_f32`／明示 `synchronize`）へ委ねる。
            Ok(())
        })
    }

    /// ホストスライス入出力の persistent タイルキュー版 pipeline カーネル
    /// 実行（[`Self::run_tiled_pipeline_f32`] の persistent 版。イシュー
    /// #1346）。[`Self::upload_f32`]・[`Self::alloc_output_f32`]・
    /// [`Self::launch_tiled_pipeline_persistent_f32`]・
    /// `crate::memory::readback` を組み合わせた便宜 API で、新規 `unsafe`
    /// は導入しない。
    ///
    /// ホスト側形状検証・`m == 0 || n == 0`／`k == 0` の no-op 契約は
    /// [`Self::run_tiled_pipeline_f32`] と同一。
    ///
    /// **公開面ゲート**: [`Self::launch_tiled_pipeline_persistent_f32`]
    /// と同じ `internal-diagnostics` feature（既定 off）でゲートする。
    #[cfg(feature = "internal-diagnostics")]
    pub fn run_tiled_pipeline_persistent_f32(
        &self,
        func: &mut PersistentTiledPipelineFunction,
        a: &[f32],
        b: &[f32],
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<Vec<f32>, CudaError> {
        validate_gemm_dims(a.len(), b.len(), m, n, k)?;
        validate_tiled_pipeline_k_bound(k)?;
        if !tiled_pipeline_alignment_ok(n, k) {
            return Err(CudaError::InvalidShape {
                detail: format!(
                    "persistent tiled pipeline kernel requires n % 4 == 0 && k % 4 == 0 \
                     (cp.async 16-byte transfer granularity): n={n}, k={k}"
                ),
            });
        }
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }
        if k == 0 {
            return Ok(vec![0.0f32; (m as usize) * (n as usize)]);
        }

        let (a_dev, b_dev) = self.upload_f32(a, b)?;
        let mut c_dev = self.alloc_output_f32(m, n)?;
        self.launch_tiled_pipeline_persistent_f32(func, &a_dev, &b_dev, &mut c_dev, m, n, k)?;
        // codex-review P0 指摘対応（PR #1390 是正）: `Self::with_driver_call`
        // 参照（`upload_f32`／`launch_tiled_pipeline_persistent_f32` は
        // それぞれ内部で既に排他区間へ参加済み。本行の readback も同様に
        // 参加させる）。
        self.with_driver_call(|| crate::memory::readback(&self.stream, c_dev.as_raw()))
    }

    /// デバイス常駐済みの A/B/C バッファに対して Stream-K 版 pipeline カーネル
    /// （イシュー #1358・[`CudaGemm::compile_tiled_pipeline_streamk_variant`] が返す
    /// ハンドル）を起動し、完了を待たずに投入する（[`CudaGemm::
    /// launch_tiled_pipeline_persistent_f32`] と同じ「GPU 実行のみ」区間を
    /// ベンチ計測できるよう公開する非同期投入契約〈#1013〉）。
    ///
    /// ホスト側形状検証・context 一致検証は
    /// [`CudaGemm::launch_tiled_pipeline_persistent_f32`] と同一の理由・
    /// 同一の手順（`func`・`a_dev`/`b_dev`/`c_dev` の 4 者いずれも
    /// `self.stream` と同じ `CudaContext` 由来であること）。`func.unit_counter`／
    /// `func.partials` は `compile_tiled_pipeline_streamk_variant` が `func`
    /// と同じ `device` から確保しているため、`func` の context 一致検証が
    /// これらのバッファの context も暗黙に保証する。
    ///
    /// 起動前に `self.stream.memset_zeros(&mut func.unit_counter)` でカウンタ
    /// をゼロ化してから Stream-K 本体カーネルを起動する（`partials` は
    /// memset しない。[`StreamKTiledPipelineFunction`] ドキュメンテーション
    /// コメント参照）。[`StreamKPlan::is_active`] が `true`
    /// （`remainder_tiles > 0`）の場合のみ、同一ストリームへ続けて fixup
    /// カーネルを投入する（`remainder_tiles == 0` の形状では部分和が一切
    /// 書かれないため fixup は不要かつ `blockIdx.x` 0 の grid 起動を避ける）。
    ///
    /// 返り値は実際に使った [`StreamKPlan`]（呼び出し元が分割の有無・単位数
    /// 等を検査できるようにする。`internal-diagnostics` 診断用途）。
    ///
    /// **公開面ゲート**: `internal-diagnostics` feature（既定 off）でゲート
    /// する。
    #[cfg(feature = "internal-diagnostics")]
    #[allow(clippy::too_many_arguments)]
    pub fn launch_tiled_pipeline_streamk_f32(
        &self,
        func: &mut StreamKTiledPipelineFunction,
        a_dev: &GuardedSlice<f32>,
        b_dev: &GuardedSlice<f32>,
        c_dev: &mut GuardedSlice<f32>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<StreamKPlan, CudaError> {
        let self_context_ptr = Arc::as_ptr(self.stream.context()) as usize;
        if func.context_ptr != self_context_ptr {
            return Err(CudaError::TiledPipelineContextMismatch {
                detail:
                    "StreamKTiledPipelineFunction was compiled against a different CudaContext \
                     (different CudaDevice/GPU) than this CudaGemm instance's stream; refusing \
                     to launch across mismatched CUDA contexts"
                        .to_string(),
            });
        }
        // `GuardedSlice::as_raw`（crate 内部限定）参照:
        // `launch_tiled_pipeline_persistent_f32` ドキュメンテーション
        // コメントと同一の理由（codex-review P0 指摘対応・PR #1390
        // 再修正でこの Stream-K 版も揃えた）。
        for (name, buf_context_ptr) in [
            ("a_dev", Arc::as_ptr(a_dev.as_raw().context()) as usize),
            ("b_dev", Arc::as_ptr(b_dev.as_raw().context()) as usize),
            ("c_dev", Arc::as_ptr(c_dev.as_raw().context()) as usize),
        ] {
            if buf_context_ptr != self_context_ptr {
                return Err(CudaError::TiledPipelineContextMismatch {
                    detail: format!(
                        "{name} was allocated on a different CudaContext (different \
                     CudaDevice/GPU) than this CudaGemm instance's stream; refusing to \
                     launch across mismatched CUDA contexts"
                    ),
                });
            }
        }
        validate_gemm_dims(a_dev.as_raw().len(), b_dev.as_raw().len(), m, n, k)?;
        validate_tiled_pipeline_k_bound(k)?;
        if !tiled_pipeline_alignment_ok(n, k) {
            return Err(CudaError::InvalidShape {
                detail: format!(
                    "streamk tiled pipeline kernel requires n % 4 == 0 && k % 4 == 0 (cp.async \
                 16-byte transfer granularity): n={n}, k={k}"
                ),
            });
        }
        validate_output_len(c_dev.as_raw().len(), m, n)?;
        if m == 0 || n == 0 {
            return streamk_plan(0, func.num_sms.saturating_mul(func.blocks_per_sm).max(1), 0);
        }

        let num_tiles = persistent_tile_count(TiledPipelineTile::Bm64Bn64, m, n)?;
        let num_k_tiles = if k > 0 {
            (k - 1) / kernels_tiled_pipeline::TP_BK + 1
        } else {
            0
        };
        let grid_capacity = func.num_sms.saturating_mul(func.blocks_per_sm);
        let plan = streamk_plan(num_tiles, grid_capacity, num_k_tiles)?;

        // REQ-8・fail-closed: `compile_tiled_pipeline_streamk_variant` が
        // 確保した `partials` 容量を、この起動の計画が要求するスロット数×
        // `TP_BM*TP_BN` が超えないことを検査する（`streamk_plan` 内の
        // `3*grid_capacity` 上限検査に対する、実際のバッファ長との突合。
        // 二重検査だが `compile_*` 時点の `grid_capacity` とこの起動の
        // `grid_capacity` は同一ハンドルのため通常は一致する——不一致が
        // あるとすれば型的に到達不能なバグのため、ここでも fail-closed に
        // 拒否する）。
        let required_slots = u64::from(plan.remainder_tiles) * u64::from(plan.max_contributors);
        let required_elems = required_slots
            .checked_mul(u64::from(kernels_tiled_pipeline::TP_BM))
            .and_then(|v| v.checked_mul(u64::from(kernels_tiled_pipeline::TP_BN)))
            .ok_or_else(|| CudaError::InvalidShape {
                detail: "launch_tiled_pipeline_streamk_f32: required partials element count \
                      overflows u64"
                    .to_string(),
            })?;
        if required_elems > func.partials.len() as u64 {
            return Err(CudaError::InvalidShape {
                detail: format!(
                    "launch_tiled_pipeline_streamk_f32: plan requires {required_elems} partials \
                 elements but the compiled handle only reserved {} \
                 (m={m}, n={n}, k={k})",
                    func.partials.len()
                ),
            });
        }

        let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);
        let full_tiles_i = plan.full_tiles as i32;
        let total_units_i = plan.total_units as i32;
        let q_i = plan.q as i32;
        let max_contributors_i = plan.max_contributors as i32;
        let remainder_tiles_i = plan.remainder_tiles as i32;
        // REQ-8: カーネル側の手動境界チェック（`TP_SK_TILE_CORE` の部分和
        // 書き込み・`TP_SK_FIXUP_KERNEL` の部分和読み取り）が参照する
        // `partials` バッファの実際の要素数。上記のホスト側 fail-closed
        // 検査（`required_elems > func.partials.len()`）とは独立の防御線
        // として、カーネル自身にも容量を渡し `slot * (TP_BM*TP_BN) +
        // local` を都度この値と突き合わせる（性能下限・最適化を理由に
        // 手動境界チェックを省略しない。`.claude/rules/coding-rust.md`）。
        let partials_capacity_i = u32_from_u64_bounded(
            func.partials.len() as u64,
            "launch_tiled_pipeline_streamk_f32 partials_capacity",
        )? as i32;

        // codex-review P0 指摘対応（PR #1390 是正）: `Self::with_driver_call`
        // 参照。ストリーム順序でのゼロ化（メソッドコメント「起動前に」
        // 参照）・SK 本体カーネル起動・fixup カーネル起動を単一の排他
        // 区間へまとめる（`launch_tiled_pipeline_persistent_f32` と同じ
        // 設計判断）。`partials` は memset しない（メソッドコメント参照）。
        self.with_driver_call(|| {
            self.stream.memset_zeros(&mut func.unit_counter)?;

            let sk_cfg = LaunchConfig {
                grid_dim: (plan.grid_blocks, 1, 1),
                block_dim: (kernels_tiled_pipeline::TP_BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: `launch_tiled_pipeline_persistent_f32` と同一の根拠。
            // カーネル引数（a_dev/b_dev/c_dev・m_i/n_i/k_i・unit_counter・
            // partials・full_tiles_i/total_units_i/q_i/max_contributors_i/
            // remainder_tiles_i/partials_capacity_i）は上記で検証済みの
            // m/n/k・plan と 1:1 対応し、カーネル内の手動境界チェック
            // （cp.async src_size ゼロ充填・エピローグ guarded store・
            // partials_capacity_i との突き合わせ。`TP_SK_TILE_CORE`）と合わせて
            // OOB 読み書きが起きない根拠とする。単位取得ループの `break` 判定は
            // unsigned 比較のため、余分に起動された CTA も範囲外単位へは到達
            // しない。部分和スロットは `streamk_plan`／起動前検査（上記）で
            // `partials` 容量内であることを確認済みだが、`partials_capacity_i`
            // （`func.partials.len()`）をカーネルへも渡し、性能下限・最適化を
            // 理由に手動境界チェックを省略しない（`.claude/rules/coding-rust.md`）。
            unsafe {
                self.stream
                    .launch_builder(&func.sk_func)
                    .arg(a_dev.as_raw())
                    .arg(b_dev.as_raw())
                    .arg(c_dev.as_raw_mut())
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&k_i)
                    .arg(&mut func.unit_counter)
                    .arg(&mut func.partials)
                    .arg(&full_tiles_i)
                    .arg(&total_units_i)
                    .arg(&q_i)
                    .arg(&max_contributors_i)
                    .arg(&remainder_tiles_i)
                    .arg(&partials_capacity_i)
                    .launch(sk_cfg)?;
            }

            if plan.is_active() {
                let fixup_cfg = LaunchConfig {
                    grid_dim: (
                        plan.remainder_tiles,
                        (kernels_tiled_pipeline::TP_BM * kernels_tiled_pipeline::TP_BN)
                            .div_ceil(kernels_tiled_pipeline::TP_SK_FIXUP_BLOCK_THREADS),
                        1,
                    ),
                    block_dim: (kernels_tiled_pipeline::TP_SK_FIXUP_BLOCK_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                };
                // SAFETY: fixup カーネルは `partials`（読み取りのみ。上記起動が
                // 同一ストリームで先に完了させる契約）と `c_dev`（残タイル領域
                // のみへの書き込み。SK 本体カーネルが書く full タイル領域とは
                // 互いに素）を引数に取る。`r`／`local` の範囲チェック・
                // `contributors` のクランプ・`partials` 読み取り添字と
                // `partials_capacity_i`（`func.partials.len()`）との突き合わせは
                // カーネル側の手動境界チェック（`TP_SK_FIXUP_KERNEL`）が担う。
                unsafe {
                    self.stream
                        .launch_builder(&func.fixup_func)
                        .arg(&func.partials)
                        .arg(c_dev.as_raw_mut())
                        .arg(&m_i)
                        .arg(&n_i)
                        .arg(&k_i)
                        .arg(&full_tiles_i)
                        .arg(&remainder_tiles_i)
                        .arg(&q_i)
                        .arg(&max_contributors_i)
                        .arg(&partials_capacity_i)
                        .launch(fixup_cfg)?;
                }
            }

            // 非同期投入契約（#1013）。完了保証は呼び出し元の次の同期点
            // （`download_f32`／明示 `synchronize`）へ委ねる。
            Ok(())
        })?;
        Ok(plan)
    }

    /// ホストスライス入出力の Stream-K 版 pipeline カーネル実行
    /// （[`CudaGemm::run_tiled_pipeline_f32`] の Stream-K 版。イシュー
    /// #1358）。[`CudaGemm::upload_f32`]・[`CudaGemm::alloc_output_f32`]・
    /// [`CudaGemm::launch_tiled_pipeline_streamk_f32`]・`crate::memory::readback` を
    /// 組み合わせた便宜 API で、新規 `unsafe` は導入しない。
    ///
    /// ホスト側形状検証・`m == 0 || n == 0`／`k == 0` の no-op 契約は
    /// [`CudaGemm::run_tiled_pipeline_f32`] と同一。
    ///
    /// **公開面ゲート**: [`CudaGemm::launch_tiled_pipeline_streamk_f32`] と同じ
    /// `internal-diagnostics` feature（既定 off）でゲートする。
    #[cfg(feature = "internal-diagnostics")]
    pub fn run_tiled_pipeline_streamk_f32(
        &self,
        func: &mut StreamKTiledPipelineFunction,
        a: &[f32],
        b: &[f32],
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(Vec<f32>, StreamKPlan), CudaError> {
        validate_gemm_dims(a.len(), b.len(), m, n, k)?;
        validate_tiled_pipeline_k_bound(k)?;
        if !tiled_pipeline_alignment_ok(n, k) {
            return Err(CudaError::InvalidShape {
                detail: format!(
                    "streamk tiled pipeline kernel requires n % 4 == 0 && k % 4 == 0 (cp.async \
                 16-byte transfer granularity): n={n}, k={k}"
                ),
            });
        }
        if m == 0 || n == 0 {
            let plan = streamk_plan(0, func.num_sms.saturating_mul(func.blocks_per_sm).max(1), 0)?;
            return Ok((Vec::new(), plan));
        }
        if k == 0 {
            let plan = streamk_plan(
                persistent_tile_count(TiledPipelineTile::Bm64Bn64, m, n)?,
                func.num_sms.saturating_mul(func.blocks_per_sm).max(1),
                0,
            )?;
            return Ok((vec![0.0f32; (m as usize) * (n as usize)], plan));
        }

        let (a_dev, b_dev) = self.upload_f32(a, b)?;
        let mut c_dev = self.alloc_output_f32(m, n)?;
        let plan =
            self.launch_tiled_pipeline_streamk_f32(func, &a_dev, &b_dev, &mut c_dev, m, n, k)?;
        // codex-review P0 指摘対応（PR #1390 是正）: `Self::with_driver_call`
        // 参照（`upload_f32`／`launch_tiled_pipeline_streamk_f32` は
        // それぞれ内部で既に排他区間へ参加済み。本行の readback も同様に
        // 参加させる）。
        let c = self.with_driver_call(|| crate::memory::readback(&self.stream, c_dev.as_raw()))?;
        Ok((c, plan))
    }

    /// GEMM epilogue（bias 加算・activation）を融合した tiled GEMM を実行
    /// する。`act(A @ B + bias)`（イシュー #599・TASK-12.1f）。
    ///
    /// `bias` は `Some` の場合 `n` 要素の 1 次元スライス（`B` の列数への
    /// 行方向複製）でなければならない（それ以外の shape・ブロードキャスト
    /// はサポートしない。`ops.rs::CudaBackendOps::gemm_bias_act` が
    /// `bias.shape() == [n]` の場合にのみ本関数へ委譲する契約。呼び出し元
    /// ドキュメント参照）。`act_relu` が `true` なら epilogue で
    /// `max(v, 0)` を追加適用する。
    ///
    /// ホスト側形状検証は [`Self::run_tiled_f32`] と同一
    /// （`validate_gemm_dims`・`validate_tiled_k_bound`）に加え、
    /// カーネル本体へ触れる前に `bias` の長さが `n` と一致することを検証
    /// する（CPU 参照実装 `gemm_blis_bias_act_parallel` の
    /// `GemmError::BiasLenMismatch` と同じ「カーネル本体アクセス前に検証」
    /// の順序契約。REQ-8・OWASP A03）。
    ///
    /// **`m == 0 || n == 0`**: `Self::run_f32_kernel` と同じ理由（no-op
    /// 形状）で空の結果を返す。**`k == 0`**: `run_f32_kernel`／
    /// `run_tiled_f32` は「K 方向の累積対象が存在しない = C は全 0」という
    /// GEMM の数学的定義どおり無条件で全 0 を返すが、CPU 参照実装
    /// （`gemm_blis_bias_act_parallel`）は `k == 0` でも epilogue（bias 加算・
    /// activation）を適用する契約であるため、本関数はその契約に合わせ
    /// `acc == 0` に対する epilogue をホスト側で直接計算する（GPU 起動を
    /// 回避しつつ CPU と同一の意味論を保つ。0 バイトデバイス確保を一部
    /// CUDA driver が拒否しうる問題〈`run_f32_kernel` の該当コメント参照〉
    /// も同時に回避する）。
    ///
    /// `gemm::BIAS_ACT_FUSED_LAUNCH_COUNT`
    /// は実際に GPU カーネルが起動した場合（`m/n > 0` かつ `k > 0`）にのみ
    /// 増加する（上記フィールドのドキュメンテーションコメント参照）。
    #[allow(clippy::too_many_arguments)]
    pub fn run_tiled_bias_act_f32(
        &self,
        a: &[f32],
        b: &[f32],
        bias: Option<&[f32]>,
        act_relu: bool,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<Vec<f32>, CudaError> {
        validate_gemm_dims(a.len(), b.len(), m, n, k)?;
        validate_tiled_k_bound(k)?;
        if let Some(bias) = bias
            && bias.len() != n as usize
        {
            return Err(CudaError::InvalidElementwiseShape {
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
            // 実装と同じく epilogue はホスト側で直接適用し、GPU 起動は
            // 行わない（BIAS_ACT_FUSED_LAUNCH_COUNT は増加させない）。
            let mut out = vec![0.0f32; (m as usize) * (n as usize)];
            if let Some(bias) = bias {
                for row in out.chunks_mut(n as usize) {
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

        BIAS_ACT_FUSED_LAUNCH_COUNT.with(|c| c.set(c.get() + 1));

        // codex-review P0 指摘対応（PR #1390 是正）: `Self::with_driver_call`
        // 参照（`run_f32_kernel` と同じくデバイスバッファの確保・起動・
        // 解放を丸ごと排他区間に収める）。
        self.with_driver_call(|| {
            let a_dev = self.upload_h2d_new(a)?;
            let b_dev = self.upload_h2d_new(b)?;
            // `bias` が `None` の場合はダミーの 1 要素バッファを渡す（null
            // ポインタをカーネル引数へ渡す経路を作らない。`has_bias == 0` の
            // ガードによりカーネル側は実際にはこのバッファを参照しない。
            // `kernels::TILED_BIAS_ACT_F32` ドキュメンテーションコメント参照）。
            let (bias_dev, has_bias): (CudaSlice<f32>, i32) = match bias {
                Some(bias) => (self.upload_h2d_new(bias)?, 1),
                None => (self.stream.alloc_zeros::<f32>(1)?, 0),
            };
            // イシュー #1020: `run_f32_kernel` と同じ理由（epilogue も
            // `row < m && col < n` ガード内で全 `m*n` 要素を必ず埋める。
            // `kernels::TILED_BIAS_ACT_F32` 参照）でプール経由 `alloc_uninit_f32`
            // を使う。
            let mut c_dev = self
                .allocator
                .alloc_uninit_f32((m as usize) * (n as usize))?;

            let cfg = tiled_f32_launch_config(m, n);
            let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);
            let act_i: i32 = if act_relu { 1 } else { 0 };

            // SAFETY: run_f32_kernel と同一の根拠（該当コメント参照）。
            // 追加引数（bias_dev・has_bias・act_i）は上記で検証済みの `n`／
            // `bias` の有無と 1:1 対応し、カーネル内 epilogue は書き込み
            // ガード（`row < m && col < n`）の内側でのみ `bias[col]` を
            // 参照するため OOB は発生しない（REQ-8）。
            unsafe {
                self.stream
                    .launch_builder(&self.tiled_bias_act_f32)
                    .arg(&a_dev)
                    .arg(&b_dev)
                    .arg(&bias_dev)
                    .arg(&mut c_dev.as_view_mut())
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&k_i)
                    .arg(&has_bias)
                    .arg(&act_i)
                    .launch(cfg)?;
            }
            // 同期点は readback ヘルパーへ集約（#1013）。プール割当ハンドル
            // （`PooledCudaHandle`。イシュー #1020）は `DevicePtr` を直接実装しない
            // ため、論理長ビュー（`as_view()`）を渡す。
            let c_host = crate::memory::readback(&self.stream, &c_dev.as_view())?;
            Ok(c_host)
        })
    }

    /// WMMA（Tensor Core）を用いた TF32 GEMM を実行する。C = A @ B（`m x k` @
    /// `k x n`）、入出力は f32（内部で TF32 に丸めて Tensor Core へ投入する。
    /// `kernels::WMMA_TF32_F32` 参照）。
    ///
    /// ホスト側形状検証は naive/tiled 版と同じ `validate_gemm_dims` に加え、
    /// WMMA カーネル固有のタイルインデックス算術を保護する
    /// `validate_wmma_tf32_k_bound` を経由する（`validate_tiled_k_bound`
    /// と同じ考え方だが `kernels::WMMA_TF32_K_TILE`（8）基準で独立して検証する）。
    /// TASK-11.1c（#62）・REQ-11。
    ///
    /// `CudaGemm::new` 時点で WMMA(TF32) カーネルのコンパイル・ロードが
    /// 失敗していた場合（`Self::wmma_tf32` フィールド参照）は
    /// `CudaError::WmmaUnavailable` を返す。この場合でも naive/tiled 版の
    /// `run_naive_*`／`run_tiled_*` は道連れにならず引き続き使用できる
    /// （レビュー指摘 #62）。
    ///
    /// **TASK-11.1d（#63）フォールバック方針**: 共有メモリ・タイル最適化版
    /// （`Self::wmma_tf32_opt`）が `new` 時点でコンパイル・ロードに成功
    /// していれば、そちらを優先的に使用する（#63 の受け入れ条件「tiled
    /// 実装を上回る実測」を満たす経路）。opt 版が `None`（コンパイル失敗
    /// または未対応環境）の場合は基本版（`Self::wmma_tf32`）へ自動
    /// フォールバックし、公開シグネチャ・呼び出し側の挙動は変えない
    /// （REQ-11 は明示切替 API を提供しない方針。`kernels_wmma_opt.rs`
    /// 冒頭ドキュメントコメント「公開 API への影響」参照）。
    /// 共有メモリ・タイル最適化版 WMMA(TF32) カーネル（`Self::wmma_tf32_opt`）
    /// が `new` 時点でコンパイル・ロードに成功しているかを返す（TASK-11.1d・
    /// #63。PR #256 レビュー指摘: chatgpt-codex-connector「Require the
    /// optimized kernel in the optimized benchmark」対応）。
    ///
    /// `run_wmma_tf32` は opt カーネルが `None` の場合に基本版
    /// （`Self::wmma_tf32`）へ自動フォールバックする（公開 API の挙動は
    /// 変えない設計判断。上記ドキュメンテーションコメント参照）ため、
    /// `run_wmma_tf32` の戻り値の成否だけでは opt カーネルが実際に実行
    /// されたかを判定できない。opt カーネル固有の性能・タイル境界を検証
    /// する受け入れテスト（`tests/gemm_wmma_tf32_opt.rs`）はこの関数で
    /// 事前に可用性を確認し、フォールバックが起きていないことを保証した
    /// うえで計測・検証する。
    /// 基本版 WMMA(TF32) カーネル（`wmma_tf32` フィールド。非公開）が
    /// `new` 時点でコンパイル・ロードに成功しているかを返す（イシュー #1024）。
    /// [`Self::wmma_tf32_opt_available`]・[`Self::wmma_tf32_staged_available`]
    /// と同型の可用性 getter（`run_wmma_tf32` の内部フォールバック先を
    /// 強制実行する API ではなく、単に `new` 時点の成否を読み取るだけの
    /// もので REQ-11「明示切替 API を提供しない」方針に抵触しない）。
    /// module_cache／NVRTC ディスクキャッシュ結線の診断テスト
    /// （`module_cache_wiring_tests.rs`）が、基本版が NVRTC に拒否される
    /// 環境（naive/tiled はビルドできるが TF32 WMMA は未対応の CUDA
    /// デバイス）で `kernel_specs` の必須件数を過大に見積もらないよう
    /// 実際にコンパイルへ成功した件数を算出するために使う。
    ///
    /// `module_cache_wiring_tests.rs` は同一クレート内の `#[cfg(test)]`
    /// モジュール（`crate::CudaGemm` へ直接アクセス。統合テスト
    /// クレートではない）からのみ呼ばれる内部診断用アクセサのため
    /// `pub(crate)` に限定する（PR #1060 codex-review P1 指摘対応:
    /// 安定した公開 API 面〈`wmma_tf32_opt_available`・
    /// `wmma_tf32_staged_available` 等〉と異なり `tests/`・`examples/`
    /// から参照されない内部表現であり、`pub fn` として公開 API へ
    /// 露出させない）。
    ///
    /// 非 test ビルドでは呼び出し元が存在しないため `#[cfg(test)]` を
    /// 付与し `dead_code` lint（`-D warnings`）を回避する。
    #[cfg(test)]
    pub(crate) fn wmma_tf32_available(&self) -> bool {
        self.wmma_tf32.is_some()
    }

    /// [`Self::wmma_tf32_available`] が `false` の場合の失敗理由
    /// （[`Self::wmma_tf32_opt_unavailable_reason`] と同じ理由）。
    /// [`Self::wmma_tf32_available`] と同じ理由で `pub(crate)` かつ
    /// `#[cfg(test)]` に限定する（PR #1060 codex-review P1 指摘対応）。
    #[cfg(test)]
    pub(crate) fn wmma_tf32_unavailable_reason(&self) -> Option<&str> {
        self.wmma_tf32_error.as_deref()
    }

    pub fn wmma_tf32_opt_available(&self) -> bool {
        self.wmma_tf32_opt.is_some()
    }

    /// [`Self::wmma_tf32_opt_available`] が `false` の場合の失敗理由
    /// （`Self::wmma_tf32_opt_error` の公開読み取り口）。opt カーネルが
    /// 利用可能な場合は `None` を返す。テストが「opt カーネルが使用不能
    /// だった具体的な理由」をパニックメッセージへ含められるようにする。
    pub fn wmma_tf32_opt_unavailable_reason(&self) -> Option<&str> {
        self.wmma_tf32_opt_error.as_deref()
    }

    /// TF32 opt-staged カーネル（イシュー #500）が `CudaGemm::new` 時点で
    /// コンパイル・ロードに成功しているかを返す（[`Self::wmma_tf32_opt_available`]
    /// と同じ理由。`run_wmma_tf32` は staged カーネルが利用可能かつ
    /// cp.async 16 バイト整列条件を満たす形状でのみ staged 経路を選ぶため、
    /// 戻り値の成否だけでは staged 経路が実際に実行されたかを判定
    /// できない。`tests/gemm_wmma_tf32_staged.rs` はこの関数で可用性を
    /// 確認したうえで計測・検証する）。
    pub fn wmma_tf32_staged_available(&self) -> bool {
        self.wmma_tf32_staged.is_some()
    }

    /// [`Self::wmma_tf32_staged_available`] が `false` の場合の失敗理由
    /// （[`Self::wmma_tf32_opt_unavailable_reason`] と同じ理由）。
    pub fn wmma_tf32_staged_unavailable_reason(&self) -> Option<&str> {
        self.wmma_tf32_staged_error.as_deref()
    }

    /// 指定した `(n, k)` の形状で `run_wmma_tf32` が実際に WMMA 経路
    /// （staged または opt のいずれか）を選び、basic へフォールバック
    /// しないことを判定する（PR #678 codex-review Medium 指摘対応
    /// 「Weak routed-path availability gate」）。
    ///
    /// [`Self::wmma_tf32_staged_available`] と [`Self::wmma_tf32_opt_available`]
    /// を `||` で束ねただけのゲートは形状非依存であり、staged が利用可能
    /// でも整列非対応形状（`wmma_tf32_staged_alignment_ok` が `false` を
    /// 返す形状。例: 63×65×33・1×1×1）では staged 経路を選ばない。opt が
    /// 未対応な環境ではその形状だけ静かに basic へフォールバックし、
    /// 「WMMA 経路の parity を検証している」というテストの意図を裏切って
    /// も検査は素通りしてしまう。本関数は `run_wmma_tf32` の 3 段選択
    /// ロジック（`wmma_tf32_staged_alignment_ok` を含む）を形状ごとに
    /// 再現し、その形状で実際に WMMA 経路が選ばれるかを判定する。
    pub fn wmma_tf32_routed_path_available(&self, n: u32, k: u32) -> bool {
        (self.wmma_tf32_staged_available() && wmma_tf32_staged_alignment_ok(n, k))
            || self.wmma_tf32_opt_available()
    }

    /// 指定した `(n, k)` の形状で `run_wmma_tf32` が実際に **staged 経路**
    /// を選ぶかを判定する（[`Self::wmma_tf32_routed_path_available`] は
    /// staged／opt いずれかへのルーティングを束ねて判定するのに対し、本
    /// 関数は staged 経路そのものが選ばれたかに限定する）。
    ///
    /// `mma_tf32` vs `wmma_tf32` の A/B 比較（`cuda_floor_bench.rs`
    /// `measure_wmma_tf32` 呼び出し元。イシュー #802・
    /// `docs/perf/cuda-gemm-mma-tf32-ab.md` §5 採否条件）は比較対象を
    /// 明示的に `wmma_tf32`（staged）としているため、staged 以外
    /// （opt／basic）へフォールバックした実測値を staged との A/B 結果と
    /// して扱うと採否判断を誤らせる（codex-review 指摘。PR #826）。呼び
    /// 出し側はこの関数で staged 選択を確認したうえで比率を出力する。
    pub fn wmma_tf32_routed_path_is_staged(&self, n: u32, k: u32) -> bool {
        self.wmma_tf32_staged_available() && wmma_tf32_staged_alignment_ok(n, k)
    }

    /// イシュー #856。`Self::wmma_tf32_staged_swizzle` に適用された
    /// グルーピング幅（`gemm_mma.rs::CudaMmaGemm::swizzle_group_width` と
    /// 同型のアクセサ）。`examples/cuda_floor_bench.rs` の起動時診断が
    /// 現在選択されている値を可観測にするために呼ぶ。
    pub fn wmma_tf32_staged_swizzle_group_width(&self) -> Option<u32> {
        self.wmma_tf32_staged_swizzle_group_width
    }

    /// [`new`](Self::new) が `wmma_tf32_staged`（base）のコンパイルに成功し
    /// SM 数実測にも成功した（＝ swizzle 変種を試みた）にもかかわらず、
    /// ソース生成・NVRTC コンパイルに失敗し swizzle 変種を保持できなかった
    /// 場合の理由文字列（`gemm_mma.rs::CudaMmaGemm::swizzle_unavailable_reason`
    /// と同型）。swizzle 変種を保持している場合・base 自体が使用不能・
    /// SM 数が取得できず試みなかった場合は `None`。
    pub fn wmma_tf32_staged_swizzle_unavailable_reason(&self) -> Option<&str> {
        self.wmma_tf32_staged_swizzle_error.as_deref()
    }

    /// `run_wmma_tf32`/`launch_wmma_tf32` が形状 `(m, n, k)` に対して実際に
    /// staged swizzle 変種を起動するかを返す（`gemm_mma.rs::CudaMmaGemm::
    /// swizzle_applies` と同型。イシュー #856）。
    pub fn wmma_tf32_staged_swizzle_applies(&self, m: u32, n: u32, k: u32) -> bool {
        self.should_launch_wmma_tf32_staged_swizzle(m, n, k)
    }

    /// raw 次元 `(m, n)` と `k` から、staged 経路が選ばれた場合に起動すべき
    /// カーネルが swizzle 変種か base かを判定する共通ロジック
    /// （[`Self::wmma_tf32_staged_swizzle_applies`] と `run_wmma_tf32`／
    /// `launch_wmma_tf32` の staged 分岐の両方が参照する単一の真実源。
    /// `gemm_mma.rs::CudaMmaGemm::should_launch_swizzle_kernel` と同型）。
    ///
    /// `wmma_tf32_staged_swizzle` が `Some`（[`new`](Self::new) が SM 数
    /// 実測に成功しサイズ条件付き変種を保持している）場合は `(m, n)` から
    /// ブロックタイル数（`wmma_tf32_staged_launch_config` の grid 次元と
    /// 同じ `WMMA_TF32_STAGED_BLOCK_M`/`_N` 単位の `div_ceil`）を導出し
    /// [`crate::swizzle::should_apply_swizzle`] で判定する。`None`
    /// （SM 数未取得・変種コンパイル失敗）の場合は常に `false`（base
    /// フォールバック。強制適用の診断入口は
    /// [`new_with_tf32_staged_swizzle`](Self::new_with_tf32_staged_swizzle)
    /// が別途担う——同関数は `wmma_tf32_staged` スロット自体を変種へ
    /// 差し替えるため、この判定関数を経由せず常に変種を起動する）。
    fn should_launch_wmma_tf32_staged_swizzle(&self, m: u32, n: u32, k: u32) -> bool {
        match &self.wmma_tf32_staged_swizzle {
            Some(_) => {
                let num_m_blocks = m.div_ceil(kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_M);
                let num_n_blocks = n.div_ceil(kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_N);
                crate::swizzle::should_apply_swizzle(m, n, num_m_blocks, num_n_blocks, k)
            }
            // `wmma_tf32_staged_swizzle` が `None` の場合の意味は 2 通り
            // ある: (a) `new`（本番既定コンストラクタ）が SM 数を取得
            // できず fail-soft に縮退した場合（`wmma_tf32_staged_swizzle_
            // group_width` も `None`）、(b)
            // [`new_with_tf32_staged_swizzle`](Self::new_with_tf32_staged_swizzle)
            // 経由（強制適用の診断入口。`wmma_tf32_staged` スロット自体を
            // 変種へ差し替え済みのため `wmma_tf32_staged_swizzle` は使わず
            // `wmma_tf32_staged_swizzle_group_width` のみを `Some` にする。
            // `gemm_mma.rs::CudaMmaGemm::new_with_swizzle` と同型）。
            // (a) は常に false（base フォールバック）、(b) は形状に関わらず
            // 常に true（`func` 自体が既に強制変種のため `unwrap_or(func)`
            // で自然に選択される）で区別する。
            None => self.wmma_tf32_staged_swizzle_group_width.is_some(),
        }
    }

    pub fn run_wmma_tf32(
        &self,
        a: &[f32],
        b: &[f32],
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<Vec<f32>, CudaError> {
        // イシュー #500: 3 段選択。staged（cp.async 多段パイプライン・
        // fragment 先読み。cp.async 16 バイト整列条件 `n%4==0 && k%4==0`
        // を満たす形状限定）→ opt（既存 `__syncthreads()` ベース。整列
        // 非対応形状のフォールバック先）→ basic の順。整列非対応形状
        // （63×65×33 等）は従来どおり opt カーネルが処理するため、
        // 既存 `#[ignore]` テストの parity 特性は非後退（本ファイル
        // `wmma_tf32_staged_alignment_ok` ドキュメンテーションコメント
        // 参照）。
        if let Some(func) = self.wmma_tf32_staged.as_ref()
            && wmma_tf32_staged_alignment_ok(n, k)
        {
            validate_gemm_dims(a.len(), b.len(), m, n, k)?;
            validate_wmma_tf32_staged_k_bound(k)?;
            // イシュー #856: staged 経路が選ばれた形状について、さらに
            // サイズ条件付き swizzle 変種（`wmma_tf32_staged_swizzle`）を
            // 起動すべきかを判定する（`gemm_mma.rs::CudaMmaGemm::launch_f16`
            // の `should_launch_swizzle_kernel` 分岐と同型）。判定 false
            // または変種未保持の場合は base（`func`）へフォールバックする。
            let kernel = if self.should_launch_wmma_tf32_staged_swizzle(m, n, k) {
                self.wmma_tf32_staged_swizzle.as_ref().unwrap_or(func)
            } else {
                func
            };
            return self.run_wmma_tf32_staged_kernel(kernel, a, b, m, n, k);
        }

        if let Some(func) = self.wmma_tf32_opt.as_ref() {
            validate_gemm_dims(a.len(), b.len(), m, n, k)?;
            validate_wmma_tf32_opt_k_bound(k)?;
            return self.run_wmma_tf32_opt_kernel(func, a, b, m, n, k);
        }

        let func = self
            .wmma_tf32
            .as_ref()
            .ok_or_else(|| CudaError::WmmaUnavailable {
                // opt/基本の両方が使用不能な場合、両方の失敗理由を connect
                // して返す（`wmma_tf32_opt_error` は opt 版が使用不能な場合
                // のみ意味を持つ detail であり、opt 版が `Some` の場合は
                // この分岐に到達しないためここでのみ参照される）。
                detail: match (&self.wmma_tf32_error, &self.wmma_tf32_opt_error) {
                    (Some(basic), Some(opt)) => {
                        format!("opt kernel unavailable: {opt}; basic kernel unavailable: {basic}")
                    }
                    (Some(basic), None) => basic.clone(),
                    (None, _) => "WMMA(TF32) kernel unavailable for an unknown reason".to_string(),
                },
            })?;
        validate_gemm_dims(a.len(), b.len(), m, n, k)?;
        validate_wmma_tf32_k_bound(k)?;
        self.run_wmma_f32_kernel(func, a, b, m, n, k)
    }

    /// WMMA TF32 カーネル専用の起動手続き。[`Self::run_f32_kernel`] と
    /// 転送・同期・回収の構造は同一だが、グリッド計算に
    /// [`wmma_tf32_launch_config`]（ブロックタイル 32×32 基準）を使う点が
    /// 異なる（`WMMA_TF32_BLOCK_DIM` は 4 warp を束ねた 128 スレッドの
    /// 1 次元ブロックであり、`launch_config` が前提とする「ブロック次元＝
    /// タイル一辺」の対応が成立しないため。上記 `wmma_tf32_launch_config`
    /// ドキュメンテーションコメント参照）。
    fn run_wmma_f32_kernel(
        &self,
        func: &CudaFunction,
        a: &[f32],
        b: &[f32],
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<Vec<f32>, CudaError> {
        // run_f32_kernel と同一の根拠（下記コメント参照。Cursor Bugbot 指摘
        // PR #240／#244）。
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }
        if k == 0 {
            return Ok(vec![0.0f32; (m as usize) * (n as usize)]);
        }

        // codex-review P0 指摘対応（PR #1390 是正）: `Self::with_driver_call`
        // 参照。
        self.with_driver_call(|| {
            let a_dev = self.upload_h2d_new(a)?;
            let b_dev = self.upload_h2d_new(b)?;
            let mut c_dev = self
                .stream
                .alloc_zeros::<f32>((m as usize) * (n as usize))?;

            let cfg = wmma_tf32_launch_config(m, n);
            let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

            // SAFETY: run_f32_kernel と同一の根拠。カーネル引数
            // （a_dev/b_dev/c_dev・m_i/n_i/k_i）はホスト側検証
            // （validate_gemm_dims・validate_wmma_tf32_k_bound）済みの m/n/k から
            // 導出しており、カーネル内の手動境界チェック（guarded load・
            // エピローグ store のガード付きコピー。kernels.rs の
            // WMMA_TF32_F32 ドキュメンテーションコメント参照、REQ-8）と
            // 合わせて OOB 読み書きが起きない根拠とする。
            unsafe {
                self.stream
                    .launch_builder(func)
                    .arg(&a_dev)
                    .arg(&b_dev)
                    .arg(&mut c_dev)
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&k_i)
                    .launch(cfg)?;
            }
            // 同期点は readback ヘルパーへ集約（#1013）。
            crate::memory::readback(&self.stream, &c_dev)
        })
    }

    /// WMMA TF32 opt カーネル専用の起動手続き（TASK-11.1d・#63）。
    /// [`Self::run_wmma_f32_kernel`] と転送・同期・回収の構造は同一だが、
    /// グリッド計算に [`wmma_tf32_opt_launch_config`]（ブロックタイル
    /// 64×64 基準）を使う点が異なる。
    fn run_wmma_tf32_opt_kernel(
        &self,
        func: &CudaFunction,
        a: &[f32],
        b: &[f32],
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<Vec<f32>, CudaError> {
        // run_wmma_f32_kernel と同一の根拠（Cursor Bugbot 指摘 PR #240／#244）。
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }
        if k == 0 {
            return Ok(vec![0.0f32; (m as usize) * (n as usize)]);
        }

        // codex-review P0 指摘対応（PR #1390 是正）: `Self::with_driver_call`
        // 参照。
        self.with_driver_call(|| {
            let a_dev = self.upload_h2d_new(a)?;
            let b_dev = self.upload_h2d_new(b)?;
            let mut c_dev = self
                .stream
                .alloc_zeros::<f32>((m as usize) * (n as usize))?;

            let cfg = wmma_tf32_opt_launch_config(m, n);
            let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

            // SAFETY: run_wmma_f32_kernel と同一の根拠。カーネル引数
            // （a_dev/b_dev/c_dev・m_i/n_i/k_i）はホスト側検証
            // （validate_gemm_dims・validate_wmma_tf32_opt_k_bound）済みの
            // m/n/k から導出しており、opt カーネル内の手動境界チェック
            // （guarded load・エピローグ store のガード付きコピー。
            // kernels_wmma_opt.rs 参照、REQ-8）と合わせて OOB 読み書きが
            // 起きない根拠とする。
            unsafe {
                self.stream
                    .launch_builder(func)
                    .arg(&a_dev)
                    .arg(&b_dev)
                    .arg(&mut c_dev)
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&k_i)
                    .launch(cfg)?;
            }
            // 同期点は readback ヘルパーへ集約（#1013）。
            crate::memory::readback(&self.stream, &c_dev)
        })
    }

    /// WMMA TF32 opt-staged カーネル専用の起動手続き（イシュー #500）。
    /// [`Self::run_wmma_tf32_opt_kernel`] と転送・同期・回収の構造は
    /// 同一だが、グリッド計算に [`wmma_tf32_staged_launch_config`]
    /// （ブロックタイルは既存 opt 版と同じ 64×64）を使う点が異なる。
    fn run_wmma_tf32_staged_kernel(
        &self,
        func: &CudaFunction,
        a: &[f32],
        b: &[f32],
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<Vec<f32>, CudaError> {
        // run_wmma_tf32_opt_kernel と同一の根拠（Cursor Bugbot 指摘 PR #240／#244）。
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }
        if k == 0 {
            return Ok(vec![0.0f32; (m as usize) * (n as usize)]);
        }

        // codex-review P0 指摘対応（PR #1390 是正）: `Self::with_driver_call`
        // 参照。
        self.with_driver_call(|| {
            let a_dev = self.upload_h2d_new(a)?;
            let b_dev = self.upload_h2d_new(b)?;
            let mut c_dev = self
                .stream
                .alloc_zeros::<f32>((m as usize) * (n as usize))?;

            let cfg = wmma_tf32_staged_launch_config(m, n);
            let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

            // SAFETY: run_wmma_tf32_opt_kernel と同一の根拠。カーネル引数
            // （a_dev/b_dev/c_dev・m_i/n_i/k_i）はホスト側検証
            // （validate_gemm_dims・validate_wmma_tf32_staged_k_bound）済みの
            // m/n/k から導出しており、staged カーネル内の手動境界チェック
            // （cp.async src-size ゼロ充填・エピローグ store のガード付き
            // コピー。kernels_wmma_opt.rs::WMMA_TF32_F32_STAGED_BODY 参照、
            // REQ-8）と合わせて OOB 読み書きが起きない根拠とする。
            unsafe {
                self.stream
                    .launch_builder(func)
                    .arg(&a_dev)
                    .arg(&b_dev)
                    .arg(&mut c_dev)
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&k_i)
                    .launch(cfg)?;
            }
            // 同期点は readback ヘルパーへ集約（#1013）。
            crate::memory::readback(&self.stream, &c_dev)
        })
    }

    /// f32 カーネル共通の起動手続き（naive/tiled/tiled pipeline 共通から
    /// 呼ばれる）。
    ///
    /// 呼び出し元がホスト側形状検証（`validate_gemm_dims`／
    /// `validate_tiled_k_bound`）を終えている前提で、`clone_htod` で A・B
    /// を転送し、呼び出し元が構築済みの `cfg`（`LaunchConfig`）でカーネルを
    /// 起動、`synchronize` の後 `clone_dtoh` で C を回収する（PoC-v2-3 の
    /// `run_f32` と同じ構造）。
    ///
    /// **イシュー #1033 Review 指摘対応**: 以前は `block_dim` を受け取り
    /// 内部で `launch_config(m, n, block_dim)`（`block_dim` = 出力タイル
    /// サイズという 1 スレッド = 1 出力要素モデルの契約）を呼んでいたが、
    /// tiled pipeline カーネル（256 スレッド 1 次元ブロックで `TP_BM x
    /// TP_BN`＝64×64 タイルをレジスタブロッキング担当）はこの契約を満た
    /// さず、`run_tiled_pipeline_f32` が `block_dim = (TP_BLOCK_THREADS,
    /// 1, 1) = (256, 1, 1)` を渡すと `grid.x = n.div_ceil(256)` となって
    /// 正しい `n.div_ceil(TP_BN=64)` より過小になり、`n > 256` の形状で C
    /// の広範囲が未計算（未初期化メモリ）のまま返っていた。呼び出し元が
    /// 自身のカーネルの実際のタイル形状に応じた `LaunchConfig` を構築して
    /// 渡す方式へ変更し、`run_tiled_pipeline_f32` は
    /// `launch_tiled_pipeline_f32` と同じ `tiled_pipeline_launch_config`
    /// を使うようにした。naive/tiled は従来どおり `launch_config(m, n,
    /// NAIVE_BLOCK_DIM/TILED_BLOCK_DIM)` を呼び出し元で構築する。
    /// `CudaGemm` の driver 呼び出し（H2D 転送・カーネル起動・D2H
    /// readback・確保・解放）を CUDA Graph capture 排他へ参加させる共通
    /// ヘルパー（`ops.rs::CudaBackendOps::with_driver_call`／
    /// `memory.rs::CudaMemory::with_driver_call` と同じ設計。codex-review
    /// P0 指摘対応・PR #1390 是正）。
    ///
    /// `run_naive_f32`／`run_tiled_f32` 等の公開低レベル API は
    /// `CudaBackendOps` を経由せず crate 外から直接呼び出せるため、
    /// 従来はこれらの呼び出しが `context_cache::begin_driver_call` の
    /// capture 排他検査を一切通らず、共有ストリームへ直接転送・確保・
    /// カーネル起動を発行していた（別スレッドが SGD capture 中でも
    /// 拒否されず、drain・拒否を迂回して一時バッファ等の無関係な操作が
    /// graph に混入しうる欠陥。codex-review 指摘）。本ヘルパーを各公開
    /// エントリの本体先頭で呼ぶことで、直接構築・`ops.rs` 経由いずれの
    /// 呼び出し経路でも同じ排他区間を通るようにする。
    ///
    /// `resource_generations` は空スライス（`self` が保持する `stream`／
    /// `allocator` はホスト `Tensor`／`&[f32]` 引数のみを読み書きし、
    /// 呼び出しを跨いで生存する既存 `DeviceBuffer` を検査対象に持たない
    /// ため。`memory.rs`／`ops.rs` の host-only 演算と同じ扱い）。
    ///
    /// `f` の呼び出しより先に `CallToken` を束縛することで、Rust の drop
    /// 順序（宣言の逆順）により `f` 内部で確保するデバイスバッファ
    /// （`a_dev`／`b_dev`／`c_dev` 等。`run_f32_kernel` 参照）の解放が
    /// 必ずこのトークンの生存区間の内側で起こる（`ops.rs::with_driver_call`
    /// のコメント「解放」節と同じ設計判断）。
    ///
    /// 実体は [`context_cache::with_driver_call`] へ委譲する（codex-review
    /// P0 指摘対応・PR #1390 再々修正で `gemm_wmma.rs`・`gemm_mma.rs`・
    /// `gemm_mma_tf32.rs`・`gemm_mma_tf32x3.rs`・`transpose.rs` の同型
    /// sub-struct とヘルパー実装を共有するために汎化した。挙動は従来の
    /// 直接実装と完全に同一）。
    fn with_driver_call<T>(
        &self,
        f: impl FnOnce() -> Result<T, CudaError>,
    ) -> Result<T, CudaError> {
        // #2109: capture 排他スコープへ入った回数（既定ビルドでは空関数）。
        diag_count_driver_scope();
        context_cache::with_driver_call(self.ordinal, f)
    }

    /// **H2D pinned staging（イシュー #1585）への薄い委譲**。各
    /// `run_*`／`launch_*` 系が `self.stream.clone_htod(data)` を直接
    /// 呼ぶ代わりに使う（`crate::host_staging` モジュール「H2D 用
    /// ステージング」節）。`self.ordinal` の現在世代（`context_cache::
    /// current_generation`）を `self.h2d_staging` キャッシュのキーへ
    /// 渡すことで、`context_cache::invalidate` 後の旧世代 pinned
    /// バッファ誤使用を防ぐ（[`crate::host_staging::H2dStagingCache::
    /// take`] の世代検査参照）。フラグ OFF（既定）・空データの場合は
    /// `host_staging::upload_new` 内で `self.stream.clone_htod(data)`
    /// へそのまま委譲されるため、導入前と経路・出力は bit 同一。
    pub(crate) fn upload_h2d_new(&self, data: &[f32]) -> Result<CudaSlice<f32>, CudaError> {
        host_staging::upload_new(
            &self.stream,
            &self.h2d_staging,
            self.stream.context(),
            context_cache::current_generation(self.ordinal),
            data,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_f32_kernel(
        &self,
        func: &CudaFunction,
        a: &[f32],
        b: &[f32],
        m: u32,
        n: u32,
        k: u32,
        cfg: LaunchConfig,
    ) -> Result<Vec<f32>, CudaError> {
        // Cursor Bugbot 指摘（PR #240）: `validate_gemm_dims` は
        // `backend-cpu::gemm_naive` と同様 m==0／n==0（a/c が空）を no-op
        // として許容するが、その形状のまま `launch_config` を呼ぶと
        // grid_dim の x（n 由来）または y（m 由来）が 0 になり、CUDA
        // ドライバは 0 次元の起動を拒否する。CPU 側の no-op 契約
        // （`backend-cpu/src/gemm.rs` の `n == 0` 早期 return コメント参照）
        // に揃え、カーネル起動自体を行わず空の結果を返す（naive/tiled 共通）。
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }

        // Cursor Bugbot 指摘（PR #244）: `k == 0` の場合 `a`（m*k 要素）・
        // `b`（k*n 要素）は共に空スライスになり、そのまま `clone_htod` を
        // 呼ぶと 0 バイトのデバイスバッファ確保を driver に要求する。一部
        // 環境の CUDA driver は 0 バイト確保を拒否するため（`cudarc` 経由の
        // `cuMemAlloc` は 0 バイトで `CUDA_ERROR_INVALID_VALUE` を返しうる）、
        // カーネル起動自体を回避し `m*n` 要素の全 0 ベクタを返す（K 方向の
        // 累積対象が存在しない = C は全 0 という GEMM の数学的定義どおりの
        // 契約。`tests/gemm_tiled.rs` の `tiled_f32_zero_k_returns_all_zero`
        // 参照）。
        if k == 0 {
            return Ok(vec![0.0f32; (m as usize) * (n as usize)]);
        }

        // codex-review P0 指摘対応（PR #1390 是正）: 以降が実際に driver へ
        // 触れる区間（H2D 転送・確保・カーネル起動・readback）のため
        // `Self::with_driver_call` で capture 排他へ参加させる（本関数
        // doc コメント「共通の起動手続き」参照。`with_driver_call` doc
        // コメント「解放」節のとおり、`_token`〈クロージャの捕獲経由で
        // `f` 実行中ずっと生存〉により a_dev/b_dev/c_dev の解放もこの
        // 排他区間の内側に収まる）。
        self.with_driver_call(|| {
            let a_dev = self.upload_h2d_new(a)?;
            diag_count_h2d(std::mem::size_of_val(a));
            let b_dev = self.upload_h2d_new(b)?;
            diag_count_h2d(std::mem::size_of_val(b));
            // イシュー #1020: 出力バッファはサイズクラス別プール
            // （`crate::pool::CudaAllocator`）経由で確保する（都度
            // `alloc_zeros`／解放していた固定費の削減。#1008 実測が主因の
            // 1 つとして指摘）。naive/tiled いずれのカーネルも `if (row < m
            // && col < n)` の書き込みガード内で全 `m*n` 要素を必ず埋める
            // （`kernels.rs` 参照）ため `alloc_uninit_f32` を使う（前利用
            // データの残留は起動直後に全要素上書きされ露出しない。OWASP A02
            // ではなく `docs/backend-cuda-pool-allocator-decision.md` §「`
            // alloc_uninit` の適用」の確認済みケース）。
            let mut c_dev = self
                .allocator
                .alloc_uninit_f32((m as usize) * (n as usize))?;
            diag_count_pool_alloc();

            let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

            // SAFETY: カーネル引数は a_dev/b_dev/c_dev（それぞれ a.len()/b.len()/
            // (m*n) 要素の確保済みデバイスバッファ）と m_i/n_i/k_i の 5 個・型・
            // 個数がホスト側検証（validate_gemm_dims、tiled はさらに
            // validate_tiled_k_bound）済みの m/n/k と 1:1 対応し、カーネル内の
            // 手動境界チェック（naive: `if (row < m && col < n)`。tiled: タイル
            // ロード時の三項ガード＋書き込み時の同条件。kernels.rs 参照、
            // REQ-8）と合わせて OOB 読み書きが起きない根拠とする。グリッド
            // 次元は `div_ceil` で m/n を包含するよう構築しており
            // （launch_config）、末尾ブロックの余剰スレッドはカーネル内境界
            // チェックで弾かれる。`c_dev.as_view_mut()` は論理長 `m*n` の
            // ビュー（サイズクラス丸めによる余剰容量は含まない）。
            unsafe {
                self.stream
                    .launch_builder(func)
                    .arg(&a_dev)
                    .arg(&b_dev)
                    .arg(&mut c_dev.as_view_mut())
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&k_i)
                    .launch(cfg)?;
            }
            diag_count_kernel_launch();
            // 同期点は readback ヘルパーへ集約（#1013）。プール割当ハンドル
            // （`PooledCudaHandle`。イシュー #1020）は `DevicePtr` を直接実装しない
            // ため、論理長ビュー（`as_view()`）を渡す。
            let c_host = crate::memory::readback(&self.stream, &c_dev.as_view())?;
            Ok(c_host)
        })
    }

    /// VJP 専用 NT/TN 転置入口（イシュー #1214）の内部ヘルパー: `src`
    /// （論理形状 `rows`×`cols` 行優先のデバイス常駐バッファ。転置格納
    /// オペランドの元 storage をそのまま H2D 転送したもの。呼び出し元は
    /// `run_tiled_f32_nt`／`run_tiled_f32_tn`）を GPU 側 smem 転置カーネル
    /// （`transpose_smem_f32`）で転置し、結果（論理形状 `cols`×`rows`
    /// 行優先＝標準 storage）をプール確保した中間バッファへ書き込む。
    ///
    /// 転置先へは既存 NN GEMM カーネル（`select_tiled_f32_kernel` が選ぶ
    /// classic／cp.async パイプライン）をそのまま渡せるため、GEMM カーネル
    /// 側の変更は一切不要（`docs/matmul-vjp-zero-copy-decision.md` §4.3
    /// 「採用: GPU 側 smem 転置 → 既存 NN GEMM カーネル」）。
    ///
    /// # alloc_uninit の適用根拠
    ///
    /// 転置カーネル（`kernels_transpose::transpose_smem_source_f32`）の
    /// epilogue ストアガード `if (out_row < n && out_col < m)`（`n`/`m`
    /// はカーネル引数。呼び出し規約は本関数の `cols`/`rows` に対応）は、
    /// 出力グリッド全体（`rows*cols` 要素）を標準の行列転置としてちょうど
    /// 1 回ずつ書き切る（重複書き込み・欠落のいずれも生じない）。その
    /// ため確保直後の未初期化領域は起動完了までに全要素が上書きされ
    /// 呼び出し元へ露出しない（`docs/backend-cuda-pool-allocator-
    /// decision.md` §「`alloc_uninit` の適用」の確認済みケースに準じる）。
    ///
    /// 呼び出し元は `rows > 0 && cols > 0` を保証する契約（`run_tiled_f32_nt`／
    /// `run_tiled_f32_tn` は `m == 0 || n == 0`／`k == 0` を本関数呼び出し
    /// より前に早期 return する。`run_f32_kernel` と同型の契約）。
    fn transpose_to_pooled(
        &self,
        src: &CudaSlice<f32>,
        rows: u32,
        cols: u32,
    ) -> Result<PooledCudaHandle<f32>, CudaError> {
        validate_transpose_dims(src.len(), rows, cols)?;
        let out_len = (rows as usize) * (cols as usize);
        let mut dst = self.allocator.alloc_uninit_f32(out_len)?;
        validate_transpose_output_len(dst.as_view().len(), cols, rows)?;

        if rows == 0 || cols == 0 {
            // 0 次元グリッドの起動を CUDA driver が拒否するため
            // （`transpose.rs::launch_naive_f32` の `m == 0 || n == 0`
            // 早期 return と同じ理由）。上記契約上は到達しないはずだが、
            // safe な内部ヘルパーとして防御的に no-op で返す。
            return Ok(dst);
        }

        self.launch_transpose_f32_into(
            &CudaArg::Slice(src),
            &mut CudaArgMut::View(dst.as_view_mut()),
            rows,
            cols,
        )?;
        Ok(dst)
    }

    /// 起動先のストリーム（常駐 Conv2d backward〈#4503〉が `CudaReduce` との同一ストリームを起動前に
    /// 確かめるために使う。GEMM と縮約が別ストリームだと実行順が保証されない）。
    pub(crate) fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// smem 転置カーネルが使えるか（常駐チェーンの MultiheadAttention〈#4507〉が、最初の起動より前に
    /// 転置の可否を確かめるために使う。使えなければ [`Self::launch_transpose_f32_into`] と同じ
    /// [`CudaError::TransposeEntryUnavailable`] を返す）。
    pub(crate) fn check_transpose_entry(&self) -> Result<(), CudaError> {
        if self.transpose_smem_f32.is_some() {
            return Ok(());
        }
        Err(CudaError::TransposeEntryUnavailable {
            detail: self.transpose_smem_f32_error.clone().unwrap_or_else(|| {
                "transpose_smem_f32 kernel unavailable for an unknown reason".to_string()
            }),
        })
    }

    /// smem 転置カーネルの起動本体（`rows × cols` の `src` を `cols × rows` の
    /// `dst` へ書く）。プール由来の中間バッファを使う [`Self::transpose_to_pooled`]
    /// （ホスト入力版。呼び出し元が drop 前に同期する）と、永続ワークスペースを
    /// 使うデバイス入力版（[`Self::launch_gemm_dw_device`]・
    /// [`Self::launch_gemm_dinput_device`]。イシュー #3223）の両方がこの関数を
    /// 通る。`unsafe` ブロックは元々 `transpose_to_pooled` にあったものを
    /// 配置非依存の [`CudaArg`]／[`CudaArgMut`] で受けるよう移設しただけで、
    /// 新規の `unsafe` は増やしていない。
    ///
    /// 起動のみで同期しない（非同期投入契約 #1013）。完了保証は呼び出し元の
    /// 次の同期点へ委ねる。`dst` の全要素を書き切るカーネルのため、`dst` の
    /// 初期内容は読まれない（`transpose_to_pooled` の alloc_uninit 根拠参照）。
    ///
    /// 別バッファの根拠（#4563）: カーネルの `__restrict__` が要る「入力と出力が別の確保」は、実行時の
    /// ポインタ比較ではなく静的に保証する（`device_ptr` は multi-stream mode でストリーム待ち・イベント記録を
    /// 伴い「待ちなし」契約を崩すため）。`&`（入力）と `&mut`（出力）の同時借用（借用規則）と、呼び出し元の
    /// 確保方式（新規確保・ワークスペースの別スロット・`with_view_mut_pair` の `split_at_mut`）が根拠で、
    /// 破れる経路は unsafe の `upgrade_device_ptr` だけ。新しい呼び出し元を足すときは別バッファであることを
    /// 確かめる（呼び出し元の表は監査記録 §23）。
    pub(crate) fn launch_transpose_f32_into(
        &self,
        src: &CudaArg<'_>,
        dst: &mut CudaArgMut<'_>,
        rows: u32,
        cols: u32,
    ) -> Result<(), CudaError> {
        validate_transpose_dims(src.len(), rows, cols)?;
        validate_transpose_output_len(dst.len(), cols, rows)?;

        if rows == 0 || cols == 0 {
            // 0 次元グリッドの起動を CUDA driver が拒否するため
            // （`transpose.rs::launch_naive_f32` の `m == 0 || n == 0`
            // 早期 return と同じ理由）。呼び出し元の契約上は到達しないが、
            // safe な内部ヘルパーとして防御的に no-op で返す。
            return Ok(());
        }

        let func = self.transpose_smem_f32.as_ref().ok_or_else(|| {
            CudaError::TransposeEntryUnavailable {
                detail: self.transpose_smem_f32_error.clone().unwrap_or_else(|| {
                    "transpose_smem_f32 kernel unavailable for an unknown reason".to_string()
                }),
            }
        })?;

        let cfg = tiled_launch_config(rows, cols);
        let (m_i, n_i) = (rows as i32, cols as i32);

        // SAFETY: `src`（上記で rows*cols 要素と検証済み）・`dst`（同じく
        // rows*cols 要素と検証済み）はカーネル引数
        // （`const float* src, float* dst, int m, int n`）と型・個数が 1:1
        // 対応し、カーネル内の手動境界チェック（`transpose.rs::launch_f32` と
        // 同一の根拠。REQ-8）と合わせて OOB を防ぐ。`CudaArg`／`CudaArgMut` は
        // 配置ごとの cudarc 型へ委譲するのみ。
        unsafe {
            let mut builder = self.stream.launch_builder(func);
            src.push(&mut builder);
            dst.push(&mut builder);
            builder.arg(&m_i).arg(&n_i).launch(cfg)?;
        }
        // 非同期投入契約（#1013）。完了保証は呼び出し元の次の同期点
        // （`download_*`／`MemoryOps::download`／明示 `synchronize`）へ
        // 委ねる（設計文書 §3〜§4）。
        GEMM_TRANSPOSED_ENTRY_LAUNCH_COUNT.with(|c| c.set(c.get() + 1));
        Ok(())
    }

    /// VJP 専用 NT 転置入口（イシュー #1214）: `matmul_vjp` の d_weight
    /// （`Aᵀ @ g`。CUDA では `b`＝`g` が転置格納ではなく `a`＝`Aᵀ` を渡す
    /// 側が該当）や、より一般に「B が転置格納」なパターンを、`b`（正確
    /// には転置元 storage を表す `bt`。論理形状 `[n,k]` 行優先）を
    /// `Tensor::contiguous()` の再パックコピーを経由せず GPU 側 smem
    /// 転置カーネルで標準 `[k,n]` へ変換してから既存 NN GEMM カーネル
    /// （`select_tiled_f32_kernel`）へ渡す。呼び出し元は `ops.rs::
    /// CudaBackendOps::gemm_fp32_strict_impl`（`dense_transposed_view(b)`
    /// が `Some` を返す場合のみ）。
    ///
    /// ホスト側形状検証は [`Self::run_tiled_f32`] と同一
    /// （`validate_gemm_dims`・`validate_tiled_k_bound`）。`bt` の長さは
    /// `n*k`（`a.len() == m*k` と対で `validate_gemm_dims` が検証する
    /// `b.len() == k*n` と同じ要素数）。
    pub(crate) fn run_tiled_f32_nt(
        &self,
        a: &[f32],
        bt: &[f32],
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<Vec<f32>, CudaError> {
        validate_gemm_dims(a.len(), bt.len(), m, n, k)?;
        validate_tiled_k_bound(k)?;
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }
        if k == 0 {
            return Ok(vec![0.0f32; (m as usize) * (n as usize)]);
        }

        let a_dev = self.upload_h2d_new(a)?;
        let bt_dev = self.upload_h2d_new(bt)?;
        // `bt`（論理形状 [n,k] 行優先）を転置して標準 `b`（[k,n] 行優先）
        // を得る（`Self::transpose_to_pooled` ドキュメンテーションコメント
        // 参照）。
        let b_std = self.transpose_to_pooled(&bt_dev, n, k)?;

        let (func, cfg) = self.select_tiled_f32_kernel(0, m, n, k);
        let mut c_dev = self
            .allocator
            .alloc_uninit_f32((m as usize) * (n as usize))?;
        let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

        // SAFETY: `run_f32_kernel` と同一の根拠。`a_dev`（m*k 要素）・
        // `b_std`（k*n 要素。転置カーネルの出力として上記で構築済み）・
        // `c_dev`（m*n 要素）はホスト側検証（`validate_gemm_dims`・
        // `validate_tiled_k_bound`）済みの m/n/k と 1:1 対応し、GEMM
        // カーネル内の手動境界チェック（REQ-8）と合わせて OOB を防ぐ。
        unsafe {
            self.stream
                .launch_builder(func)
                .arg(&a_dev)
                .arg(&b_std.as_view())
                .arg(&mut c_dev.as_view_mut())
                .arg(&m_i)
                .arg(&n_i)
                .arg(&k_i)
                .launch(cfg)?;
        }
        let c_host = crate::memory::readback(&self.stream, &c_dev.as_view())?;
        Ok(c_host)
    }

    /// VJP 専用 TN 転置入口（イシュー #1214）: [`Self::run_tiled_f32_nt`]
    /// と対称の「A が転置格納」パターン。`at`（転置元 storage。論理形状
    /// `[k,m]` 行優先）を GPU 側 smem 転置カーネルで標準 `[m,k]` へ変換
    /// してから既存 NN GEMM カーネルへ渡す。呼び出し元は `ops.rs::
    /// CudaBackendOps::gemm_fp32_strict_impl`（`dense_transposed_view(a)`
    /// が `Some` を返す場合のみ。`matmul_vjp` の d_input `g @ Bᵀ` が
    /// 該当しうる）。
    pub(crate) fn run_tiled_f32_tn(
        &self,
        at: &[f32],
        b: &[f32],
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<Vec<f32>, CudaError> {
        validate_gemm_dims(at.len(), b.len(), m, n, k)?;
        validate_tiled_k_bound(k)?;
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }
        if k == 0 {
            return Ok(vec![0.0f32; (m as usize) * (n as usize)]);
        }

        let at_dev = self.upload_h2d_new(at)?;
        let b_dev = self.upload_h2d_new(b)?;
        // `at`（論理形状 [k,m] 行優先）を転置して標準 `a`（[m,k] 行優先）
        // を得る。
        let a_std = self.transpose_to_pooled(&at_dev, k, m)?;

        let (func, cfg) = self.select_tiled_f32_kernel(0, m, n, k);
        let mut c_dev = self
            .allocator
            .alloc_uninit_f32((m as usize) * (n as usize))?;
        let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

        // SAFETY: run_tiled_f32_nt と同一の根拠。`a_std`（m*k 要素。転置
        // カーネルの出力として上記で構築済み）・`b_dev`（k*n 要素）・
        // `c_dev`（m*n 要素）はホスト側検証済みの m/n/k と 1:1 対応する。
        unsafe {
            self.stream
                .launch_builder(func)
                .arg(&a_std.as_view())
                .arg(&b_dev)
                .arg(&mut c_dev.as_view_mut())
                .arg(&m_i)
                .arg(&n_i)
                .arg(&k_i)
                .launch(cfg)?;
        }
        let c_host = crate::memory::readback(&self.stream, &c_dev.as_view())?;
        Ok(c_host)
    }

    /// `transpose_smem_f32` フィールドが `Some` かどうか（可用性照会
    /// API。`tiled_pipeline_available` と同型）。`ops.rs` が NT/TN 転置
    /// 入口へ分岐する前に呼ぶことは必須ではない（`run_tiled_f32_nt`／
    /// `run_tiled_f32_tn`／`launch_tiled_f32_resident_nt` 自身が
    /// `CudaError::TransposeEntryUnavailable` を返すため）が、診断・
    /// テストが事前に判定できるよう公開する。
    pub(crate) fn transpose_smem_f32_available(&self) -> bool {
        self.transpose_smem_f32.is_some()
    }

    /// [`Self::run_tiled_f32_nt`] の device-resident 直書き込み版
    /// （イシュー #1559）: 結果をホストへ戻さず、呼び出し元が渡す
    /// `c_dev`（`fandhe_ai_tensor_core::buffer::DeviceBuffer<f32>` の
    /// 指定オフセット部分ビュー。`ops.rs::CudaBackendOps::
    /// gemm_fp32_strict_into_impl` が `CudaStorage::view_mut` 経由で
    /// 構築する）へ直接書き込む。`ops.rs::CudaBackendOps::
    /// gemm_fp32_strict_impl`（ホスト戻り値経路）とは異なり、`a`／`bt`
    /// は常に「呼び出しごとに新規 `clone_htod` した全体バッファ」で
    /// あるため（`DeviceParamStore` 常駐の a 側連結バッファを直接渡す
    /// 呼び出し元は本イシュー時点で存在しない）、`select_tiled_f32_kernel`
    /// の `a_offset` 引数には常に `0` を渡す
    /// （`launch_tiled_f32_resident_nt`〈非 0 `a_offset` をとりうる〉との
    /// 違い）。
    ///
    /// # 設計判断 A（`transpose_to_pooled` 中間バッファの寿命・同期方針）
    ///
    /// `transpose_to_pooled` が返す `PooledCudaHandle<f32>`（`b_std`）は
    /// `Drop` 時に**即座に**プールへ返却される（`pool.rs::
    /// PooledCudaHandle::Drop` はストリーム順序保証を持たない、純粋な
    /// Rust 側の可変長プール操作）。`launch_tiled_f32_resident_nt` は
    /// 戻り値として `b_std` を呼び出し元へ返し「次の同期点まで保持する」
    /// 契約でこの問題を回避しているが、本メソッドの戻り値は
    /// `Result<(), CudaError>` のみで自然な「次の同期点」を持たない。
    /// そのため本メソッド内で GEMM 起動直後に `self.stream.synchronize()`
    /// を呼んでから `b_std` を drop させる（関数末尾のスコープ終了で
    /// 自然に drop）。呼び出しごとに 1 回の同期を追加するコストは、
    /// 旧経路（`readback`〈D2H・sync〉+ ホスト `Vec`/`Tensor` 構築 +
    /// `upload_into`〈H2D・sync〉＝ m*n 要素データ転送 2 回 + sync 2 回）
    /// と比較し、データ転送ゼロで sync 1 回のみになるため net win が
    /// 高いと判断する（実測は #1560 が引き継ぎ、GB10 実機での bit 同一
    /// 検証・A/B のスキャフォールドを整備済み。
    /// `docs/perf/train-resident-grad-device-update.md` §7・
    /// `docs/perf/logs/train-resident-grad-cuda-1560/`。実機実測自体は
    /// 本 PR 時点では未実施）。ストリーム順序保証
    /// （`cuMemFreeAsync` 相当）に依存して本 `synchronize()` を省略する
    /// 最適化は要レビュー承認の将来課題としてスコープ外のままとする。
    ///
    /// # 設計判断 B（出力オフセットのアラインメント）
    ///
    /// `kernels_tiled_pipeline.rs`（64×64／128×64／Stream-K 全バリアント）・
    /// `kernels.rs`（classic tiled_f32）いずれも C のエピローグストアは
    /// `c[(size_t)r * n + cc] = acc[i][j]` 形式のスカラー書き込みであり
    /// `float4` 等のベクトル化ストアではない（grep で確認済み）。
    /// したがって `c_dev`（`out_offset` 分ずらした部分ビュー）に対する
    /// 16 バイト整列制約は存在せず、`a_offset` 用の cp.async 整列ゲート
    /// （`select_tiled_f32_kernel` の第 1 引数）とは無関係。追加の
    /// フェイルクローズゲートは不要。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_tiled_f32_nt_into(
        &self,
        a: &[f32],
        bt: &[f32],
        c_dev: &mut CudaArgMut<'_>,
        m: u32,
        n: u32,
        k: u32,
        mut bias: Option<BiasReduceTarget<'_, '_>>,
    ) -> Result<(), CudaError> {
        validate_gemm_dims(a.len(), bt.len(), m, n, k)?;
        validate_tiled_k_bound(k)?;
        validate_output_len(c_dev.len(), m, n)?;
        if let Some(t) = bias.as_ref() {
            // NT: bias 縮約は `bt`（`[n, k]`）を `outer = n, axis_len = k, inner = 1`。
            self.validate_bias_target(t, n, bt.len(), n as usize, k as usize, 1)?;
        }

        if m == 0 || n == 0 {
            // 呼び出し元（`ops.rs::gemm_fp32_strict_into_impl`）は
            // `m == 0 || n == 0` を退化形状ガードで本メソッド呼び出しより
            // 前にフォールバックへ振り分ける契約のため、ここへは到達
            // しないはず（`run_tiled_f32_nt` の同名早期 return と同じ
            // 理由の防御的分岐）。`c_dev` は呼び出し元がゼロ埋め済みの
            // 前提のため no-op で返す。
            return Ok(());
        }
        if k == 0 {
            // `k == 0` は数学的に結果が全 0（`run_tiled_f32_nt` と同じ
            // 契約）。`c_dev` はゼロ埋めではなく上書き契約
            // （トレイト側 doc「`out[...]` を上書きする（累積ではない）」）
            // のため、GPU 起動（GEMM カーネル）せず
            // `CudaArgMut::zero_fill`（`cudarc::CudaStream::memset_zeros`
            // への委譲。ドキュメンテーションコメント参照）で明示的に
            // ゼロを書き込む。
            c_dev.zero_fill(&self.stream)?;
            if let Some(t) = bias.as_mut() {
                // 空和（k == 0）は 0。ホスト参照も `acc = 0.0` のまま。
                t.out.zero_fill(&self.stream)?;
            }
            self.stream.synchronize()?;
            diag_count_stream_sync();
            return Ok(());
        }

        let a_dev = self.upload_h2d_new(a)?;
        diag_count_h2d(std::mem::size_of_val(a));
        let bt_dev = self.upload_h2d_new(bt)?;
        diag_count_h2d(std::mem::size_of_val(bt));
        let b_std = self.transpose_to_pooled(&bt_dev, n, k)?;

        let (func, cfg) = self.select_tiled_f32_kernel(0, m, n, k);
        let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

        // SAFETY: `run_tiled_f32_nt` と同一の根拠。`a_dev`（m*k 要素）・
        // `b_std`（k*n 要素。転置カーネルの出力として上記で構築済み）・
        // `c_dev`（`validate_output_len` で m*n 要素と確認済み）は
        // ホスト側検証（`validate_gemm_dims`・`validate_tiled_k_bound`）
        // 済みの m/n/k と 1:1 対応し、GEMM カーネル内の手動境界チェック
        // （REQ-8）と合わせて OOB を防ぐ。
        let b_std_view = b_std.as_view();
        unsafe {
            let mut builder = self.stream.launch_builder(func);
            builder.arg(&a_dev).arg(&b_std_view);
            c_dev.push(&mut builder);
            builder.arg(&m_i).arg(&n_i).arg(&k_i).launch(cfg)?;
        }
        let reduce_result = match bias.as_mut() {
            // NT: `bt_dev` は `[n, k]` の密配置で、bias 勾配は各行（`k` 要素）
            // の和（`outer = n, axis_len = k, inner = 1`）。
            Some(t) => {
                self.launch_bias_reduce(t, &CudaArg::Slice(&bt_dev), n as usize, k as usize, 1)
            }
            None => Ok(()),
        };
        // 設計判断 A: `b_std` がまだ GPU 上で読まれている間にプールへ
        // 返却・別処理に再利用される race を防ぐため、drop（関数末尾の
        // スコープ終了）より前に完了を待つ。縮約の起動失敗でも `?` で
        // 抜けず必ず同期してから結果を返す（PR #3464 レビュー指摘）。
        let sync_result = self.stream.synchronize();
        if sync_result.is_ok() {
            diag_count_stream_sync();
        }
        reduce_result?;
        sync_result?;
        Ok(())
    }

    /// [`Self::launch_tiled_f32_nt_into`] の TN 版（イシュー #1559）:
    /// [`Self::run_tiled_f32_tn`] と対称の「A が転置格納」パターンを
    /// device-resident 直書き込みにする。設計判断 A・B は
    /// [`Self::launch_tiled_f32_nt_into`] のドキュメンテーションコメント
    /// と同一。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_tiled_f32_tn_into(
        &self,
        at: &[f32],
        b: &[f32],
        c_dev: &mut CudaArgMut<'_>,
        m: u32,
        n: u32,
        k: u32,
        mut bias: Option<BiasReduceTarget<'_, '_>>,
    ) -> Result<(), CudaError> {
        validate_gemm_dims(at.len(), b.len(), m, n, k)?;
        validate_tiled_k_bound(k)?;
        validate_output_len(c_dev.len(), m, n)?;
        if let Some(t) = bias.as_ref() {
            // TN: bias 縮約は `b`（`[k, n]`）を `outer = 1, axis_len = k, inner = n`。
            self.validate_bias_target(t, n, b.len(), 1, k as usize, n as usize)?;
        }

        if m == 0 || n == 0 {
            return Ok(());
        }
        if k == 0 {
            // `launch_tiled_f32_nt_into` の同名分岐と同一の根拠。
            c_dev.zero_fill(&self.stream)?;
            if let Some(t) = bias.as_mut() {
                t.out.zero_fill(&self.stream)?;
            }
            self.stream.synchronize()?;
            diag_count_stream_sync();
            return Ok(());
        }

        let at_dev = self.upload_h2d_new(at)?;
        diag_count_h2d(std::mem::size_of_val(at));
        let b_dev = self.upload_h2d_new(b)?;
        diag_count_h2d(std::mem::size_of_val(b));
        let a_std = self.transpose_to_pooled(&at_dev, k, m)?;

        let (func, cfg) = self.select_tiled_f32_kernel(0, m, n, k);
        let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

        // SAFETY: `run_tiled_f32_tn` と同一の根拠。`a_std`（m*k 要素。
        // 転置カーネルの出力として上記で構築済み）・`b_dev`（k*n 要素）・
        // `c_dev`（`validate_output_len` で m*n 要素と確認済み）はホスト
        // 側検証済みの m/n/k と 1:1 対応する。
        let a_std_view = a_std.as_view();
        unsafe {
            let mut builder = self.stream.launch_builder(func);
            builder.arg(&a_std_view).arg(&b_dev);
            c_dev.push(&mut builder);
            builder.arg(&m_i).arg(&n_i).arg(&k_i).launch(cfg)?;
        }
        let reduce_result = match bias.as_mut() {
            // TN: `b_dev` は `[k, n]` の密配置で、bias 勾配は列方向の和
            // （`outer = 1, axis_len = k, inner = n`）。GEMM と同じ
            // `b_dev` を再利用し g の再アップロードをしない。
            Some(t) => {
                self.launch_bias_reduce(t, &CudaArg::Slice(&b_dev), 1, k as usize, n as usize)
            }
            None => Ok(()),
        };
        // 縮約失敗でも必ず同期してから `a_std`／H2D バッファを解放する。
        let sync_result = self.stream.synchronize();
        if sync_result.is_ok() {
            diag_count_stream_sync();
        }
        reduce_result?;
        sync_result?;
        Ok(())
    }

    /// デバイス入力 GEMM 用ワークスペースのスロットを `len` 要素以上にして返す
    /// （grow-only。イシュー #3223）。足りなければ作り直す。確保は safe API の
    /// `alloc_zeros`（プール非経由）で、旧領域は drop される。cudarc 0.19.8 の
    /// `CudaSlice::Drop` は `has_async_alloc` が真ならストリーム順序つきの
    /// `free_async`（旧領域を読む起動済みカーネルの完了後に解放。GB10 は真）、
    /// 偽なら `stream.synchronize()` のあと `free_sync` を行う。したがって同期が
    /// 出うるのは「非 async-alloc 環境で拡張したとき」だけで、定常状態の
    /// チェーンでは確保ゼロ・同期ゼロになる（決定記録 §6）。
    ///
    /// CUDA Graph capture 中の確保はグラフに記録されてしまうため拡張は
    /// `CaptureExclusionRejected`（ops 側で `Unsupported` へ写す）で拒否する。拡張が
    /// 不要なら capture 中でも通常どおり積める。
    fn workspace_slot<'s>(
        &self,
        slot: &'s mut Option<CudaSlice<f32>>,
        len: usize,
    ) -> Result<&'s mut CudaSlice<f32>, CudaError> {
        let fits = slot.as_ref().is_some_and(|s| s.len() >= len);
        if !fits {
            if context_cache::is_capturing_on_current_thread(self.ordinal) {
                return Err(CudaError::CaptureExclusionRejected {
                    detail: "gemm device workspace must grow during graph capture".to_string(),
                });
            }
            *slot = Some(self.stream.alloc_zeros::<f32>(len)?);
            // 旧領域を焼き込んだ Graph を無効化するため世代を進める（#3260）。
            // 呼び出し元はワークスペース mutex を保持しており、`with_workspace_epoch` と排他。
            self.workspace_epoch
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            // 永続ワークスペースの grow も確保として数える（#3252。定常状態では 0）。
            diag_count_mem_alloc();
        }
        slot.as_mut().ok_or_else(|| CudaError::InvalidKernelConfig {
            detail: "gemm device workspace slot unavailable".to_string(),
        })
    }

    /// ワークスペースの先頭 `len` 要素の読み取りビュー（[`Self::workspace_slot`]
    /// で確保・書き込み済みのスロット用）。
    fn workspace_view(slot: &Option<CudaSlice<f32>>, len: usize) -> Result<CudaArg<'_>, CudaError> {
        let s = slot.as_ref().filter(|s| s.len() >= len).ok_or_else(|| {
            CudaError::InvalidKernelConfig {
                detail: "gemm device workspace slot shorter than requested".to_string(),
            }
        })?;
        Ok(CudaArg::View(s.slice(0..len)))
    }

    /// [`Self::workspace_view`] の based 版（確保の先頭 = offset 0。#4573。検査・エラーは同じ）。
    fn workspace_based(
        slot: &Option<CudaSlice<f32>>,
        len: usize,
    ) -> Result<BasedArg<'_>, CudaError> {
        let s = slot.as_ref().filter(|s| s.len() >= len).ok_or_else(|| {
            CudaError::InvalidKernelConfig {
                detail: "gemm device workspace slot shorter than requested".to_string(),
            }
        })?;
        BasedArg::head(s, len)
    }

    /// `src` をワークスペースの staging スロットへストリーム順序のまま D2D コピー
    /// する（cp.async 整列のため。呼び出し元は [`Self::workspace_view`] で読む）。
    /// コピーなので値は bit 不変で、起動のみ・同期なし。
    fn stage_copy(
        &self,
        slot: &mut Option<CudaSlice<f32>>,
        src: &CudaArg<'_>,
    ) -> Result<(), CudaError> {
        let len = src.len();
        let s = self.workspace_slot(slot, len)?;
        let mut dst = CudaArgMut::View(s.slice_mut(0..len));
        dst.copy_from_dtod(&self.stream, src)
    }

    /// ワークスペースの grow 世代（#3260。`ops.rs::train_chain_captured` が Graph の
    /// `SegmentKey` へ畳み込む）。
    pub(crate) fn workspace_epoch(&self) -> u64 {
        self.workspace_epoch
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    /// ワークスペース mutex を保持したまま世代が `expected` のときだけ `f` を実行する
    /// （#3260。Graph 再生の launch を包む）。grow はこの mutex 下でしか起きないため、
    /// `Some` を返した `f` の間に焼き込み済みの領域が解放されることはない。
    /// 世代が進んでいれば `None`（呼び出し側は旧 Graph を捨てて非 capture 経路へ戻る）。
    /// mutex 汚染は `Err`。
    pub(crate) fn with_workspace_epoch<R>(
        &self,
        expected: u64,
        f: impl FnOnce() -> R,
    ) -> Result<Option<R>, CudaError> {
        let _ws = self.lock_device_workspace()?;
        if self.workspace_epoch() != expected {
            return Ok(None);
        }
        Ok(Some(f()))
    }

    fn lock_device_workspace(
        &self,
    ) -> Result<std::sync::MutexGuard<'_, GemmDeviceWorkspace>, CudaError> {
        self.device_workspace
            .lock()
            .map_err(|_| CudaError::InvalidKernelConfig {
                detail: "gemm device workspace mutex poisoned".to_string(),
            })
    }

    /// dW のデバイス入力 GEMM（イシュー #3223。`ops.rs::CudaBackendOps::
    /// gemm_fp32_strict_into_device_impl` から呼ばれる）。ホスト版
    /// [`Self::launch_tiled_f32_tn_into`]／[`Self::launch_tiled_f32_nt_into`] と同じ
    /// 手順（転置で実体化 → `select_tiled_f32_kernel(0, ..)` → bias 縮約）を、
    /// H2D・`synchronize`・プール由来の転置バッファなしで積む。
    ///
    /// - `Tn`: `a` は格納 `[k, m]`（論理 `[m, k]` の転置）、`b` は `[k, n]`。`a` を
    ///   ワークスペースへ転置して GEMM。bias は `b` を `outer=1, axis=k, inner=n`。
    /// - `Nt`: `a` は `[m, k]`、`b` は格納 `[n, k]`。`b` を転置して GEMM。bias は
    ///   `b` の格納を `outer=n, axis=k, inner=1`。
    /// - `a`・`b` は [`BasedArg`]（ビューと確保先頭からの要素 offset を一体で保持。#4573 で
    ///   従来の `direct_offset` 自己申告引数を廃止）。転置せず直接 GEMM へ渡す側（Tn は `b`、Nt は `a`）の
    ///   `base_offset()` を使う。`tiled_f32_kernel_kind` の整列ゲートは A の
    ///   offset しか見ないため、直接渡す側が 4 要素（16 バイト）境界でなければ
    ///   staging スロットへコピーしてから渡す（cp.async の非整列ロードを構造的に
    ///   避ける。カーネル選択はホスト版の offset 0 と同一になり bit 一致の根拠が
    ///   保たれる）。基底確保は 256 バイト整列の前提。
    ///
    /// 同期しない（起動のみ）。完了保証は呼び出し元の次の同期点。ホスト版の
    /// 明示 `synchronize()` はプール由来バッファの drop 前同期のためで、本入口は
    /// プールを使わないため不要。`m`・`n`・`k` が 0 の形状は呼び出し元が
    /// `Unsupported` で拒否する契約（ここへ来たら `InvalidShape`）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_gemm_dw_device(
        &self,
        kind: DwDeviceKind,
        a: &BasedArg<'_>,
        b: &BasedArg<'_>,
        c_dev: &mut CudaArgMut<'_>,
        m: u32,
        n: u32,
        k: u32,
        mut bias: Option<BiasReduceTarget<'_, '_>>,
    ) -> Result<(), CudaError> {
        let direct_offset = match kind {
            DwDeviceKind::Tn => b.base_offset(),
            DwDeviceKind::Nt => a.base_offset(),
        };
        let (a_arg, b_arg) = (a.arg(), b.arg());
        validate_gemm_dims(a_arg.len(), b_arg.len(), m, n, k)?;
        validate_tiled_k_bound(k)?;
        validate_output_len(c_dev.len(), m, n)?;
        if m == 0 || n == 0 || k == 0 {
            return Err(CudaError::InvalidShape {
                detail: "gemm device dW: zero-sized dimension is rejected by the caller"
                    .to_string(),
            });
        }
        let (outer, axis_len, inner, t_rows) = match kind {
            DwDeviceKind::Tn => (1usize, k as usize, n as usize, k),
            DwDeviceKind::Nt => (n as usize, k as usize, 1usize, n),
        };
        if !crate::transpose::transpose_rows_fit_grid_y_limit(t_rows) {
            return Err(CudaError::InvalidKernelConfig {
                detail: format!("gemm device dW: transpose rows {t_rows} exceed grid.y limit"),
            });
        }
        if let Some(t) = bias.as_ref() {
            // bias 縮約の元は常に `b`（Tn は `[k, n]`、Nt は格納 `[n, k]`）。
            self.validate_bias_target(t, n, b_arg.len(), outer, axis_len, inner)?;
        }

        let (m_us, n_us, k_us) = (m as usize, n as usize, k as usize);
        let mut ws = self.lock_device_workspace()?;
        let GemmDeviceWorkspace { transposed, staged } = &mut *ws;
        let staged_view;
        let staged_based;
        match kind {
            DwDeviceKind::Tn => {
                // `a`（格納 [k, m]）を標準 `[m, k]` へ。
                let len = m_us * k_us;
                {
                    let slot = self.workspace_slot(transposed, len)?;
                    let mut dst = CudaArgMut::View(slot.slice_mut(0..len));
                    self.launch_transpose_f32_into(a_arg, &mut dst, k, m)?;
                }
                let a_std = Self::workspace_based(transposed, len)?;
                let b_eff: &CudaArg<'_> = if crate::gemm_device_model::needs_staging(direct_offset)
                {
                    self.stage_copy(staged, b_arg)?;
                    staged_view = Self::workspace_view(staged, b_arg.len())?;
                    &staged_view
                } else {
                    b_arg
                };
                self.launch_tiled_f32_resident(&a_std, b_eff, c_dev, m, n, k)?;
            }
            DwDeviceKind::Nt => {
                // `b`（格納 [n, k]）を標準 `[k, n]` へ。
                let len = k_us * n_us;
                {
                    let slot = self.workspace_slot(transposed, len)?;
                    let mut dst = CudaArgMut::View(slot.slice_mut(0..len));
                    self.launch_transpose_f32_into(b_arg, &mut dst, n, k)?;
                }
                let b_std = Self::workspace_view(transposed, len)?;
                // staging したときは確保先頭（offset 0）、しないときは `a` 自身（実 offset。4 の倍数なので
                // `tiled_pipeline_offset_aligned` の結果は offset 0 と同じ）。
                let a_eff: &BasedArg<'_> = if crate::gemm_device_model::needs_staging(direct_offset)
                {
                    self.stage_copy(staged, a_arg)?;
                    staged_based = Self::workspace_based(staged, a_arg.len())?;
                    &staged_based
                } else {
                    a
                };
                self.launch_tiled_f32_resident(a_eff, &b_std, c_dev, m, n, k)?;
            }
        }
        if let Some(t) = bias.as_mut() {
            // 元の device view をそのまま読む（縮約カーネルはスカラーロードで
            // 整列制約がない）。GEMM と同一ストリーム上の起動で順序は保証される。
            self.launch_bias_reduce(t, b_arg, outer, axis_len, inner)?;
        }
        Ok(())
    }

    /// d_input のデバイス入力 GEMM（`c = w @ b`。イシュー #3223。`ops.rs::
    /// CudaBackendOps::gemm_resident_lhs_device_impl` から呼ばれる）。ホスト版
    /// `gemm_resident_lhs` の NT 分岐（[`Self::launch_tiled_f32_resident_nt`]）と
    /// フォールバック（[`Self::launch_tiled_f32_resident`]）に対応する。
    ///
    /// - `b_transposed = true`: `b` は格納 `[r, q]`（論理 `[q, r]` の転置）。
    ///   ワークスペースへ転置して GEMM。
    /// - `b_transposed = false`: `b` は `[q, r]`。`b_offset` が 4 要素境界でなければ
    ///   staging へコピーしてから渡す（[`Self::launch_gemm_dw_device`] と同じ理由）。
    /// - `w`・`b` は [`BasedArg`]（#4573 で従来の `w_offset`・`b_offset` 自己申告引数を廃止）。
    ///   `w.base_offset()` はホスト版と同じく実 offset を `select_tiled_f32_kernel` へ渡す
    ///   （A の整列ゲートが選択入力としてホスト版と同一になる）。
    ///
    /// 同期しない。`p`・`r`・`q` が 0 の形状は呼び出し元が先に処理する契約。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_gemm_dinput_device(
        &self,
        w: &BasedArg<'_>,
        b: &BasedArg<'_>,
        b_transposed: bool,
        c_dev: &mut CudaArgMut<'_>,
        p: u32,
        r: u32,
        q: u32,
    ) -> Result<(), CudaError> {
        let b_arg = b.arg();
        validate_gemm_dims(w.arg().len(), b_arg.len(), p, r, q)?;
        validate_tiled_k_bound(q)?;
        validate_output_len(c_dev.len(), p, r)?;
        if p == 0 || r == 0 || q == 0 {
            return Err(CudaError::InvalidShape {
                detail: "gemm device d_input: zero-sized dimension is handled by the caller"
                    .to_string(),
            });
        }
        if b_transposed && !crate::transpose::transpose_rows_fit_grid_y_limit(r) {
            return Err(CudaError::InvalidKernelConfig {
                detail: format!("gemm device d_input: transpose rows {r} exceed grid.y limit"),
            });
        }

        let mut ws = self.lock_device_workspace()?;
        let GemmDeviceWorkspace { transposed, staged } = &mut *ws;
        if b_transposed {
            let len = (q as usize) * (r as usize);
            {
                let slot = self.workspace_slot(transposed, len)?;
                let mut dst = CudaArgMut::View(slot.slice_mut(0..len));
                self.launch_transpose_f32_into(b_arg, &mut dst, r, q)?;
            }
            let b_std = Self::workspace_view(transposed, len)?;
            self.launch_tiled_f32_resident(w, &b_std, c_dev, p, r, q)
        } else if crate::gemm_device_model::needs_staging(b.base_offset()) {
            self.stage_copy(staged, b_arg)?;
            let b_eff = Self::workspace_view(staged, b_arg.len())?;
            self.launch_tiled_f32_resident(w, &b_eff, c_dev, p, r, q)
        } else {
            self.launch_tiled_f32_resident(w, b_arg, c_dev, p, r, q)
        }
    }

    /// bias 縮約先がこの `CudaGemm` と同一ストリームで、出力長が `n` で
    /// あることを GEMM 起動前に確かめる（イシュー #3204。同一ストリームで
    /// なければ GEMM と縮約の実行順が保証されず、`Err` 時に weight・bias
    /// いずれも書かないという全体失敗契約も守れないため fail-closed）。
    fn validate_bias_target(
        &self,
        t: &BiasReduceTarget<'_, '_>,
        n: u32,
        src_len: usize,
        outer: usize,
        axis_len: usize,
        inner: usize,
    ) -> Result<(), CudaError> {
        // 縮約カーネル起動側が行う i32 範囲・レイアウト検査を GEMM 起動前に
        // 先取りし、GEMM 後の縮約で検査起因の失敗が起きないようにする
        // （weight だけが書かれた状態で `Err` になる経路の閉塞）。
        // `axis_len == 1` の直接コピー経路は縮約カーネルを使わない。
        if axis_len != 1 {
            crate::reduce::validate_axis_layout(src_len, outer, axis_len, inner)?;
        }
        if !Arc::ptr_eq(t.reduce.stream(), &self.stream) {
            return Err(CudaError::InvalidKernelConfig {
                detail: "bias reduce: CudaReduce and CudaGemm must share one stream".to_string(),
            });
        }
        if t.out.len() != n as usize {
            return Err(CudaError::InvalidShape {
                detail: format!(
                    "bias reduce: out.len() ({}) must equal n ({n})",
                    t.out.len()
                ),
            });
        }
        Ok(())
    }

    /// GEMM 起動直後（同期前）に、GEMM が読んだ device バッファ `src` から
    /// bias 勾配を縮約して `t.out` へ書く（イシュー #3204）。同一ストリーム
    /// 上の起動なので GEMM との順序は保証される。縮約軸長 1 は和を取らず
    /// 直接コピーする（ホスト参照が `-0.0` を保つため。カーネルでは
    /// `0.0 + (-0.0) = +0.0` になる）。
    fn launch_bias_reduce(
        &self,
        t: &mut BiasReduceTarget<'_, '_>,
        src: &CudaArg<'_>,
        outer: usize,
        axis_len: usize,
        inner: usize,
    ) -> Result<(), CudaError> {
        if axis_len == 1 {
            // `outer * inner == n`。k == 1 では先頭 n 要素が bias そのもの。
            let n = t.out.len();
            let head = src.prefix(n)?;
            return t.out.copy_from_dtod(&self.stream, &head);
        }
        t.reduce
            .launch_sum_axis_generic_into(src, t.out, outer, axis_len, inner)
    }

    /// f16 カーネル共通の起動手続き。[`Self::run_f32_kernel`] と同一構造
    /// （naive/tiled 双方の `run_*_f16` から呼ばれる）。
    #[allow(clippy::too_many_arguments)]
    fn run_f16_kernel(
        &self,
        func: &CudaFunction,
        a: &[f16],
        b: &[f16],
        m: u32,
        n: u32,
        k: u32,
        block_dim: (u32, u32, u32),
    ) -> Result<Vec<f16>, CudaError> {
        // run_f32_kernel と同一の根拠（上記コメント参照）。
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }

        // run_f32_kernel の k==0 早期 return と同一の根拠（上記コメント
        // 参照）。
        if k == 0 {
            return Ok(vec![f16::ZERO; (m as usize) * (n as usize)]);
        }

        // codex-review P0 指摘対応（PR #1390 是正）: `run_f32_kernel` と
        // 同一の根拠で `Self::with_driver_call` を経由する（上記コメント
        // 参照）。
        self.with_driver_call(|| {
            // イシュー #1585: `upload_h2d_new` は f32 専用（H2D pinned
            // staging は本イシューのスコープでは f32 経路限定。非 f32
            // （f16）H2D の staging はスコープ外）のため、f16 カーネル
            // は従来どおり `clone_htod` を直接呼ぶ。
            let a_dev = self.stream.clone_htod(a)?;
            let b_dev = self.stream.clone_htod(b)?;
            let mut c_dev = self
                .stream
                .alloc_zeros::<f16>((m as usize) * (n as usize))?;

            let cfg = launch_config(m, n, block_dim);
            let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

            // SAFETY: run_f32_kernel と同一の根拠（上記コメント参照）。カーネル
            // 引数の型（__half*/int）・個数・デバイスバッファ長は
            // validate_gemm_dims（tiled はさらに validate_tiled_k_bound）で
            // 検証済みの m/n/k から導出しており、カーネル内手動境界チェック
            // （REQ-8）と合わせて OOB を防ぐ。
            unsafe {
                self.stream
                    .launch_builder(func)
                    .arg(&a_dev)
                    .arg(&b_dev)
                    .arg(&mut c_dev)
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&k_i)
                    .launch(cfg)?;
            }
            // 同期点は readback ヘルパーへ集約（#1013）。
            let c_host = crate::memory::readback(&self.stream, &c_dev)?;
            Ok(c_host)
        })
    }

    /// A・B（f32）をホスト→デバイスへ転送する（tiled f32／WMMA(TF32) の
    /// H2D 部分の切り出し。`gemm_mma.rs::CudaMmaGemm::upload_f16` と同じ
    /// 理由でベンチマークが転送とカーネル実行を分離できるよう公開する。
    /// PR #349 codex-review 指摘 P1「PyTorch 参照計測（`torch.matmul`+
    /// `torch.cuda.synchronize()` のみ。入力テンソルは計測ループ開始前に
    /// 生成済みで反復ごとの H2D 転送・出力バッファ確保を含まない。
    /// `docs/spec/03-poc/poc-v2-3-cuda-gemm/code/pytorch/gemm_bench_torch_cuda.py`
    /// 実測確認済み）と計測境界を揃える」対応。tiled f32・WMMA(TF32) は
    /// いずれも入力が f32 のため 1 メソッドで共有する）。
    ///
    /// 戻り値は生の `CudaSlice<f32>` ではなく [`GuardedSlice<f32>`]
    /// （codex-review P0 指摘対応・PR #1390 再々修正）。呼び出し元が本関数
    /// の戻り値をまたいだ複数呼び出しの間保持し最終的に drop する際、その
    /// drop も capture 排他へ参加させる（`GuardedSlice` ドキュメンテーション
    /// コメント「背景」節参照。生の `CudaSlice::drop` は排他機構を経由
    /// しないため、`with_driver_call` によるここでの確保保護だけでは
    /// 不十分だった）。**`GuardedSlice<T>` は `Deref`／`DerefMut` を実装
    /// しない**（`&CudaSlice<T>` への変換は提供しない。理由は
    /// `GuardedSlice` ドキュメンテーションコメント「公開アクセス面」節
    /// 参照。codex-review P2 指摘対応・PR #1390 再修正）。呼び出し元は
    /// `&GuardedSlice<f32>`／`&mut GuardedSlice<f32>` をそのまま受け取る
    /// 本クレートの公開 `launch_*`／`download_*` 系 API（例:
    /// [`Self::download_f32`]）へ渡す。内部の `CudaSlice<T>` への到達は
    /// 本クレート内限定の `GuardedSlice::as_raw`／`as_raw_mut`
    /// （`pub(crate)`）のみが行う。
    pub fn upload_f32(
        &self,
        a: &[f32],
        b: &[f32],
    ) -> Result<(GuardedSlice<f32>, GuardedSlice<f32>), CudaError> {
        // codex-review P0 指摘対応（PR #1390 是正）: `Self::with_driver_call`
        // 参照。
        self.with_driver_call(|| {
            let a_dev = self.upload_h2d_new(a)?;
            let b_dev = self.upload_h2d_new(b)?;
            Ok((
                GuardedSlice::new(self.ordinal, a_dev),
                GuardedSlice::new(self.ordinal, b_dev),
            ))
        })
    }

    /// C 用のゼロ初期化デバイスバッファを確保する（[`Self::upload_f32`] と
    /// 同じ理由で公開する。tiled f32・WMMA(TF32) で共有）。戻り値の型に
    /// ついては [`Self::upload_f32`] ドキュメンテーションコメント参照。
    pub fn alloc_output_f32(&self, m: u32, n: u32) -> Result<GuardedSlice<f32>, CudaError> {
        // codex-review P0 指摘対応（PR #1390 是正）: `Self::with_driver_call`
        // 参照。
        self.with_driver_call(|| {
            let c_dev = self
                .stream
                .alloc_zeros::<f32>((m as usize) * (n as usize))?;
            Ok(GuardedSlice::new(self.ordinal, c_dev))
        })
    }

    /// デバイス常駐済みの A/B/C バッファに対して tiled f32 カーネルを
    /// 起動し、完了を待つ（H2D/D2H を含まない「GPU 実行のみ」の区間。
    /// [`Self::upload_f32`]・[`Self::alloc_output_f32`] と組み合わせて
    /// ベンチマークの計測対象を絞るために公開する。
    ///
    /// PR #349 codex-review 指摘 P0（`launch_*` 系は `pub fn` でありながら
    /// `CudaSlice` 長・`m/n/k` の整合・`i32` 変換上限・tiled 固有の `k` 上限
    /// を検証せずに `unsafe` launch へ渡していた）を受け、`run_tiled_f32`
    /// と同じ検証（`validate_gemm_dims`・`validate_tiled_k_bound`）に
    /// 加え、デバイスバッファ長（`a_dev`/`b_dev`/`c_dev`）が `m/n/k` と
    /// 1:1 対応することを起動前に検証する（safe な公開 API である以上、
    /// 呼び出し元の契約違反〈短い A/B/C と大きな次元の組み合わせ〉から
    /// 独立して GPU 側 OOB を防ぐ必要があるため、呼び出し元が事前検証済みで
    /// あることを前提にした検証省略はしない）。
    pub fn launch_tiled_f32(
        &self,
        a_dev: &GuardedSlice<f32>,
        b_dev: &GuardedSlice<f32>,
        c_dev: &mut GuardedSlice<f32>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), CudaError> {
        validate_gemm_dims(a_dev.as_raw().len(), b_dev.as_raw().len(), m, n, k)?;
        validate_tiled_k_bound(k)?;
        validate_output_len(c_dev.as_raw().len(), m, n)?;

        // イシュー #1137: `run_tiled_f32` と同じ形状条件付き選択
        // （`select_tiled_f32_kernel`）を GPU 実行のみの入口にも適用する。
        // `self.tiled_pipeline` は self と同じ context 由来のため
        // `launch_tiled_pipeline_f32`（外部ハンドル受け取り版）と異なり
        // context 一致検証は不要（メソッドコメント参照）。
        let (func, cfg) = self.select_tiled_f32_kernel(0, m, n, k);
        let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

        // codex-review P0 指摘対応（PR #1390 是正）: `Self::with_driver_call`
        // 参照。`GuardedSlice::as_raw`（crate 内部限定）で内部の
        // `CudaSlice` へアクセスする（`memory.rs::GuardedSlice`
        // ドキュメンテーションコメント「公開アクセス面」参照。codex-review
        // P0 再指摘対応・PR #1390 再々々修正）。
        //
        // SAFETY: run_f32_kernel と同一の根拠。カーネル引数
        // （a_dev/b_dev/c_dev・m_i/n_i/k_i）は上記で検証済みの m/n/k
        // と 1:1 対応し、カーネル内の手動境界チェック（REQ-8。classic 版は
        // `kernels.rs`、pipeline 版は `kernels_tiled_pipeline.rs` の
        // cp.async src_size ゼロ充填・エピローグ guarded store）と合わせて
        // OOB 読み書きが起きない根拠とする。
        self.with_driver_call(|| {
            unsafe {
                self.stream
                    .launch_builder(func)
                    .arg(a_dev.as_raw())
                    .arg(b_dev.as_raw())
                    .arg(c_dev.as_raw_mut())
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&k_i)
                    .launch(cfg)?;
            }
            // 非同期投入契約（#1013）。完了保証は呼び出し元の次の同期点
            // （`download_f32`／`MemoryOps::download`／明示 `synchronize`）へ
            // 委ねる（設計文書 §3〜§4）。
            Ok(())
        })
    }

    /// [`Self::launch_tiled_f32`] のプール確保出力版（イシュー #1182
    /// `gemm_reuse_phase_diag_tests` 専用）。本番経路
    /// （`run_f32_kernel`）は出力バッファをサイズクラス別プール
    /// （[`PooledCudaHandle`]）経由で確保する一方、`launch_tiled_f32`
    /// は `CudaSlice<f32>`（`alloc_output_f32`＝`alloc_zeros`。memset
    /// を伴う）を受け取るため「本番と同じ確保方式での GPU 実行のみの
    /// 時間」を計測できない。本メソッドは `PooledCudaHandle` を受け取り
    /// `launch_tiled_f32` と同じ検証・SAFETY 根拠のまま起動する。
    /// `pub(crate)` で公開 API 面には出さない（診断専用。§7 スコープ外）。
    ///
    /// `kernel`（[`DiagTiledF32Kernel`]）: `Select` は本番
    /// [`Self::select_tiled_f32_kernel`] と同じ形状条件付き自動選択
    /// （pipeline／classic）、`Classic` は
    /// [`Self::launch_tiled_f32_classic`]（`internal-diagnostics`
    /// feature 限定）と同じ意味で常に classic（`tiled_f32`）へ固定
    /// する。`Classic` 固定が必要な理由: crates.io 公開版 `fandhe-ai
    /// =0.6.0` の `kernels.rs`（TILED_F32 ソース）は本 HEAD と差分が
    /// あり（`select_tiled_f32_kernel` の pipeline 分岐自体は 0.6.0 に
    /// 無い）、`bench-fandhe`（0.6.0 固定）の `gemm --mode reuse
    /// --phases`（イシュー #1182）が観測する `matmul` 区間と本診断を
    /// 突合する際、pipeline 分岐が有効な形状（N=1024/2048/4096 は整列
    /// のため pipeline 経由。`docs/perf/cuda-gemm-tiled-pipeline.md`
    /// 参照）では `Select` が 0.6.0 の実測と乖離しうる。`Classic` は
    /// その乖離を避けた近似比較用（`docs/perf/
    /// cuda-gemm-reuse-phase-breakdown.md` §5 参照）。
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_tiled_f32_pooled(
        &self,
        a_dev: &CudaSlice<f32>,
        b_dev: &CudaSlice<f32>,
        c_dev: &mut PooledCudaHandle<f32>,
        m: u32,
        n: u32,
        k: u32,
        kernel: DiagTiledF32Kernel,
    ) -> Result<(), CudaError> {
        validate_gemm_dims(a_dev.len(), b_dev.len(), m, n, k)?;
        validate_tiled_k_bound(k)?;
        validate_output_len(c_dev.as_view().len(), m, n)?;

        let (func, cfg) = match kernel {
            DiagTiledF32Kernel::Select => self.select_tiled_f32_kernel(0, m, n, k),
            DiagTiledF32Kernel::Classic => (&self.tiled_f32, tiled_f32_launch_config(m, n)),
        };
        let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

        // SAFETY: launch_tiled_f32 と同一の根拠（カーネル引数の型・個数・
        // デバイスバッファ長は上記で検証済みの m/n/k と 1:1 対応し、
        // カーネル内の手動境界チェック〈REQ-8〉と合わせて OOB を防ぐ）。
        // `c_dev.as_view_mut()` は論理長 `m*n` のビュー（`run_f32_kernel`
        // と同じ）。
        unsafe {
            self.stream
                .launch_builder(func)
                .arg(a_dev)
                .arg(b_dev)
                .arg(&mut c_dev.as_view_mut())
                .arg(&m_i)
                .arg(&n_i)
                .arg(&k_i)
                .launch(cfg)?;
        }
        // 非同期投入契約（#1013）。診断テスト側が明示 `stream.synchronize()`
        // でカーネル専有時間を分離する（`gemm_reuse_phase_diag_tests` の
        // `kernel_wait` 区間）。
        Ok(())
    }

    /// [`Self::launch_tiled_f32`] と同じ選択を、`internal-diagnostics`
    /// feature 限定で常に classic 版へ強制した版（[`Self::run_tiled_f32_classic`]
    /// と同じ理由。イシュー #1137）。
    #[cfg(feature = "internal-diagnostics")]
    pub fn launch_tiled_f32_classic(
        &self,
        a_dev: &GuardedSlice<f32>,
        b_dev: &GuardedSlice<f32>,
        c_dev: &mut GuardedSlice<f32>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), CudaError> {
        validate_gemm_dims(a_dev.as_raw().len(), b_dev.as_raw().len(), m, n, k)?;
        validate_tiled_k_bound(k)?;
        validate_output_len(c_dev.as_raw().len(), m, n)?;

        let cfg = tiled_f32_launch_config(m, n);
        let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

        // codex-review P0 指摘対応（PR #1390 是正）: `Self::with_driver_call`
        // 参照。`GuardedSlice::as_raw` は `launch_tiled_f32` ドキュメンテー
        // ションコメント参照。
        //
        // SAFETY: launch_tiled_f32 と同一の根拠。
        self.with_driver_call(|| {
            unsafe {
                self.stream
                    .launch_builder(&self.tiled_f32)
                    .arg(a_dev.as_raw())
                    .arg(b_dev.as_raw())
                    .arg(c_dev.as_raw_mut())
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&k_i)
                    .launch(cfg)?;
            }
            Ok(())
        })
    }

    /// デバイス常駐済みの A/B/C バッファに対して bias 加算・activation
    /// 融合 tiled f32 カーネルを起動し、完了を待つ（イシュー #1022。
    /// [`Self::launch_tiled_f32`] と同じ「GPU 実行のみ」契約を
    /// [`Self::run_tiled_bias_act_f32`] の epilogue 融合版へ拡張したもの）。
    ///
    /// `ops::CudaBackendOps::gemm_resident_rhs` が `w`（デバイス常駐
    /// weight）をホストへ download せずに forward するために使う——
    /// `run_tiled_bias_act_f32` は `a`／`b` をホストスライスから
    /// `clone_htod` する契約のため、既にデバイス上にある `w` に対して
    /// 呼ぶと download→upload の往復（本イシューが排除する対象）が
    /// 発生してしまう。本関数は `a_dev`／`b_dev`（`w` はここに渡す）が
    /// 既にデバイス上にあることを前提にする。
    ///
    /// `bias_dev` が `None` の場合は `has_bias = 0` を渡し、カーネル側は
    /// このバッファを実際には参照しない（`run_tiled_bias_act_f32` と
    /// 同じ契約。呼び出し元はダミーバッファを用意する必要はなく、代わりに
    /// `a_dev` を再利用してよい〈`has_bias=0` のため参照されない〉）。
    ///
    /// ホスト側形状検証は [`Self::launch_tiled_f32`] と同一
    /// （`validate_gemm_dims`・`validate_tiled_k_bound`・
    /// `validate_output_len`）に加え、`bias_dev` の長さが `n` と一致する
    /// ことをカーネル本体アクセス前に検証する（REQ-8・OWASP A03。
    /// `run_tiled_bias_act_f32` と同じ順序契約）。
    #[allow(clippy::too_many_arguments)]
    pub fn launch_tiled_bias_act_f32(
        &self,
        a_dev: &GuardedSlice<f32>,
        b_dev: &GuardedSlice<f32>,
        bias_dev: Option<&GuardedSlice<f32>>,
        act_relu: bool,
        c_dev: &mut GuardedSlice<f32>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), CudaError> {
        validate_gemm_dims(a_dev.as_raw().len(), b_dev.as_raw().len(), m, n, k)?;
        validate_tiled_k_bound(k)?;
        validate_output_len(c_dev.as_raw().len(), m, n)?;
        if let Some(bias_dev) = bias_dev
            && bias_dev.as_raw().len() != n as usize
        {
            return Err(CudaError::InvalidElementwiseShape {
                detail: format!(
                    "bias length mismatch: expected {n} (n), actual {}",
                    bias_dev.as_raw().len()
                ),
            });
        }

        let (has_bias, bias_arg): (i32, &CudaSlice<f32>) = match bias_dev {
            Some(bias_dev) => (1, bias_dev.as_raw()),
            // `has_bias == 0` のガードによりカーネル側はこのバッファを
            // 実際には参照しない（`run_tiled_bias_act_f32` ドキュメント
            // コメント「`bias` が `None` の場合はダミーの 1 要素バッファ」
            // と同じ設計。ここでは既存の `a_dev` を安全なダミーとして
            // 再利用し、新規デバイス確保を避ける）。
            None => (0, a_dev.as_raw()),
        };

        let cfg = tiled_f32_launch_config(m, n);
        let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);
        let act_i: i32 = if act_relu { 1 } else { 0 };

        BIAS_ACT_FUSED_LAUNCH_COUNT.with(|c| c.set(c.get() + 1));

        // codex-review P0 指摘対応（PR #1390 是正）: `Self::with_driver_call`
        // 参照。`GuardedSlice::as_raw` は `launch_tiled_f32` ドキュメンテー
        // ションコメント参照。
        //
        // SAFETY: run_f32_kernel と同一の根拠（`launch_tiled_f32` の
        // 該当コメント参照）。追加引数（bias_arg・has_bias・act_i）は
        // 上記で検証済みの `n`／`bias_dev` の有無と 1:1 対応し、カーネル
        // 内 epilogue は書き込みガード（`row < m && col < n`）の内側でのみ
        // `bias[col]` を参照するため OOB は発生しない（REQ-8）。
        self.with_driver_call(|| {
            unsafe {
                self.stream
                    .launch_builder(&self.tiled_bias_act_f32)
                    .arg(a_dev.as_raw())
                    .arg(b_dev.as_raw())
                    .arg(bias_arg)
                    .arg(c_dev.as_raw_mut())
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&k_i)
                    .arg(&has_bias)
                    .arg(&act_i)
                    .launch(cfg)?;
            }
            // 非同期投入契約（#1013）。完了保証は呼び出し元の次の同期点
            // （`download_f32`／`MemoryOps::download`／明示 `synchronize`）へ
            // 委ねる（設計文書 §3〜§4）。
            Ok(())
        })
    }

    /// [`Self::launch_tiled_bias_act_f32`] の常駐ビュー版（イシュー
    /// #1023「R3: 要素オフセット付き常駐ビュー」設計。`docs/
    /// device-resident-update-design.md` 追補参照）。
    ///
    /// `#1023`（パラメータ横断の単一連結バッファ化）後、
    /// `fandhe_ai_autodiff::optim::device_store::DeviceParamStore` は
    /// `weight`／`bias` を含む全パラメータを 1 本の連結
    /// `DeviceBuffer<f32>` として保持するため、個々のパラメータは
    /// 連結バッファの部分範囲（`cudarc::driver::CudaView`）としてしか
    /// 表現できない。本メソッドは [`Self::launch_tiled_bias_act_f32`]
    /// と同一のカーネル・同一の境界検証ロジックを、`w_dev`／`bias_dev`
    /// のみ `CudaView`（オフセット付き部分ビュー）で受け取る形へ
    /// 変えたオーバーロードであり、`a_dev`／`c_dev`（毎ステップ新規
    /// upload/確保するため常に全体バッファ）は従来どおり
    /// `&CudaSlice<f32>` のまま。
    ///
    /// **配置非依存化（イシュー #1352）**: `a_dev`／`w_dev`／`bias_dev`／
    /// `c_dev` は `crate::memory::CudaArg`／`CudaArgMut` を受け取る
    /// （device-only／managed の両配置を同一カーネル・同一起動 config で
    /// 扱う。`crate::memory` モジュール冒頭コメント「配置（managed 拡張）」
    /// 参照）。可視性を `pub` から `pub(crate)` へ引き下げる（本クレート
    /// `backend-cuda` は CLAUDE.md 「唯一のサポートされる公開 API 面は
    /// `facade`」の定義上「内部クレート」であり、`fandhe_ai_backend_cuda::
    /// CudaGemm` を直接使う外部利用は想定契約外のため、公開 API 非破壊の
    /// 対象外と判断する。唯一の呼び出し元 `ops.rs::
    /// CudaBackendOps::gemm_resident_rhs`／`linear_forward_device` を
    /// 本イシューで同時に更新する）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_tiled_bias_act_f32_resident(
        &self,
        a_dev: &CudaArg<'_>,
        w_dev: &CudaArg<'_>,
        bias_dev: Option<&CudaArg<'_>>,
        act_relu: bool,
        c_dev: &mut CudaArgMut<'_>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), CudaError> {
        validate_gemm_dims(a_dev.len(), w_dev.len(), m, n, k)?;
        validate_tiled_k_bound(k)?;
        validate_output_len(c_dev.len(), m, n)?;
        if let Some(bias_dev) = bias_dev
            && bias_dev.len() != n as usize
        {
            return Err(CudaError::InvalidElementwiseShape {
                detail: format!(
                    "bias length mismatch: expected {n} (n), actual {}",
                    bias_dev.len()
                ),
            });
        }

        let cfg = tiled_f32_launch_config(m, n);
        let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);
        let act_i: i32 = if act_relu { 1 } else { 0 };

        BIAS_ACT_FUSED_LAUNCH_COUNT.with(|c| c.set(c.get() + 1));

        // has_bias == 0 の場合のダミー引数には `a_dev` を再利用する
        // （カーネルは `has_bias == 0` の場合この引数を読まないため、
        // 配置・形状の不一致は問題にならない。`CudaArg::push` は `&self`
        // のみを取り消費しないため、`a_dev` を 2 回 push しても安全）。
        let has_bias: i32 = if bias_dev.is_some() { 1 } else { 0 };
        let bias_arg = bias_dev.unwrap_or(a_dev);

        // SAFETY: `launch_tiled_bias_act_f32` と同一の根拠（`a_dev`／
        // `w_dev`／`bias_dev`／`c_dev` は呼び出し元〈`DeviceBufferView::new`〉
        // が offset+numel の範囲検査を済ませたバッファ）。`CudaArg`／
        // `CudaArgMut` は配置（`Device`／`Managed`）ごとに異なる
        // cudarc 型へ委譲するのみで、カーネル本体・境界チェック（REQ-8）
        // ・起動 config は配置に依らず完全に共有する。
        unsafe {
            let mut builder = self.stream.launch_builder(&self.tiled_bias_act_f32);
            a_dev.push(&mut builder);
            w_dev.push(&mut builder);
            bias_arg.push(&mut builder);
            c_dev.push(&mut builder);
            builder
                .arg(&m_i)
                .arg(&n_i)
                .arg(&k_i)
                .arg(&has_bias)
                .arg(&act_i)
                .launch(cfg)?;
        }
        // 非同期投入契約（#1013）。完了保証は呼び出し元の次の同期点
        // （`download_f32`／`MemoryOps::download`／明示 `synchronize`）へ
        // 委ねる（設計文書 §3〜§4）。
        Ok(())
    }

    /// [`Self::launch_tiled_f32`] の常駐ビュー版（イシュー #1023「R3」）。
    /// `Op::LinearResident` の VJP（`fandhe_ai_autodiff::grad`）が
    /// `d_input^T = w @ g^T` を計算する際、`w`（連結バッファ内の部分
    /// ビュー）を `a_dev` 位置へ渡すために使う。[`Self::
    /// launch_tiled_bias_act_f32_resident`] と同じ理由で `a_dev` のみ
    /// `CudaView`、`b_dev`／`c_dev` は毎回新規 upload/確保される全体
    /// バッファのまま `&CudaSlice<f32>`。
    ///
    /// A（`a`）は [`BasedArg`]（ビューと「確保先頭からの要素 offset」を一体で保持する型。#4573）。
    /// `a.base_offset()` は `select_tiled_f32_kernel` の cp.async 経路選択にのみ使う
    /// （codex-review P0／Cursor Bugbot High 指摘・PR #1164 の経緯: `CudaView` は cudarc 側で
    /// ポインタフィールドが非公開のためビュー自身から整列を検査できない。従来は呼び出し元が offset を
    /// 別引数で自己申告していたが、#4573 で [`BasedArg`] へ寄せ、ビューと offset が食い違う経路を型で
    /// 閉じた）。offset が 4 要素の倍数でない場合は cp.async 16 バイト整列制約
    /// （`tiled_pipeline_offset_aligned`）を満たさないため常に classic 版へ fail-closed に
    /// フォールバックする。`validate_gemm_dims` 等の既存境界検証には影響しない。
    ///
    /// **可視性は `pub(crate)` に限定する**（PR #1164: 検証不能な外部入力では選択できないことを
    /// 型システムで保証する。REQ-8 の手動境界チェック省略禁止）。[`BasedArg`] は確保そのもの
    /// （[`BasedArg::storage`]・[`BasedArg::whole`]・[`BasedArg::head`]）か既存 based ビューの
    /// `sub` からしか作れないため、呼び出し元が offset だけを偽ることはできない。B 側（`b_dev`）の
    /// 整列は従来どおり呼び出し元が保証する（dinput の staging・Conv の `check_conv_backward_g_alignment`）。
    ///
    /// **配置非依存化（イシュー #1352）**: `a_dev`／`b_dev`／`c_dev` は
    /// [`CudaArg`]／[`CudaArgMut`] を受け取る（`launch_tiled_bias_act_f32_resident`
    /// ドキュメンテーションコメントと同じ理由・同じ公開範囲判断）。
    pub(crate) fn launch_tiled_f32_resident(
        &self,
        a: &BasedArg<'_>,
        b_dev: &CudaArg<'_>,
        c_dev: &mut CudaArgMut<'_>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), CudaError> {
        // #4573: A はビューと確保先頭からの offset を一体で保持する [`BasedArg`]。offset を別引数で
        // 自己申告する経路を型で閉じた（以降の本体は従来と同一）。
        let a_dev = a.arg();
        let a_offset = a.base_offset();
        validate_gemm_dims(a_dev.len(), b_dev.len(), m, n, k)?;
        validate_tiled_k_bound(k)?;
        validate_output_len(c_dev.len(), m, n)?;

        // イシュー #1137・#1164: `launch_tiled_f32` と同じ選択
        // （`CudaView` 引数も両カーネルとも `(a, b, c, m, n, k)` シグ
        // ネチャで同一のため launch_builder の差し替えのみで済む）に
        // `a_offset` の整列検査を追加する。
        let (func, cfg) = self.select_tiled_f32_kernel(a_offset, m, n, k);
        let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

        // SAFETY: `launch_tiled_f32` と同一の根拠。`CudaArg`／`CudaArgMut`
        // は配置ごとの cudarc 型へ委譲するのみでカーネル本体・境界チェック
        // （REQ-8）は配置に依らず共有する。
        unsafe {
            let mut builder = self.stream.launch_builder(func);
            a_dev.push(&mut builder);
            b_dev.push(&mut builder);
            c_dev.push(&mut builder);
            builder.arg(&m_i).arg(&n_i).arg(&k_i).launch(cfg)?;
        }
        // #4621: 常駐 A 経路（`gemm_device` 等）の本体起動も数える（成功後のみ）。
        diag_count_kernel_launch();
        // 非同期投入契約（#1013）。完了保証は呼び出し元の次の同期点
        // （`download_f32`／`MemoryOps::download`／明示 `synchronize`）へ
        // 委ねる（設計文書 §3〜§4）。
        Ok(())
    }

    /// [`Self::launch_tiled_f32_resident`] の NT 版（イシュー #1214）:
    /// `b`（`bt_dev`）が転置格納（`ops.rs::CudaBackendOps::gemm_resident_lhs`
    /// が呼ぶ `dense_transposed_view(b)` が `Some` を返す場合）である
    /// `Op::LinearResident` の d_input（`w @ gᵀ`）を、`b` を
    /// `Tensor::contiguous()` の再パックコピー（`MemoryOps::upload`）を
    /// 経由せず、`bt_dev`（転置元 storage を直接 H2D 転送した生バッファ。
    /// 論理形状 `[n,k]` 行優先）を GPU 側 smem 転置カーネルで標準
    /// `[k,n]` へ変換してから起動する。`a_dev`（`w`）は
    /// [`Self::launch_tiled_f32_resident`] と同じくデバイス常駐 `CudaView`
    /// のまま渡す（この呼び出し元は `w` を毎回 upload し直さないため）。
    ///
    /// `a`（[`BasedArg`]。`a.base_offset()` は `select_tiled_f32_kernel` の cp.async 整列判定用）の
    /// 意味・可視性制約（`pub(crate)` に限定する理由）は
    /// [`Self::launch_tiled_f32_resident`] のドキュメンテーションコメント
    /// と同一。
    ///
    /// 戻り値の `PooledCudaHandle<f32>`（`b_std`。転置カーネルの出力
    /// バッファ）は**呼び出し元が保持し続けなければならない**（advisor
    /// 指摘）: `PooledCudaHandle::Drop` はプールへの返却（`release_cached`
    /// 経由の実解放時は `cuMemFree` 相当）を伴い、本メソッド自体は
    /// 非同期投入のみで完了を待たないため、`b_std` をこの関数内で drop
    /// すると GEMM カーネルの実行完了前にバッファが再利用・解放されうる
    /// （単一ストリームの FIFO 順序保証により実際には安全な可能性が高い
    /// が、これは検証されていない暗黙の前提であり明示的に握る）。呼び出し
    /// 元は本ハンドルを次の同期点（`readback`／`MemoryOps::download`／
    /// 明示 `synchronize`）まで生存させること（`run_tiled_f32_nt`／
    /// `run_tiled_f32_tn` は関数内で readback まで完結するため同様の問題
    /// はない）。
    ///
    /// `a_dev`（イシュー #1352 で [`CudaArg`] 化）は `w`（`DeviceParamStore`
    /// 常駐）の部分ビューであり配置（device-only／managed）を選ばないが、
    /// `bt_dev`／`c_dev` は呼び出し元（`ops.rs::gemm_resident_lhs` の NT
    /// 分岐）が `CudaMemory`（`crate::placement` 対応）を経由せず
    /// `device.stream().clone_htod`／`alloc_zeros` を直接呼ぶため、常に
    /// device-only 配置（`CudaSlice`）のまま。本イシューはこの NT
    /// 分岐自体の managed 化を対象としない（`docs/backend-cuda-managed-
    /// placement-decision.md` スコープ外事項）。
    pub(crate) fn launch_tiled_f32_resident_nt(
        &self,
        a: &BasedArg<'_>,
        bt_dev: &CudaSlice<f32>,
        c_dev: &mut CudaSlice<f32>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<PooledCudaHandle<f32>, CudaError> {
        // #4573: A はビューと offset を一体で保持する [`BasedArg`]（自己申告 offset を廃止）。
        let a_dev = a.arg();
        let a_offset = a.base_offset();
        validate_gemm_dims(a_dev.len(), bt_dev.len(), m, n, k)?;
        validate_tiled_k_bound(k)?;
        validate_output_len(c_dev.len(), m, n)?;

        // `bt_dev`（論理形状 [n,k] 行優先）を転置して標準 `b`（[k,n]
        // 行優先）を得る（`Self::transpose_to_pooled` ドキュメンテーション
        // コメント参照）。
        let b_std = self.transpose_to_pooled(bt_dev, n, k)?;

        let (func, cfg) = self.select_tiled_f32_kernel(a_offset, m, n, k);
        let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

        // SAFETY: `launch_tiled_f32_resident` と同一の根拠。`b_std` は
        // 転置カーネルの出力として上記で構築済みの k*n 要素バッファ。
        unsafe {
            let mut builder = self.stream.launch_builder(func);
            a_dev.push(&mut builder);
            builder
                .arg(&b_std.as_view())
                .arg(c_dev)
                .arg(&m_i)
                .arg(&n_i)
                .arg(&k_i)
                .launch(cfg)?;
        }
        // #4621: NT 版も同じ類型として本体起動を数える（成功後のみ）。
        diag_count_kernel_launch();
        // 非同期投入契約（#1013）。完了保証は呼び出し元の次の同期点
        // （`download_f32`／`MemoryOps::download`／明示 `synchronize`）へ
        // 委ねる（設計文書 §3〜§4）。`b_std` は上記 SAFETY コメントの
        // とおり呼び出し元が同期点まで保持する契約のため、ここでは
        // drop せずそのまま返す。
        Ok(b_std)
    }

    /// デバイス常駐済みの A/B/C バッファに対して WMMA(TF32) カーネルを
    /// 起動し、完了を待つ（[`Self::launch_tiled_f32`] と同じ「GPU 実行
    /// のみ」契約）。`run_wmma_tf32` と同一の 3 段選択ロジック（staged →
    /// opt → 基本）を用いる（イシュー #500 で staged 選択を追加）。
    /// 呼び出し元は事前に `run_wmma_tf32` を 1 回 probe 実行して可用性を
    /// 確認している前提だが（`cuda_floor_bench.rs::measure_wmma_tf32`
    /// 参照）、本関数自体は safe な公開 API のため、選択される経路
    /// （staged／opt／基本）ごとに必要な `k` 境界検証
    /// （`validate_wmma_tf32_staged_k_bound`／
    /// `validate_wmma_tf32_opt_k_bound`／`validate_wmma_tf32_k_bound`）
    /// とデバイスバッファ長検証を呼び出し元の事前検証に依存せず自前で行う
    /// （PR #349 codex-review 指摘 P0。[`Self::launch_tiled_f32`] の
    /// ドキュメンテーションコメント参照）。
    pub fn launch_wmma_tf32(
        &self,
        a_dev: &GuardedSlice<f32>,
        b_dev: &GuardedSlice<f32>,
        c_dev: &mut GuardedSlice<f32>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), CudaError> {
        validate_gemm_dims(a_dev.as_raw().len(), b_dev.as_raw().len(), m, n, k)?;
        validate_output_len(c_dev.as_raw().len(), m, n)?;
        let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

        // codex-review P0 指摘対応（PR #1390 是正）: `Self::with_driver_call`
        // 参照。
        //
        // SAFETY: run_wmma_f32_kernel／run_wmma_tf32_opt_kernel／
        // run_wmma_tf32_staged_kernel と同一の根拠。カーネル引数は
        // 上記・各分岐内で検証済みの m/n/k と 1:1 対応し、カーネル内の
        // 手動境界チェック（REQ-8）と合わせて OOB 読み書きが起きない
        // 根拠とする。
        self.with_driver_call(|| {
            if let Some(func) = self
                .wmma_tf32_staged
                .as_ref()
                .filter(|_| wmma_tf32_staged_alignment_ok(n, k))
            {
                validate_wmma_tf32_staged_k_bound(k)?;
                // イシュー #856: run_wmma_tf32 と同じサイズ条件付き swizzle
                // 選択（`should_launch_wmma_tf32_staged_swizzle`）を適用する。
                let kernel = if self.should_launch_wmma_tf32_staged_swizzle(m, n, k) {
                    self.wmma_tf32_staged_swizzle.as_ref().unwrap_or(func)
                } else {
                    func
                };
                let cfg = wmma_tf32_staged_launch_config(m, n);
                unsafe {
                    self.stream
                        .launch_builder(kernel)
                        .arg(a_dev.as_raw())
                        .arg(b_dev.as_raw())
                        .arg(c_dev.as_raw_mut())
                        .arg(&m_i)
                        .arg(&n_i)
                        .arg(&k_i)
                        .launch(cfg)?;
                }
            } else if let Some(func) = self.wmma_tf32_opt.as_ref() {
                validate_wmma_tf32_opt_k_bound(k)?;
                let cfg = wmma_tf32_opt_launch_config(m, n);
                unsafe {
                    self.stream
                        .launch_builder(func)
                        .arg(a_dev.as_raw())
                        .arg(b_dev.as_raw())
                        .arg(c_dev.as_raw_mut())
                        .arg(&m_i)
                        .arg(&n_i)
                        .arg(&k_i)
                        .launch(cfg)?;
                }
            } else if let Some(func) = self.wmma_tf32.as_ref() {
                validate_wmma_tf32_k_bound(k)?;
                let cfg = wmma_tf32_launch_config(m, n);
                unsafe {
                    self.stream
                        .launch_builder(func)
                        .arg(a_dev.as_raw())
                        .arg(b_dev.as_raw())
                        .arg(c_dev.as_raw_mut())
                        .arg(&m_i)
                        .arg(&n_i)
                        .arg(&k_i)
                        .launch(cfg)?;
                }
            } else {
                return Err(CudaError::WmmaUnavailable {
                    detail: "WMMA(TF32) kernel unavailable (neither opt nor basic kernel \
                             loaded); launch_wmma_tf32 called without a prior successful \
                             run_wmma_tf32 probe"
                        .to_string(),
                });
            }
            // 非同期投入契約（#1013）。完了保証は呼び出し元の次の同期点
            // （`download_f32`／`MemoryOps::download`／明示 `synchronize`）へ
            // 委ねる（設計文書 §3〜§4）。
            Ok(())
        })
    }

    /// C（f32）をデバイス→ホストへ転送する（[`Self::upload_f32`] と同じ
    /// 理由で公開する。tiled f32・WMMA(TF32) で共有）。
    ///
    /// 同期点（#1013）: 常駐 `launch_*` は非同期投入のみで完了を待たない
    /// ため、本関数が readback ヘルパー経由で完了を確定する。
    pub fn download_f32(&self, c_dev: &GuardedSlice<f32>) -> Result<Vec<f32>, CudaError> {
        // codex-review P0 指摘対応（PR #1390 是正）: `Self::with_driver_call`
        // 参照。`GuardedSlice::as_raw` は `launch_tiled_f32` ドキュメンテー
        // ションコメント参照。
        self.with_driver_call(|| crate::memory::readback(&self.stream, c_dev.as_raw()))
    }

    /// ストリームの完了を明示的に待つ（イシュー #1013）。
    ///
    /// `launch_*`（常駐 API）が非同期投入のみに契約変更されたことで、
    /// D2H を伴わない計測区間（`examples/cuda_floor_bench.rs` 等の
    /// 「GPU 実行 + 完了待ち」を PyTorch 参照計測と同一境界で比較する
    /// マイクロベンチ）が完了保証を失った。本関数はその計測境界を
    /// 明示的に復元するための公開 API であり、本番ディスパッチ
    /// （`ops.rs`）からは呼ばれない。
    pub fn synchronize(&self) -> Result<(), CudaError> {
        // codex-review P0 指摘対応（PR #1390 是正）: `Self::with_driver_call`
        // 参照。
        self.with_driver_call(|| Ok(self.stream.synchronize()?))
    }

    /// `h2d_staging`（イシュー #1585・H2D pinned staging。opt-in・既定
    /// OFF）の全エントリを破棄し、解放したバイト数を返す
    /// （[`crate::memory::CudaMemory::release_h2d_staging`] と同一契約の
    /// `CudaGemm` 版。page-locked メモリ〈`Pinned` 種〉はホスト RAM を
    /// 固定するため、長時間常駐する `CudaGemm` インスタンスに対しても
    /// 明示解放手段を提供する必要がある。Cursor Bugbot 指摘: `CudaGemm`
    /// のインスタンス単位キャッシュには本メソッド追加以前、解放手段が
    /// 一切存在せず、`CudaMemory::release_h2d_staging` からも到達
    /// できなかった〈別インスタンスのフィールドのため〉）。フラグ OFF
    /// でも呼び出し自体は安全（`h2d_staging` が空のまま `0` を返す）。
    pub fn release_h2d_staging(&self) -> u64 {
        match self.h2d_staging.lock() {
            Ok(mut guard) => guard.release_all(),
            Err(poisoned) => poisoned.into_inner().release_all(),
        }
    }
}

// =====================================================================
// TMA（cp.async.bulk.tensor）ロード経路 Stage 1（イシュー #1975・設計
// docs/backend-cuda-tma-gemm-load-design.md）。全項目 `internal-diagnostics`
// feature 限定の opt-in API（既定ビルドの公開 API 面には一切現れない。
// [`compile_tiled_pipeline_persistent_variant`] と同じ公開面ゲート方針。
// `kernels_tiled_pipeline.rs`「TMA」節と対）。
// =====================================================================
#[cfg(feature = "internal-diagnostics")]
mod tma_tiled_pipeline {
    use std::ffi::c_void;
    use std::sync::Arc;

    use cudarc::driver::sys::{
        self, CUtensorMap, CUtensorMapDataType, CUtensorMapFloatOOBfill, CUtensorMapInterleave,
        CUtensorMapL2promotion, CUtensorMapSwizzle,
    };
    use cudarc::driver::{CudaFunction, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};

    use crate::device::CudaDevice;
    use crate::error::CudaError;
    use crate::kernels_tiled_pipeline::{self, TmaRowMap, TmaSwizzleA};
    use crate::kernels_tiled_pipeline_128x64;
    use crate::memory::GuardedSlice;
    use crate::module_cache::load_function_cached;
    use crate::nvrtc::CompiledDims;

    use super::{
        CudaGemm, TiledPipelineTile, tiled_pipeline_alignment_ok, tiled_pipeline_launch_config,
        validate_gemm_dims, validate_output_len, validate_tiled_pipeline_k_bound,
    };

    /// `cuTensorMapEncodeTiled`（driver API）が書き込む `CUtensorMap` の
    /// `DeviceRepr` ラッパー（カーネル引数として渡すための newtype。
    /// `tests/tma_probe_real_device.rs::TensorMapArg` と同一パターン）。
    #[repr(transparent)]
    pub(super) struct TensorMapArg(pub(super) CUtensorMap);

    // SAFETY: `DeviceRepr` はマーカートレイトで、`CUtensorMap` は
    // `#[repr(C)]`（`cuda-13000` feature。cudarc-0.19.8 実測値。
    // `tests/tma_probe_real_device.rs` 冒頭コメント参照）の POD 型。
    // driver が書き込む不透明な `opaque: [u64; 16]` を Rust 側で解釈する
    // ことはなく、そのままカーネル引数としてバイト列を渡すのみ。
    unsafe impl cudarc::driver::DeviceRepr for TensorMapArg {}

    /// [`encode_tensor_map_2d_f32`] へ渡す 2D テンソル記述（内部専用）。
    /// `global_rows`/`global_cols` はテンソル要素次元（行主導）、
    /// `box_rows`/`box_cols` は 1 回の TMA 転送で扱うタイルの要素次元。
    /// `crate::kernels_tiled_pipeline`「TMA」節の座標系（要素座標・
    /// 内側次元先行）と対応させ、`globalDim`/`boxDim` はいずれも
    /// `[cols, rows]`（内側＝列方向が第 0 要素）の順で構築する。
    struct TmaBoxSpec {
        global_rows: u32,
        global_cols: u32,
        box_rows: u32,
        box_cols: u32,
        swizzle: CUtensorMapSwizzle,
    }

    impl TmaBoxSpec {
        /// ゼロ次元（`global_rows`/`global_cols`/`box_rows`/`box_cols`
        /// のいずれかが 0）を拒否する（`cuTensorMapEncodeTiled` 自身が
        /// ゼロ次元を受理しないため、事前に型付きエラーで fail-closed
        /// 拒否する。呼び出し元は `m == 0 || n == 0 || k == 0` を
        /// 別途早期 return 済みのため、通常経路では発火しない防御的
        /// 検査）。
        fn validate(&self) -> Result<(), CudaError> {
            if self.global_rows == 0
                || self.global_cols == 0
                || self.box_rows == 0
                || self.box_cols == 0
            {
                return Err(CudaError::InvalidShape {
                    detail: format!(
                        "TmaBoxSpec must not have a zero dimension: global=({}, {}) box=({}, {})",
                        self.global_rows, self.global_cols, self.box_rows, self.box_cols
                    ),
                });
            }
            Ok(())
        }
    }

    /// `global_dev`（row-major・f32・`global_cols` 行ストライド要素数）に
    /// 対する `TmaBoxSpec` の `CUtensorMap` を `stream` 上で生成する
    /// （REQ-8・A03: テンソルマップは本関数の検証済み `spec` からのみ
    /// 生成し、外部入力文字列は一切連結しない）。
    ///
    /// OOB fill は常に `NONE`（`cp.async` 版のゼロ充填と対応する契約。
    /// `NAN_REQUEST_ZERO_FMA` は NaN を書くため bit 同一契約と両立しない。
    /// 設計 doc §2「調査で確定した事実」参照）。interleave／L2 promotion
    /// は `NONE`（既存プローブと同じ最小構成）。
    ///
    /// # SAFETY
    ///
    /// `cuTensorMapEncodeTiled` は driver API の FFI 呼び出し。呼び出し元
    /// （[`CudaGemm::launch_tiled_pipeline_tma_f32`]）が満たす事前条件を
    /// 前提とする（イシュー #2038 是正: 以前は下記のうち (1)(2) の根拠を
    /// 誤って `_sync_guard` へ帰属させていたが、`_sync_guard` は
    /// ストリーム順序の保証のみでサイズ・整列には無関係）:
    /// - `tensor_map`: スタック上の `CUtensorMap`（書き込み先。関数内で
    ///   全フィールドを埋める契約）。
    /// - `globalAddress`: `global_dev` の device pointer
    ///   （`DevicePtr::device_ptr` 経由。`tests/tma_probe_real_device.rs`
    ///   の既存プローブと同一の取得パターン）。
    ///   1. **サイズ整合**（`globalDim`/`globalStrides` が `global_dev` の
    ///      要素数と整合すること）は呼び出し元が同一の `CudaSlice`
    ///      （`a_dev.as_raw()`／`b_dev.as_raw()`）に対し `validate_gemm_dims`
    ///      を先行実行して `a_len == m*k`・`b_len == k*n` を保証済みで
    ///      あることに由来する（A spec の `(global_rows=m, global_cols=k)`・
    ///      B spec の `(global_rows=k, global_cols=n)` がそれぞれ対応）。
    ///   2. **行ストライド整列**（16 バイト整列。TMA の要求）は呼び出し元
    ///      が同じく先行実行する `tiled_pipeline_alignment_ok(n, k)`
    ///      （`n % 4 == 0 && k % 4 == 0`）により
    ///      `global_strides = global_cols * 4` バイトが 16 の倍数となる
    ///      ことに由来する。
    ///   3. **先頭ポインタ整列**は `GuardedSlice::as_raw()` が割当全体の
    ///      `CudaSlice`（`cuMemAlloc` 由来・256 バイト以上整列。
    ///      `tiled_pipeline_offset_aligned` の doc 参照）を返し、本関数は
    ///      オフセット付きビューを一切受け取らないことに由来する。
    /// - `global_dev: &CudaSlice<f32>` という共有借用そのものが、この
    ///   FFI 呼び出しの間 `global_dev` の指すデバイスメモリ領域が生存する
    ///   ことを保証する。
    /// - `_sync_guard`（`SyncOnDrop`。`device_ptr` の戻り値）はストリーム
    ///   順序の保証（未完了 write の待機・完了後の read イベント記録）
    ///   のみを担い、encode 呼び出しが完了するまで同じスコープに保持する
    ///   （サイズ・整列とは無関係。cudarc 0.19.8
    ///   `CudaSlice::device_ptr` 実装参照）。
    /// - `spec.validate()`（ゼロ次元の fail-closed 拒否）は
    ///   `cuTensorMapEncodeTiled` がゼロ次元を受理しないことへの防御で
    ///   あり、上記 1〜3 のサイズ・整列根拠とは別の契約。
    /// - `globalDim`/`globalStrides`/`boxDim`/`elementStrides`: すべて
    ///   スタック上の配列で FFI 呼び出しの間だけ生存すればよい。
    fn encode_tensor_map_2d_f32(
        stream: &CudaStream,
        global_dev: &cudarc::driver::CudaSlice<f32>,
        spec: &TmaBoxSpec,
    ) -> Result<TensorMapArg, CudaError> {
        spec.validate()?;

        let mut tensor_map = TensorMapArg(CUtensorMap { opaque: [0u64; 16] });
        let global_dim: [u64; 2] = [spec.global_cols as u64, spec.global_rows as u64];
        let global_strides: [u64; 1] =
            [(spec.global_cols as u64) * (std::mem::size_of::<f32>() as u64)];
        let box_dim: [u32; 2] = [spec.box_cols, spec.box_rows];
        let element_strides: [u32; 2] = [1, 1];

        let (global_ptr, _sync_guard) = global_dev.device_ptr(stream);
        // SAFETY: 関数 doc comment（上記 `# SAFETY` 節）の根拠をこの
        // 呼び出しへ適用する（イシュー #2038 是正: 根拠の帰属を出所ごとに
        // 分離。以前は下記の要素すべてを `_sync_guard` へ誤帰属していた）。
        // `tensor_map.0` は直前で確保したスタック上の `CUtensorMap`
        // （`cuTensorMapEncodeTiled` が全フィールドを書く契約の書き込み
        // 先）。`global_ptr` は `global_dev` の device pointer で、
        // `global_dim`／`global_strides` との整合（サイズ）は呼び出し元
        // `launch_tiled_pipeline_tma_f32` が先行実行する
        // `validate_gemm_dims` に、16 バイト行ストライド整列は同じく
        // 呼び出し元が先行実行する `tiled_pipeline_alignment_ok(n, k)` に、
        // 先頭ポインタ整列は `GuardedSlice::as_raw()` が返す割当全体の
        // `CudaSlice`（オフセットビューではない）にそれぞれ由来する
        // （関数 doc `# SAFETY` 節の 1〜3 参照）。`global_dev: &CudaSlice<f32>`
        // という共有借用自体がこの呼び出しの間の生存を保証し、
        // `_sync_guard`（`SyncOnDrop`。この unsafe 呼び出しが完了するまで
        // 同じスコープに生存させる）はストリーム順序のみを担う。
        // `spec.validate()` 済みの `spec` はゼロ次元を fail-closed 拒否済み
        // （`cuTensorMapEncodeTiled` 自身がゼロ次元を受理しないための防御。
        // サイズ・整列根拠ではない）。`global_dim`／`global_strides`／
        // `box_dim`／`element_strides` はいずれも直前でスタック上に構築
        // した配列で、この FFI 呼び出しの間だけ生存すれば足りる。
        unsafe {
            sys::cuTensorMapEncodeTiled(
                &mut tensor_map.0 as *mut CUtensorMap,
                CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
                2,
                global_ptr as *mut c_void,
                global_dim.as_ptr(),
                global_strides.as_ptr(),
                box_dim.as_ptr(),
                element_strides.as_ptr(),
                CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
                spec.swizzle,
                CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
            )
        }
        .result()?;
        Ok(tensor_map)
    }

    /// [`CudaGemm::compile_tiled_pipeline_tma_variant`] が返す、コンパイル
    /// 済み TMA 版カーネル（[`kernels_tiled_pipeline::gemm_tiled_pipeline_
    /// tma_f32`] 相当）のハンドル。`swizzle` はコンパイル時に埋め込んだ
    /// `TP_TMA_SWZ_A_MODE`（[`TmaSwizzleA`]）を保持し、テンソルマップ
    /// 生成時の `CUtensorMapSwizzle` 選択と一致させる（マップ側と
    /// カーネル側の swizzle 設定が食い違うと、カーネルが誤った物理配置を
    /// 読むため）。
    ///
    /// イシュー #3214: `tile`（64×64／128×64）と `rows`（スレッド→行割り当て
    /// 腕。[`TmaRowMap`]）も保持する。tensor map の box 寸法・grid・カーネル
    /// 側 `TP_*` マクロがタイルで食い違うと範囲外 TMA 転送や誤った行の読みに
    /// なるため、[`CudaGemm::prepare_tiled_pipeline_tma_maps`]／
    /// [`CudaGemm::launch_tiled_pipeline_tma_f32_prepared`] はこれらの一致を
    /// fail-closed に検査する。
    pub struct TmaTiledPipelineFunction {
        func: CudaFunction,
        context_ptr: usize,
        swizzle: TmaSwizzleA,
        tile: TiledPipelineTile,
        rows: TmaRowMap,
    }

    /// [`TmaTiledPipelineMaps`] が保持する準備結果の種別。`m == 0 ||
    /// n == 0`（カーネル起動自体が no-op）・`k == 0`（テンソルマップの
    /// ゼロ次元は `cuTensorMapEncodeTiled` へ渡せないため構築不能）は
    /// テンソルマップを生成しない特別扱いが要る（既存
    /// [`CudaGemm::launch_tiled_pipeline_tma_f32`] の早期 return 契約と
    /// 同じ分岐。分岐先は [`CudaGemm::launch_tiled_pipeline_tma_f32_
    /// prepared`] 側で解釈する）。
    enum TmaTiledPipelineMapsKind {
        /// `m == 0 || n == 0`: 起動時に `c_dev` へ一切書き込まない
        /// （既存契約と同一。要素数 0 のため無害）。
        NoOp,
        /// `k == 0`: 起動時に `c_dev` を明示的に `memset_zeros` する
        /// （既存契約「+0.0 を store する」の代替。既存ドキュメンテーション
        /// コメント参照）。
        ZeroK,
        /// 通常経路: 事前 encode 済みのテンソルマップ。`CUtensorMap` は
        /// 128 バイトの opaque 配列（`a_map`/`b_map` の 2 個で 256 バイト）
        /// のため、`NoOp`/`ZeroK`（0 バイト）との enum サイズ差を
        /// clippy（`large_enum_variant`）が指摘する。`Box` で間接化し、
        /// `#[allow]` を使わずに解消する。
        Ready(Box<(TensorMapArg, TensorMapArg)>),
    }

    /// [`CudaGemm::prepare_tiled_pipeline_tma_maps`] が返す準備結果
    /// （イシュー #1976 ゲート C「純カーネル時間」計測区間の統一が目的。
    /// `encode_tensor_map_2d_f32` はストリーム順序上の待機・`SyncOnDrop`
    /// によるイベント記録を伴う driver 接触を行うため、これを計測
    /// ループの外〈本構造体を構築する 1 回のみ〉へ切り出し、計測
    /// ループ内は [`CudaGemm::launch_tiled_pipeline_tma_f32_prepared`]
    /// のカーネル起動のみにする）。**本番既定経路（`CudaGemm::new`）は
    /// 本型を一切生成しない**（`TmaTiledPipelineFunction` と同じ
    /// `internal-diagnostics` feature 限定・opt-in API）。
    ///
    /// `a_dev`/`b_dev` を借用（`'a` ライフタイム）で保持することで、
    /// テンソルマップが指す先のデバイスバッファが
    /// [`CudaGemm::launch_tiled_pipeline_tma_f32_prepared`] 呼び出しの
    /// 間ずっと生存することを型で保証する（マップが指すアドレスが
    /// 解放済みバッファを指す use-after-free をコンパイル時に防ぐ）。
    pub struct TmaTiledPipelineMaps<'a> {
        kind: TmaTiledPipelineMapsKind,
        a_dev: &'a GuardedSlice<f32>,
        b_dev: &'a GuardedSlice<f32>,
        dims: (u32, u32, u32),
        context_ptr: usize,
        swizzle: TmaSwizzleA,
        tile: TiledPipelineTile,
        rows: TmaRowMap,
    }

    /// `swizzle` 腕ごとに一意な `CudaKernelDescriptor` ラベルを返す
    /// （[`crate::module_cache::load_function_cached`] のキャッシュキーの
    /// 一部として使われるため、腕ごとに異なる文字列を返す契約が必須。
    /// 同一ラベルを 2 腕に割り当てるとモジュールキャッシュが衝突し、
    /// 片方の腕が誤って他方のコンパイル済みカーネルを再利用してしまう）。
    /// `match` を網羅にしているのは、[`TmaSwizzleA`] へ新規 variant を
    /// 追加した際にラベル未定義のままコンパイルが通ってしまう事故を
    /// コンパイルエラーで検出するため（イシュー #2038。文字列リテラル
    /// 自体は [`CudaGemm::compile_tiled_pipeline_tma_variant`] の既存
    /// 挙動から変更しない）。
    fn tma_descriptor_label(swizzle: TmaSwizzleA) -> &'static str {
        match swizzle {
            TmaSwizzleA::None => "tiled_pipeline_f32_tma_variant_none",
            TmaSwizzleA::B64 => "tiled_pipeline_f32_tma_variant_b64",
        }
    }

    /// 128×64 TMA 版（イシュー #3214）の腕ごとに一意な descriptor ラベル。
    /// [`tma_descriptor_label`] と同じ理由（モジュールキャッシュ衝突回避）で
    /// `match` を網羅にする。64×64 版のラベルとも重複させない。
    fn tma_descriptor_label_128x64(rows: TmaRowMap) -> &'static str {
        match rows {
            TmaRowMap::Contiguous => "tiled_pipeline_f32_tma_128x64_variant_contiguous",
            TmaRowMap::Strided => "tiled_pipeline_f32_tma_128x64_variant_strided",
        }
    }

    /// TMA の前提（compute capability 9.0 以上）を検査する（64×64／128×64
    /// 共通。NVRTC 自体は通る環境があり得るため実行前に fail-closed 拒否）。
    fn require_tma_capable(device: &CudaDevice) -> Result<(), CudaError> {
        let (major, minor) = device.compute_capability();
        if major < 9 {
            return Err(CudaError::TiledPipelineUnavailable {
                detail: format!(
                    "TMA (cp.async.bulk.tensor) requires compute capability >= 9.0; this \
                     device reports {major}.{minor} (arch={arch})",
                    arch = device.arch()
                ),
            });
        }
        Ok(())
    }

    impl CudaGemm {
        /// TMA 版カーネル（[`kernels_tiled_pipeline::tiled_pipeline_tma_
        /// f32_source`]）を `device` 上でコンパイルする（既定
        /// `kernels_tiled_pipeline::TP_DEFAULT_STAGES` 段数固定。任意
        /// 段数が必要な場合は将来 `_with_stages` 版を追加する想定。本
        /// issue のスコープでは既定段数のみ提供する）。
        ///
        /// compute capability 9.0 未満（TMA 命令の前提。sm_90/sm_121 等）
        /// の場合は `CudaError::TiledPipelineUnavailable` を返す
        /// （fail-closed。NVRTC 自体は失敗しない環境があり得るため、
        /// 実行前に明示的に拒否する）。
        ///
        /// **公開面ゲート**: `compile_tiled_pipeline_persistent_variant` と
        /// 同じ `internal-diagnostics` feature（既定 off）でゲートする。
        pub fn compile_tiled_pipeline_tma_variant(
            device: &CudaDevice,
            swizzle: TmaSwizzleA,
        ) -> Result<TmaTiledPipelineFunction, CudaError> {
            require_tma_capable(device)?;

            let source = kernels_tiled_pipeline::tiled_pipeline_tma_f32_source(swizzle);
            let descriptor_label = tma_descriptor_label(swizzle);
            let descriptor = crate::nvrtc::CudaKernelDescriptor::new_with_compiled_dims(
                descriptor_label,
                fandhe_ai_tensor_core::dispatch::GemmShape::new(0, 0, 0),
                kernels_tiled_pipeline::TP_BM,
                kernels_tiled_pipeline::TP_BN,
                kernels_tiled_pipeline::TP_BK,
                kernels_tiled_pipeline::TP_DEFAULT_STAGES,
                fandhe_ai_tensor_core::dispatch::DType::F32,
                CompiledDims::DYNAMIC_ALL,
            )?;
            let func =
                load_function_cached(device, descriptor, source, "gemm_tiled_pipeline_tma_f32")?;
            let context_ptr = Arc::as_ptr(device.context()) as usize;
            Ok(TmaTiledPipelineFunction {
                func,
                context_ptr,
                swizzle,
                tile: TiledPipelineTile::Bm64Bn64,
                rows: TmaRowMap::Contiguous,
            })
        }

        /// 128×64 TMA 版カーネル（イシュー #3214・Stage 2。候補 C1）を
        /// `device` 上でコンパイルする。本番 128×64 cp.async 版
        /// （[`Self::compile_tiled_pipeline_128x64_variant`]）と同じタイル・
        /// 同じ K 連鎖で、ロード段だけを TMA へ置き換えた派生。
        ///
        /// - `swizzle`: 128×64 では [`TmaSwizzleA::None`] のみ受理する。
        ///   `B64`（64B ハードウェア swizzle。周期 8 行）は、本番版が衝突回避に
        ///   使う `(row>>3)&3` 型の置換を表現できず、`(row>>1)&3` 仮説も
        ///   `row → row+8` で不変なため衝突する行を分けられない。黙って
        ///   `None` へ切り替えず `InvalidKernelConfig` で拒否する（fail-closed）。
        /// - `rows`: スレッド→行割り当て腕（[`TmaRowMap`]）。
        ///
        /// compute capability 9.0 未満は [`CudaError::TiledPipelineUnavailable`]。
        /// **公開面ゲート**: `internal-diagnostics` feature（既定 off）。本番
        /// 既定経路（`CudaGemm::new`・`select_tiled_f32_kernel`）は本メソッドを
        /// 一切呼ばない。本番結線は #3215 の A/B で ADOPT された後の別 PR。
        pub fn compile_tiled_pipeline_tma_128x64_variant(
            device: &CudaDevice,
            swizzle: TmaSwizzleA,
            rows: TmaRowMap,
        ) -> Result<TmaTiledPipelineFunction, CudaError> {
            if swizzle != TmaSwizzleA::None {
                return Err(CudaError::InvalidKernelConfig {
                    detail: format!(
                        "128x64 TMA kernel supports only TmaSwizzleA::None (got {swizzle:?}): \
                         the 64B hardware swizzle has a period of 8 rows and cannot separate \
                         the rows that conflict on shared-memory banks"
                    ),
                });
            }
            require_tma_capable(device)?;

            let source = kernels_tiled_pipeline::tiled_pipeline_tma_128x64_f32_source(rows);
            let descriptor = crate::nvrtc::CudaKernelDescriptor::new_with_compiled_dims(
                tma_descriptor_label_128x64(rows),
                fandhe_ai_tensor_core::dispatch::GemmShape::new(0, 0, 0),
                kernels_tiled_pipeline_128x64::TP128_BM,
                kernels_tiled_pipeline_128x64::TP128_BN,
                kernels_tiled_pipeline_128x64::TP128_BK,
                kernels_tiled_pipeline_128x64::TP128_DEFAULT_STAGES,
                fandhe_ai_tensor_core::dispatch::DType::F32,
                CompiledDims::DYNAMIC_ALL,
            )?;
            let func =
                load_function_cached(device, descriptor, source, "gemm_tiled_pipeline_tma_f32")?;
            let context_ptr = Arc::as_ptr(device.context()) as usize;
            Ok(TmaTiledPipelineFunction {
                func,
                context_ptr,
                swizzle,
                tile: TiledPipelineTile::Bm128Bn64,
                rows,
            })
        }

        /// TMA 版カーネル起動に先立ち、テンソルマップ（`CUtensorMap`）を
        /// 事前 encode する（イシュー #1976 ゲート C「純カーネル時間」の
        /// 計測区間統一が目的。`encode_tensor_map_2d_f32` はストリーム
        /// 順序上の待機・`SyncOnDrop` によるイベント記録を伴う driver
        /// 接触を行うため、これを [`Self::launch_tiled_pipeline_tma_f32_
        /// prepared`] の計測対象区間から切り出す）。
        ///
        /// ホスト側形状検証・context 一致検証は
        /// [`Self::launch_tiled_pipeline_persistent_f32`] と同一の理由・
        /// 同一の手順（`c_dev` は未確定のため `validate_output_len` は
        /// ここでは行わず、[`Self::launch_tiled_pipeline_tma_f32_
        /// prepared`] 側で `c_dev` を受け取った時点で検証する）。
        ///
        /// **`k == 0` はテンソルマップを構築しない**（`m == 0 || n == 0`
        /// の直後。既存 cp.async 版〈`num_k_tiles == 0` がカーネル内で
        /// そのまま no-op になる〉とは異なり、TMA 版はテンソルマップ構築
        /// 時に `global_cols`/`global_rows`（K 由来次元）へ `0` を渡せない
        /// ため〈`TmaBoxSpec::validate` の fail-closed ゼロ次元拒否〉、
        /// `TmaTiledPipelineMapsKind::ZeroK` として保持し、起動時
        /// （[`Self::launch_tiled_pipeline_tma_f32_prepared`]）に
        /// `c_dev` を明示的に `memset_zeros` して「+0.0 を store する」
        /// 契約を代替する）。
        ///
        /// **公開面ゲート**: [`Self::launch_tiled_pipeline_persistent_f32`]
        /// と同じ `internal-diagnostics` feature（既定 off）でゲートする。
        /// **本番既定経路（`CudaGemm::new`）は本メソッドを一切呼ばない**。
        ///
        /// `dims` に `(m, n, k)` をまとめて渡す（引数 7 個以下に収め
        /// `#[allow(clippy::too_many_arguments)]` を新規に付けない設計。
        /// `.claude/rules/coding-rust.md`）。
        pub fn prepare_tiled_pipeline_tma_maps<'a>(
            &self,
            func: &TmaTiledPipelineFunction,
            a_dev: &'a GuardedSlice<f32>,
            b_dev: &'a GuardedSlice<f32>,
            dims: (u32, u32, u32),
        ) -> Result<TmaTiledPipelineMaps<'a>, CudaError> {
            let (m, n, k) = dims;
            let self_context_ptr = Arc::as_ptr(self.stream.context()) as usize;
            if func.context_ptr != self_context_ptr {
                return Err(CudaError::TiledPipelineContextMismatch {
                    detail: "TmaTiledPipelineFunction was compiled against a different \
                             CudaContext (different CudaDevice/GPU) than this CudaGemm \
                             instance's stream; refusing to prepare tensor maps across \
                             mismatched CUDA contexts"
                        .to_string(),
                });
            }
            for (name, buf_context_ptr) in [
                ("a_dev", Arc::as_ptr(a_dev.as_raw().context()) as usize),
                ("b_dev", Arc::as_ptr(b_dev.as_raw().context()) as usize),
            ] {
                if buf_context_ptr != self_context_ptr {
                    return Err(CudaError::TiledPipelineContextMismatch {
                        detail: format!(
                            "{name} was allocated on a different CudaContext (different \
                             CudaDevice/GPU) than this CudaGemm instance's stream; refusing \
                             to prepare tensor maps across mismatched CUDA contexts"
                        ),
                    });
                }
            }
            validate_gemm_dims(a_dev.as_raw().len(), b_dev.as_raw().len(), m, n, k)?;
            validate_tiled_pipeline_k_bound(k)?;
            if !tiled_pipeline_alignment_ok(n, k) {
                return Err(CudaError::InvalidShape {
                    detail: format!(
                        "TMA tiled pipeline kernel requires n % 4 == 0 && k % 4 == 0 (matches \
                         the existing cp.async alignment contract): n={n}, k={k}"
                    ),
                });
            }
            if m == 0 || n == 0 {
                return Ok(TmaTiledPipelineMaps {
                    kind: TmaTiledPipelineMapsKind::NoOp,
                    a_dev,
                    b_dev,
                    dims,
                    context_ptr: self_context_ptr,
                    swizzle: func.swizzle,
                    tile: func.tile,
                    rows: func.rows,
                });
            }
            // `k == 0`: `num_k_tiles == 0` となりテンソルマップを構築
            // する要素次元（`global_cols`/`global_rows` の一方が 0）を
            // `cuTensorMapEncodeTiled` に渡せなくなる（`TmaBoxSpec::
            // validate` がゼロ次元を fail-closed 拒否するため）ため、
            // `TP_TMA_TILE_CORE` の「カーネル内 no-op（acc はゼロのまま
            // guarded store）」契約をホスト側で代替する（`run_tiled_
            // pipeline_persistent_f32` の `k == 0` 早期 return と同型の
            // 「+0.0 を store する」意味論。実際の memset は
            // `launch_tiled_pipeline_tma_f32_prepared` 側で `c_dev` を
            // 受け取った時点で行う）。
            if k == 0 {
                return Ok(TmaTiledPipelineMaps {
                    kind: TmaTiledPipelineMapsKind::ZeroK,
                    a_dev,
                    b_dev,
                    dims,
                    context_ptr: self_context_ptr,
                    swizzle: func.swizzle,
                    tile: func.tile,
                    rows: func.rows,
                });
            }

            if func.tile == TiledPipelineTile::Bm128Bn64 && func.swizzle != TmaSwizzleA::None {
                return Err(CudaError::InvalidKernelConfig {
                    detail: format!(
                        "128x64 TMA kernel supports only TmaSwizzleA::None (got {:?})",
                        func.swizzle
                    ),
                });
            }

            let swizzle_mode = match func.swizzle {
                TmaSwizzleA::None => CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE,
                // R4「ハードウェア swizzle モードへの置換」。読み出し側の
                // `TP_TMA_A_AT` マクロ（`B64` 分岐）の物理配置仮説と
                // 対応させる（`kernels_tiled_pipeline.rs`「swizzle」節参照。
                // 実機検証はイシュー #1976）。
                TmaSwizzleA::B64 => CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B,
            };

            // codex-review P0 是正（PR #2027）: `encode_tensor_map_2d_f32`
            // は FFI 呼び出しに加えてストリーム順序上の待機・
            // `SyncOnDrop` によるイベント記録も伴う driver 接触を行うため
            // （cudarc 0.19.8 の `device_ptr` 実装）、この呼び出しをカーネル
            // 起動と同じ `with_driver_call` 排他区間の内側へ移した（この
            // 意図は本メソッドでも維持する。以前は a_map／b_map の構築が
            // `with_driver_call` の外で行われており、`self.ordinal` が
            // Poisoned／Retiring な状態でも `begin_driver_call` の拒否より
            // 先に driver へ接触してしまい〈invalidate の in-flight
            // ドレイン対象にも計上されない〉、`run_f32_kernel` 等の他
            // エントリと同じ fail-closed 保護契約〈このファイル冒頭
            // 「`context_cache::begin_driver_call` の capture 排他検査」節
            // 参照〉に反していた）。
            // box 寸法は func のタイルから決める（イシュー #3214）。カーネル側
            // `TP_*` マクロ（TP128_* 由来）と 1:1 対応させ、`expect_tx`
            // （`TP_TMA*_EXPECT_TX_BYTES`）と一致するバイト数だけが転送される。
            let (tile_bm, tile_bn, tile_bk) = match func.tile {
                TiledPipelineTile::Bm64Bn64 => (
                    kernels_tiled_pipeline::TP_BM,
                    kernels_tiled_pipeline::TP_BN,
                    kernels_tiled_pipeline::TP_BK,
                ),
                TiledPipelineTile::Bm128Bn64 => (
                    kernels_tiled_pipeline_128x64::TP128_BM,
                    kernels_tiled_pipeline_128x64::TP128_BN,
                    kernels_tiled_pipeline_128x64::TP128_BK,
                ),
            };
            let (a_map, b_map) = self.with_driver_call(|| {
                let a_map = encode_tensor_map_2d_f32(
                    &self.stream,
                    a_dev.as_raw(),
                    &TmaBoxSpec {
                        global_rows: m,
                        global_cols: k,
                        box_rows: tile_bm,
                        box_cols: tile_bk,
                        swizzle: swizzle_mode,
                    },
                )?;
                let b_map = encode_tensor_map_2d_f32(
                    &self.stream,
                    b_dev.as_raw(),
                    &TmaBoxSpec {
                        global_rows: k,
                        global_cols: n,
                        box_rows: tile_bk,
                        box_cols: tile_bn,
                        // B は swizzle 対象外に固定する
                        // （`kernels_tiled_pipeline.rs`「swizzle」節。B box の
                        // 内側次元が 64B swizzle アトムを跨ぐため）。
                        swizzle: CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE,
                    },
                )?;
                Ok((a_map, b_map))
            })?;

            Ok(TmaTiledPipelineMaps {
                kind: TmaTiledPipelineMapsKind::Ready(Box::new((a_map, b_map))),
                a_dev,
                b_dev,
                dims,
                context_ptr: self_context_ptr,
                swizzle: func.swizzle,
                tile: func.tile,
                rows: func.rows,
            })
        }

        /// [`Self::prepare_tiled_pipeline_tma_maps`] が返した事前 encode
        /// 済みテンソルマップを使って TMA 版カーネルを起動し、完了を
        /// 待たずに投入する（[`Self::launch_tiled_pipeline_persistent_f32`]
        /// と同じ「GPU 実行のみ」区間の非同期投入契約〈#1013〉）。
        /// イシュー #1976 ゲート C の主目的である「純カーネル時間の複数回
        /// 計測」では、`prepare_tiled_pipeline_tma_maps` を計測ループの
        /// 外で 1 回呼び、本メソッドのみを計測ループ内で繰り返し呼ぶ
        /// （`encode_tensor_map_2d_f32` の driver 接触コストが計測対象へ
        /// 混入しない）。
        ///
        /// `func`／`maps` が同一の `prepare_tiled_pipeline_tma_maps`
        /// 呼び出し由来であることを `context_ptr`／`swizzle` の一致で
        /// fail-closed に検証する（食い違った `func` と `maps` の組合せで
        /// 起動すると、カーネル側が期待する swizzle と実際のテンソル
        /// マップの swizzle が食い違い、誤った物理配置を読む）。
        ///
        /// **公開面ゲート**: [`Self::launch_tiled_pipeline_persistent_f32`]
        /// と同じ `internal-diagnostics` feature（既定 off）でゲートする。
        /// **本番既定経路（`CudaGemm::new`）は本メソッドを一切呼ばない**。
        pub fn launch_tiled_pipeline_tma_f32_prepared(
            &self,
            func: &TmaTiledPipelineFunction,
            maps: &TmaTiledPipelineMaps<'_>,
            c_dev: &mut GuardedSlice<f32>,
        ) -> Result<(), CudaError> {
            let self_context_ptr = Arc::as_ptr(self.stream.context()) as usize;
            if func.context_ptr != self_context_ptr || maps.context_ptr != self_context_ptr {
                return Err(CudaError::TiledPipelineContextMismatch {
                    detail: "TmaTiledPipelineFunction and/or TmaTiledPipelineMaps were \
                             prepared against a different CudaContext (different \
                             CudaDevice/GPU) than this CudaGemm instance's stream; refusing \
                             to launch across mismatched CUDA contexts"
                        .to_string(),
                });
            }
            if func.swizzle != maps.swizzle {
                return Err(CudaError::TiledPipelineContextMismatch {
                    detail: format!(
                        "TmaTiledPipelineFunction (swizzle={:?}) does not match the swizzle \
                         mode (swizzle={:?}) that TmaTiledPipelineMaps was prepared with; \
                         refusing to launch a mismatched func/maps pair",
                        func.swizzle, maps.swizzle
                    ),
                });
            }
            if func.tile != maps.tile || func.rows != maps.rows {
                return Err(CudaError::TiledPipelineContextMismatch {
                    detail: format!(
                        "TmaTiledPipelineFunction (tile={:?}, rows={:?}) does not match the \
                         tile/rows (tile={:?}, rows={:?}) that TmaTiledPipelineMaps was \
                         prepared with; refusing to launch a mismatched func/maps pair",
                        func.tile, func.rows, maps.tile, maps.rows
                    ),
                });
            }
            let c_context_ptr = Arc::as_ptr(c_dev.as_raw().context()) as usize;
            if c_context_ptr != self_context_ptr {
                return Err(CudaError::TiledPipelineContextMismatch {
                    detail: "c_dev was allocated on a different CudaContext (different \
                             CudaDevice/GPU) than this CudaGemm instance's stream; refusing \
                             to launch across mismatched CUDA contexts"
                        .to_string(),
                });
            }
            let (m, n, k) = maps.dims;
            validate_output_len(c_dev.as_raw().len(), m, n)?;

            match &maps.kind {
                TmaTiledPipelineMapsKind::NoOp => Ok(()),
                TmaTiledPipelineMapsKind::ZeroK => self.with_driver_call(|| {
                    self.stream.memset_zeros(c_dev.as_raw_mut())?;
                    Ok(())
                }),
                TmaTiledPipelineMapsKind::Ready(maps_box) => {
                    let (a_map, b_map) = maps_box.as_ref();
                    // grid／block は func のタイルから導く（イシュー #3214。func と
                    // maps のタイル一致は上で検査済み）。静的 smem のみで
                    // `shared_mem_bytes` は 0（動的 smem 属性は不要）。
                    let cfg: LaunchConfig = tiled_pipeline_launch_config(func.tile, m, n);
                    let (m_i, n_i, k_i) = (m as i32, n as i32, k as i32);

                    // SAFETY: `run_tiled_pipeline_persistent_f32`（`gemm.rs`）と
                    // 同一の根拠。カーネル引数（a_map/b_map・a_dev/b_dev/c_dev・
                    // m_i/n_i/k_i）は `prepare_tiled_pipeline_tma_maps` で検証済みの
                    // m/n/k と 1:1 対応し、カーネル内の手動境界チェック
                    // （プロローグのタイル起点ガード・steady state のタイムアウト付き
                    // ポーリング・エピローグの guarded store。
                    // `kernels_tiled_pipeline.rs::TP_TMA_TILE_CORE` ドキュメンテーション
                    // コメント「不変条件」参照）と合わせて OOB 読み書きが起きない根拠と
                    // する。`a_map`/`b_map` は `launch_builder` の safe `.arg(&...)`
                    // 経由で渡す（イシュー #3214: 128×64 でも本ブロックを共有し、
                    // 新しい `unsafe` ブロックは増やさない。根拠の差分は grid／block が
                    // `func.tile` 由来になった点のみで、tensor map の box 寸法・
                    // `expect_tx`・grid はいずれも同じ `func.tile` から導出され、
                    // `func.tile == maps.tile` を上で検査済み）。
                    // （`raw` launch へフォールバックしない。設計 doc §2
                    // 「調査で確定した事実」参照: `PushKernelArg<&T: DeviceRepr>` は
                    // ポインタを push するだけで、プローブの raw `kernel_params` と
                    // 同一表現）。
                    self.with_driver_call(|| {
                        unsafe {
                            self.stream
                                .launch_builder(&func.func)
                                .arg(a_map)
                                .arg(b_map)
                                .arg(maps.a_dev.as_raw())
                                .arg(maps.b_dev.as_raw())
                                .arg(c_dev.as_raw_mut())
                                .arg(&m_i)
                                .arg(&n_i)
                                .arg(&k_i)
                                .launch(cfg)?;
                        }
                        Ok(())
                    })
                }
            }
        }

        /// デバイス常駐済みの A/B/C バッファに対して TMA 版カーネルを
        /// 起動し、完了を待たずに投入する（[`Self::
        /// launch_tiled_pipeline_persistent_f32`] と同じ「GPU 実行のみ」
        /// 区間の非同期投入契約〈#1013〉）。[`Self::
        /// prepare_tiled_pipeline_tma_maps`]・[`Self::
        /// launch_tiled_pipeline_tma_f32_prepared`] への薄い委譲
        /// （テンソルマップを毎呼び出しで新規 encode する。挙動は分離前と
        /// 完全に同一——`tests/cpu_cuda_tiled_pipeline_tma_parity.rs` の
        /// 既存テストがこの等価性を検証する）。呼び出しを跨いでテンソル
        /// マップを再利用したい場合（イシュー #1976 ゲート C の純カーネル
        /// 時間計測等）は、上記 2 メソッドを直接呼ぶ。
        ///
        /// **公開面ゲート**: [`Self::launch_tiled_pipeline_persistent_f32`]
        /// と同じ `internal-diagnostics` feature（既定 off）でゲートする。
        ///
        /// `dims` に `(m, n, k)` をまとめて渡す（引数 7 個以下に収め
        /// `#[allow(clippy::too_many_arguments)]` を新規に付けない設計。
        /// `.claude/rules/coding-rust.md`）。
        pub fn launch_tiled_pipeline_tma_f32(
            &self,
            func: &TmaTiledPipelineFunction,
            a_dev: &GuardedSlice<f32>,
            b_dev: &GuardedSlice<f32>,
            c_dev: &mut GuardedSlice<f32>,
            dims: (u32, u32, u32),
        ) -> Result<(), CudaError> {
            let maps = self.prepare_tiled_pipeline_tma_maps(func, a_dev, b_dev, dims)?;
            self.launch_tiled_pipeline_tma_f32_prepared(func, &maps, c_dev)
        }

        /// ホストスライス入出力の TMA 版カーネル実行
        /// （[`Self::run_tiled_pipeline_persistent_f32`] の TMA 版）。
        /// [`Self::upload_f32`]・[`Self::alloc_output_f32`]・
        /// [`Self::launch_tiled_pipeline_tma_f32`]・
        /// `crate::memory::readback` を組み合わせた便宜 API で、新規
        /// `unsafe` は導入しない。
        ///
        /// ホスト側形状検証・`m == 0 || n == 0` の no-op 契約は
        /// [`Self::run_tiled_pipeline_persistent_f32`] と同一。**`k == 0`
        /// も早期 return する**（[`Self::launch_tiled_pipeline_tma_f32`]
        /// ドキュメンテーションコメント「`k == 0` は早期 return する」
        /// 節参照。テンソルマップ構築の前提〈ゼロ以外の次元〉と一致させ、
        /// 長さ 0 の `upload_f32`／`encode_tensor_map_2d_f32` 呼び出し自体
        /// を避ける）。
        ///
        /// **公開面ゲート**: [`Self::launch_tiled_pipeline_tma_f32`] と
        /// 同じ `internal-diagnostics` feature（既定 off）でゲートする。
        pub fn run_tiled_pipeline_tma_f32(
            &self,
            func: &TmaTiledPipelineFunction,
            a: &[f32],
            b: &[f32],
            m: u32,
            n: u32,
            k: u32,
        ) -> Result<Vec<f32>, CudaError> {
            validate_gemm_dims(a.len(), b.len(), m, n, k)?;
            validate_tiled_pipeline_k_bound(k)?;
            if !tiled_pipeline_alignment_ok(n, k) {
                return Err(CudaError::InvalidShape {
                    detail: format!(
                        "TMA tiled pipeline kernel requires n % 4 == 0 && k % 4 == 0 (matches \
                         the existing cp.async alignment contract): n={n}, k={k}"
                    ),
                });
            }
            if m == 0 || n == 0 {
                return Ok(Vec::new());
            }
            if k == 0 {
                return Ok(vec![0.0f32; (m as usize) * (n as usize)]);
            }

            let (a_dev, b_dev) = self.upload_f32(a, b)?;
            let mut c_dev = self.alloc_output_f32(m, n)?;
            self.launch_tiled_pipeline_tma_f32(func, &a_dev, &b_dev, &mut c_dev, (m, n, k))?;
            self.with_driver_call(|| crate::memory::readback(&self.stream, c_dev.as_raw()))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// `CUtensorMap`（`DeviceRepr` 経由でカーネル引数として渡す型）の
        /// サイズ・整列が `tests/tma_probe_real_device.rs` の手書き
        /// typedef（`__align__(128) { unsigned long long opaque[16] }`）と
        /// 一致することを検査する（ABI ズレの機械的検出。`gemm.rs` 冒頭の
        /// GPU 非依存単体テスト群と同じ位置づけ）。
        #[test]
        fn tensor_map_arg_size_and_align_match_kernel_typedef() {
            assert_eq!(
                std::mem::size_of::<TensorMapArg>(),
                128,
                "CUtensorMap (opaque: [u64; 16]) は 128 バイトのはずです"
            );
            assert_eq!(
                std::mem::align_of::<TensorMapArg>(),
                128,
                "CUtensorMap の整列は __align__(128) と一致するはずです"
            );
        }

        /// [`TmaBoxSpec::validate`] がゼロ次元を拒否することを検査する。
        #[test]
        fn tma_box_spec_rejects_zero_dimension() {
            for spec in [
                TmaBoxSpec {
                    global_rows: 0,
                    global_cols: 64,
                    box_rows: 64,
                    box_cols: 16,
                    swizzle: CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE,
                },
                TmaBoxSpec {
                    global_rows: 64,
                    global_cols: 0,
                    box_rows: 64,
                    box_cols: 16,
                    swizzle: CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE,
                },
                TmaBoxSpec {
                    global_rows: 64,
                    global_cols: 64,
                    box_rows: 0,
                    box_cols: 16,
                    swizzle: CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE,
                },
                TmaBoxSpec {
                    global_rows: 64,
                    global_cols: 64,
                    box_rows: 64,
                    box_cols: 0,
                    swizzle: CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE,
                },
            ] {
                assert!(matches!(
                    spec.validate(),
                    Err(CudaError::InvalidShape { .. })
                ));
            }
        }

        /// [`tma_descriptor_label`]（[`CudaGemm::compile_tiled_pipeline_tma_
        /// variant`] が実際に呼ぶ実装関数）が腕（`None`／`B64`）ごとに
        /// 異なるラベルを返すことを検査する（`load_function_cached` の
        /// モジュールキャッシュ衝突回避。テスト内でラベル生成ロジックを
        /// 複製せず実装関数を直接呼ぶことで、実装側のラベルが変わった
        /// 際にこのテストが確実に追従する）。既存の固定文字列との一致・
        /// 空文字でないことも合わせて検査し、意図しない改名による
        /// モジュールキャッシュ不整合のドリフトを検出する（イシュー
        /// #2038）。
        #[test]
        fn compile_descriptor_labels_differ_per_swizzle_arm() {
            let labels: Vec<(TmaSwizzleA, &'static str)> = [TmaSwizzleA::None, TmaSwizzleA::B64]
                .into_iter()
                .map(|swizzle| (swizzle, tma_descriptor_label(swizzle)))
                .collect();

            for (_, label) in &labels {
                assert!(!label.is_empty());
            }

            for i in 0..labels.len() {
                for j in (i + 1)..labels.len() {
                    assert_ne!(
                        labels[i].1, labels[j].1,
                        "swizzle {:?} と {:?} のラベルが衝突している",
                        labels[i].0, labels[j].0
                    );
                }
            }

            assert_eq!(
                tma_descriptor_label(TmaSwizzleA::None),
                "tiled_pipeline_f32_tma_variant_none"
            );
            assert_eq!(
                tma_descriptor_label(TmaSwizzleA::B64),
                "tiled_pipeline_f32_tma_variant_b64"
            );
        }

        /// イシュー #3214: 128×64 の腕ごとにラベルが異なり、64×64 版の
        /// どのラベルとも衝突しない（モジュールキャッシュ衝突の防止）。
        #[test]
        fn tma_128x64_descriptor_labels_are_unique_across_tiles_and_arms() {
            let labels = [
                tma_descriptor_label(TmaSwizzleA::None),
                tma_descriptor_label(TmaSwizzleA::B64),
                tma_descriptor_label_128x64(TmaRowMap::Contiguous),
                tma_descriptor_label_128x64(TmaRowMap::Strided),
            ];
            for i in 0..labels.len() {
                assert!(!labels[i].is_empty());
                for j in (i + 1)..labels.len() {
                    assert_ne!(labels[i], labels[j], "ラベル {i} と {j} が衝突している");
                }
            }
        }

        /// イシュー #3214: 128×64 の launch config が TMA の box 寸法・
        /// expect_tx と同じタイル（128×64・256 スレッド・動的 smem なし）から
        /// 導出されること。
        #[test]
        fn tma_128x64_launch_config_uses_128x64_tile_without_dynamic_smem() {
            let cfg = tiled_pipeline_launch_config(TiledPipelineTile::Bm128Bn64, 129, 65);
            assert_eq!(cfg.grid_dim, (2, 2, 1));
            assert_eq!(cfg.block_dim, (256, 1, 1));
            assert_eq!(cfg.shared_mem_bytes, 0);
        }
    }
}

#[cfg(feature = "internal-diagnostics")]
pub use tma_tiled_pipeline::{TmaTiledPipelineFunction, TmaTiledPipelineMaps};

/// `block_dim` に対し `m`/`n` を切り上げ（`div_ceil`）で包含するグリッド
/// 次元を構築する。末尾ブロックが `m`/`n` を超える分はカーネル内の手動
/// 境界チェック（REQ-8）に委ねる契約（`kernels.rs` 参照）。
fn launch_config(m: u32, n: u32, block_dim: (u32, u32, u32)) -> LaunchConfig {
    let grid_dim = (n.div_ceil(block_dim.0), m.div_ceil(block_dim.1), 1);
    LaunchConfig {
        grid_dim,
        block_dim,
        shared_mem_bytes: 0,
    }
}

/// parity 非後退契約（イシュー #491・#500）のベースライン fixture・検査
/// ユーティリティ（`ParityBaseline`・`BASELINES`・
/// `assert_no_parity_regression` 等）。
///
/// **PR #640 codex-review P1 指摘対応（テスト専用切替 API の公開 feature
/// 露出）**: 以前は基本版 WMMA(TF32) カーネル（opt 可用性に関わらず
/// `self.wmma_tf32` を強制実行するエントリポイント）を `internal-testing`
/// という通常の Cargo feature で `pub` 化し、`tests/parity_nonregression.rs`
/// （独立クレート扱いの統合テスト）から呼んでいた。Cargo feature は依存
/// グラフ全体で単一に統合されるため、downstream が自分の `Cargo.toml` で
/// `backend-cuda = { ..., features = ["internal-testing"] }` と明示すれば
/// この feature を有効化でき、`[dev-dependencies]` の自己参照だけでは
/// 外部からの明示的な有効化を防げない（REQ-11「明示切替 API を提供しない」
/// 方針・内部表現の非漏出に抵触）。
///
/// 本モジュール以下の検査は代わりにライブラリ自身の単体テスト
/// （`#[cfg(test)]`。downstream のビルドには一切コンパイルされず、feature
/// でも到達不能）として実装し、基本版カーネルには [`CudaGemm::wmma_tf32`]
/// （private field）・[`CudaGemm::run_wmma_f32_kernel`]（private fn）へ
/// 同一モジュール内から直接アクセスする。新規の公開 API・feature は
/// 増やさない。イシュー #500 で TF32 opt-staged カーネルが追加され、公開
/// `run_wmma_tf32` が整列形状で staged 経路を最優先するようになったため
/// （3 段選択。`run_wmma_tf32` ドキュメンテーションコメント参照）、opt
/// カーネル単独の非後退検査（`wmma_tf32_opt_kernel_parity_does_not_regress`）
/// も同じ理由で同一モジュール内から `self.wmma_tf32_opt`（private field）・
/// `run_wmma_tf32_opt_kernel`（private fn）へ直接アクセスする（PR #678
/// codex-review P1 指摘対応: 公開 API 経由の旧検査が staged 経路へ黙って
/// すり替わっていた欠陥の是正）。
///
/// fixture 自体は `tests/common/parity_baseline.rs` を `#[path]` で直接
/// 取り込み、統合テスト側（`tests/parity_nonregression.rs::common`）と
/// 単一のソースを共有する（値を複製すると `docs/perf/cuda-parity-baseline.md`
/// との二重管理・記録漏れの温床になるため避ける）。
#[cfg(test)]
#[path = "../tests/common/parity_baseline.rs"]
mod parity_baseline_fixture;

#[cfg(test)]
mod tests {
    use super::*;

    /// イシュー #1343: [`tiled_pipeline_launch_config`] が
    /// [`TiledPipelineTile::Bm128Bn64`] に対して 128×64 のブロックタイル
    /// 寸法（`kernels_tiled_pipeline_128x64::TP128_BM`/`TP128_BN`）で
    /// grid_dim を導出し、[`TiledPipelineTile::Bm64Bn64`] は従来どおり
    /// 64×64 の値のままであることを検査する（GPU 不要の純粋関数）。
    /// **64×64 の launch config で 128×64 を起動すると grid_y が本来より
    /// 2 倍多くなり、末尾ブロックの手動境界チェックにより数値上は誤りが
    /// 隠蔽されつつも冗長な block 起動が生じる**ことへの回帰防御
    /// （実装計画 §4 T6）。
    #[test]
    fn tiled_pipeline_launch_config_matches_tile_dimensions() {
        let (m, n) = (300u32, 200u32);

        let cfg64 = tiled_pipeline_launch_config(TiledPipelineTile::Bm64Bn64, m, n);
        assert_eq!(
            cfg64.grid_dim,
            (
                n.div_ceil(kernels_tiled_pipeline::TP_BN),
                m.div_ceil(kernels_tiled_pipeline::TP_BM),
                1,
            ),
            "Bm64Bn64 grid_dim must use the 64x64 block tile dimensions"
        );
        assert_eq!(
            cfg64.block_dim,
            (kernels_tiled_pipeline::TP_BLOCK_THREADS, 1, 1)
        );

        let cfg128 = tiled_pipeline_launch_config(TiledPipelineTile::Bm128Bn64, m, n);
        assert_eq!(
            cfg128.grid_dim,
            (
                n.div_ceil(kernels_tiled_pipeline_128x64::TP128_BN),
                m.div_ceil(kernels_tiled_pipeline_128x64::TP128_BM),
                1,
            ),
            "Bm128Bn64 grid_dim must use the 128x64 block tile dimensions"
        );
        assert_eq!(
            cfg128.block_dim,
            (kernels_tiled_pipeline_128x64::TP128_BLOCK_THREADS, 1, 1)
        );

        // 128 のブロック行タイルは 64 の 2 倍のため、同じ m に対する
        // grid_dim.1（行方向のブロック数）は 128×64 の方が小さいか等しい
        // （末尾ブロックの端数処理により厳密に半分にはならない場合が
        // ある）。誤って 64×64 用の grid を 128×64 カーネルへ適用すると
        // grid_dim.1 が本来必要な行ブロック数の約 2 倍になる、という
        // 回帰の性質を明示的に固定する。
        assert!(
            cfg128.grid_dim.1 <= cfg64.grid_dim.1,
            "128x64 block tile must not require more row-blocks than 64x64 for the same m"
        );
    }

    /// イシュー #1346: [`persistent_grid_blocks`]（GPU 不要の純粋関数）が
    /// `min(num_sms * blocks_per_sm, num_tiles)` に頭打ちし、下限 1 を
    /// 割らないことを検査する。
    #[test]
    fn persistent_grid_blocks_clamps_to_tile_count_and_capacity() {
        // capacity（48*2=96）< num_tiles（200）→ capacity に頭打ち。
        assert_eq!(persistent_grid_blocks(200, 48, 2), 96);
        // capacity（48*4=192）> num_tiles（10）→ num_tiles に頭打ち。
        assert_eq!(persistent_grid_blocks(10, 48, 4), 10);
        // capacity == num_tiles の境界。
        assert_eq!(persistent_grid_blocks(96, 48, 2), 96);
        // capacity が 0（num_sms 取得不能等の異常系）でも下限 1 を保つ
        // （grid=0 の driver launch エラーを避ける fail-soft な安全弁）。
        assert_eq!(persistent_grid_blocks(100, 0, 2), 1);
        assert_eq!(persistent_grid_blocks(0, 48, 2), 1);
    }

    /// イシュー #1346・#1347: [`persistent_tile_count`]（GPU 不要の純粋
    /// 関数）が `ceil(m/BM) * ceil(n/BN)` を [`TiledPipelineTile`] タグ
    /// ごとの `BM`/`BN` で正しく計算し、`m == 0 || n == 0` は `0` を
    /// 返すことを検査する（イシュー #1347 で 128×64 タグ分の検査を
    /// 追加し、従来 64×64 固定だった本テストをタグ横断へ一般化した）。
    #[test]
    fn persistent_tile_count_matches_ceil_division() {
        for (tile, bm, bn) in [
            (
                TiledPipelineTile::Bm64Bn64,
                kernels_tiled_pipeline::TP_BM,
                kernels_tiled_pipeline::TP_BN,
            ),
            (
                TiledPipelineTile::Bm128Bn64,
                kernels_tiled_pipeline_128x64::TP128_BM,
                kernels_tiled_pipeline_128x64::TP128_BN,
            ),
        ] {
            // ちょうどタイル境界（1 タイル）。
            assert_eq!(persistent_tile_count(tile, bm, bn).unwrap(), 1);
            // 端数（各方向 +1 タイル）。
            assert_eq!(
                persistent_tile_count(tile, bm + 1, bn + 1).unwrap(),
                2 * 2,
                "tile={tile:?}: ceil((bm+1)/bm) * ceil((bn+1)/bn) は 2*2=4 になるはず"
            );
            // 4096 は bm・bn のちょうど整数倍（端数なし）。
            let expected = 4096u32.div_ceil(bm) * 4096u32.div_ceil(bn);
            assert_eq!(persistent_tile_count(tile, 4096, 4096).unwrap(), expected);
            // m/n のどちらかが 0 は no-op 形状（呼び出し元が早期 return
            // する契約だが、本関数自体も 0 を返すことを個別に検査する）。
            assert_eq!(persistent_tile_count(tile, 0, bn).unwrap(), 0);
            assert_eq!(persistent_tile_count(tile, bm, 0).unwrap(), 0);
        }

        // 128×64 の非正方 ceil 例（実装計画 §3.2(b)。33×17 になることを
        // 個別に確認する: m=4100 -> ceil(4100/128)=33、n=1028 ->
        // ceil(1028/64)=17）。
        assert_eq!(
            persistent_tile_count(TiledPipelineTile::Bm128Bn64, 4100, 1028).unwrap(),
            33 * 17
        );
    }

    /// イシュー #1346・#1347: [`persistent_tile_count`] が `i32::MAX` を
    /// 超えるタイル数で `CudaError::InvalidShape` を fail-closed に
    /// 返すことを、両 [`TiledPipelineTile`] タグで検査する（REQ-8。
    /// カーネル側 `int` 算術のオーバーフロー防止）。
    #[test]
    fn persistent_tile_count_rejects_i32_overflow() {
        // m・n の両方を極端に大きくして tiles_y * tiles_x（total）を
        // i32::MAX（約 21 億）超まで押し上げる（片方だけでは
        // tiles_x/tiles_y が最大でも約 6700 万にしかならず足りない）。
        for (tile, bm, bn) in [
            (
                TiledPipelineTile::Bm64Bn64,
                kernels_tiled_pipeline::TP_BM,
                kernels_tiled_pipeline::TP_BN,
            ),
            (
                TiledPipelineTile::Bm128Bn64,
                kernels_tiled_pipeline_128x64::TP128_BM,
                kernels_tiled_pipeline_128x64::TP128_BN,
            ),
        ] {
            let huge_m = u32::MAX - (u32::MAX % bm); // bm の倍数に切り下げ
            let huge_n = u32::MAX - (u32::MAX % bn); // bn の倍数に切り下げ
            let result = persistent_tile_count(tile, huge_m, huge_n);
            assert!(
                matches!(result, Err(CudaError::InvalidShape { .. })),
                "tile={tile:?}: 極端に大きい m・n は InvalidShape で拒否されるはず: {result:?}"
            );
        }
    }

    // ---------------------------------------------------------------------
    // Stream-K（最終 wave 限定・固定順序 fixup。イシュー #1358）。
    // ---------------------------------------------------------------------

    /// [`streamk_plan`] の境界（`grid_capacity == 0` 拒否・`num_tiles == 0`／
    /// `num_k_tiles == 0` は非活性・`T mod G == 0` は非活性・`R < G` は
    /// `R == T`・机上表〈実装計画 §3.1〉との一致）を検査する。
    #[test]
    fn streamk_plan_boundary_and_desk_check_table() {
        // grid_capacity == 0 は fail-closed に拒否する。
        assert!(matches!(
            streamk_plan(100, 0, 10),
            Err(CudaError::InvalidKernelConfig { .. })
        ));

        // num_tiles == 0 は非活性（remainder_tiles == 0）。
        let p = streamk_plan(0, 144, 64).unwrap();
        assert!(!p.is_active());
        assert_eq!(p.full_tiles, 0);
        assert_eq!(p.total_units, 0);
        assert_eq!(
            p.grid_blocks, 1,
            "grid=0 の driver launch エラーを避ける下限 1"
        );

        // num_k_tiles == 0（k == 0）は非活性。
        let p = streamk_plan(256, 144, 0).unwrap();
        assert!(!p.is_active());
        assert_eq!(p.full_tiles, 256);
        assert_eq!(p.total_units, 256);

        // T < G（実装計画 §3.1: 「T < G なら R = T」）: T=5, G=144 は
        // 5 % 144 == 5 で R == T のまま活性判定に入る。nk が十分大きければ
        // 分割が発生する。
        let p = streamk_plan(5, 144, 64).unwrap();
        assert!(p.is_active());
        assert_eq!(p.remainder_tiles, 5);
        assert_eq!(p.full_tiles, 0);

        // T mod G == 0（端数タイルなし）は非活性。
        let p = streamk_plan(288, 144, 64).unwrap();
        assert!(!p.is_active());
        assert_eq!(p.full_tiles, 288);

        // 実装計画 §3.1 机上表: N=1024, G=144, nk=64 → T=256
        // R=256%144=112, flat=112*64=7168, Q=ceil(7168/144)=50,
        // U=ceil(7168/50)=144, MAXC=floor(63/50)+2=3.
        let p = streamk_plan(256, 144, 64).unwrap();
        assert!(p.is_active());
        assert_eq!(p.full_tiles, 144);
        assert_eq!(p.remainder_tiles, 112);
        assert_eq!(p.q, 50);
        assert_eq!(p.sk_units, 144);
        assert_eq!(p.max_contributors, 3);
        assert_eq!(p.total_units, 144 + 144);
        assert_eq!(p.grid_blocks, 144.min(p.total_units).max(1));

        // 実装計画 §3.1 机上表: N=1024, G=48, nk=64 → T=256
        // R=256%48=16, flat=16*64=1024, Q=ceil(1024/48)=22,
        // U=ceil(1024/22)=47, MAXC=floor(63/22)+2=4.
        let p = streamk_plan(256, 48, 64).unwrap();
        assert!(p.is_active());
        assert_eq!(p.full_tiles, 240);
        assert_eq!(p.remainder_tiles, 16);
        assert_eq!(p.q, 22);
        assert_eq!(p.sk_units, 47);
        assert_eq!(p.max_contributors, 4);

        // 実装計画 §3.1 机上表: N=2048, G=144, nk=128 → T=1024
        // R=1024%144=16, flat=16*128=2048, Q=ceil(2048/144)=15,
        // U=ceil(2048/15)=137, MAXC=floor(127/15)+2=10.
        let p = streamk_plan(1024, 144, 128).unwrap();
        assert!(p.is_active());
        assert_eq!(p.full_tiles, 1008);
        assert_eq!(p.remainder_tiles, 16);
        assert_eq!(p.q, 15);
        assert_eq!(p.sk_units, 137);
        assert_eq!(p.max_contributors, 10);

        // 実装計画 §3.1 机上表: N=2048, G=48, nk=128 → T=1024
        // R=1024%48=16, flat=16*128=2048, Q=ceil(2048/48)=43,
        // U=ceil(2048/43)=48, MAXC=floor(127/43)+2=4.
        let p = streamk_plan(1024, 48, 128).unwrap();
        assert!(p.is_active());
        assert_eq!(p.full_tiles, 1008);
        assert_eq!(p.remainder_tiles, 16);
        assert_eq!(p.q, 43);
        assert_eq!(p.sk_units, 48);
        assert_eq!(p.max_contributors, 4);
    }

    /// `Q >= nk` になる構成（分割が単一タイルに整列してしまい split-K として
    /// 無意味）が非活性へフォールバックすることを検査する（実装計画 §3.1
    /// 点 3。`R` が小さく `nk` も小さい構成で発生させる）。
    #[test]
    fn streamk_plan_falls_back_to_inactive_when_q_at_least_nk() {
        // T=100, G=99 -> R=1, nk=1 -> flat=1, Q=ceil(1/99)=1, Q>=nk(=1) ->
        // 非活性。
        let p = streamk_plan(100, 99, 1).unwrap();
        assert!(!p.is_active());
        assert_eq!(p.full_tiles, 100);
        assert_eq!(p.total_units, 100);
    }

    /// [`streamk_plan`] が `i32::MAX` を超える中間値（`full_tiles`／
    /// `total_units`／`q`／`max_contributors`／`remainder_tiles`）を
    /// `CudaError::InvalidShape` で拒否することを検査する（[`persistent_tile_count_rejects_i32_overflow`]
    /// と同型の REQ-8・fail-closed 検査）。
    #[test]
    fn streamk_plan_rejects_i32_overflow() {
        // num_tiles 自体が i32::MAX を大きく超えると full_tiles（非活性時は
        // num_tiles と同値）が u32_from_u64_bounded で拒否される。
        let result = streamk_plan(u32::MAX, 144, 0);
        assert!(
            matches!(result, Err(CudaError::InvalidShape { .. })),
            "num_tiles=u32::MAX, num_k_tiles=0（非活性 full_tiles=num_tiles）は \
             InvalidShape で拒否されるはず: {result:?}"
        );
    }

    /// [`streamk_plan`] が算出した配布計画をホスト側で「実行」し、
    /// `kernels_tiled_pipeline::TP_SK_KERNEL_PREFIX`（private const）の単位復号ロジック
    /// （`crates/backend-cuda/src/kernels_tiled_pipeline.rs` の Stream-K
    /// カーネル本体と同一の整数演算）を Rust で再実装したシミュレータで、
    /// 広範な `(T, G, nk)` の組み合わせについて次を検証する
    /// （advisor 指摘・実装計画 §3.4「ホスト側シミュレータ」）:
    ///
    /// 1. 残タイルの全 `(r, kt)` ペアがちょうど 1 回カバーされる。
    /// 2. 各 `(r, c)` スロットの書き手はちょうど 1 単位（サブレンジ）。
    /// 3. `c < C(r)`・`slot < remainder_tiles * max_contributors`。
    /// 4. fixup 側の寄与者数 `C(r)`（[`kernels_tiled_pipeline::
    ///    TP_SK_FIXUP_KERNEL`] と同一の式）が、SK 側が実際に書いた寄与者
    ///    集合（`0..C(r)` の連続範囲）と一致する。
    /// 5. `Q == nk` になるケース（非活性フォールバック）を明示的に含める。
    #[test]
    fn streamk_plan_host_simulator_covers_units_exactly_once() {
        for t in [1u32, 2, 3, 47, 48, 49, 143, 144, 145, 256, 300] {
            for g in [1u32, 2, 3, 47, 48, 144, 200] {
                for nk in [0u32, 1, 2, 3, 15, 16, 63, 64, 128] {
                    let plan = streamk_plan(t, g, nk).unwrap_or_else(|e| {
                        panic!("streamk_plan(t={t}, g={g}, nk={nk}) must succeed: {e}")
                    });

                    if !plan.is_active() {
                        // 非活性の契約: full_tiles == num_tiles、追加スロットなし。
                        assert_eq!(plan.full_tiles, t);
                        assert_eq!(plan.remainder_tiles, 0);
                        assert_eq!(plan.total_units, t);
                        continue;
                    }

                    let r = plan.remainder_tiles;
                    let q = plan.q;
                    let max_c = plan.max_contributors;
                    assert!(q < nk, "活性時は Q < nk のはず (t={t}, g={g}, nk={nk})");

                    // (r, kt) -> どの単位が書いたかを記録する被覆表。
                    let mut covered = vec![false; (r as usize) * (nk as usize)];
                    // (r, c) -> 書き手の有無を記録する一意性表。
                    let mut slot_written = vec![false; (r as usize) * (max_c as usize)];

                    for u_prime in 0..plan.sk_units {
                        let flat_begin = u64::from(u_prime) * u64::from(q);
                        let total_flat = u64::from(r) * u64::from(nk);
                        let mut flat_end = flat_begin + u64::from(q);
                        if flat_end > total_flat {
                            flat_end = total_flat;
                        }
                        assert!(
                            flat_begin < flat_end,
                            "空の SK 単位が生成されています (t={t}, g={g}, nk={nk}, \
                             u_prime={u_prime})"
                        );

                        let mut flat_pos = flat_begin;
                        let mut sub_count = 0u32;
                        while flat_pos < flat_end {
                            sub_count += 1;
                            assert!(
                                sub_count <= 2,
                                "1 単位が 3 個以上のサブレンジへ分解されています \
                                 (t={t}, g={g}, nk={nk}, u_prime={u_prime})"
                            );

                            let rr = (flat_pos / u64::from(nk)) as u32;
                            let tile_flat_end = u64::from(rr + 1) * u64::from(nk);
                            let sub_end = flat_end.min(tile_flat_end);
                            let tile_flat_begin = u64::from(rr) * u64::from(nk);
                            let kt_begin = (flat_pos - tile_flat_begin) as u32;
                            let kt_end = (sub_end - tile_flat_begin) as u32;
                            let u_first = tile_flat_begin / u64::from(q);
                            let c = (u64::from(u_prime) - u_first) as u32;

                            assert!(rr < r, "残タイル番号が範囲外 (rr={rr}, r={r})");
                            assert!(
                                c < max_c,
                                "寄与者番号が max_contributors 以上 (c={c}, max_c={max_c})"
                            );

                            for kt in kt_begin..kt_end {
                                let idx = (rr as usize) * (nk as usize) + kt as usize;
                                assert!(
                                    !covered[idx],
                                    "(r={rr}, kt={kt}) が複数単位から重複して書かれています \
                                     (t={t}, g={g}, nk={nk})"
                                );
                                covered[idx] = true;
                            }

                            let slot_idx = (rr as usize) * (max_c as usize) + c as usize;
                            assert!(
                                !slot_written[slot_idx],
                                "スロット (r={rr}, c={c}) が複数単位から重複して書かれています \
                                 (t={t}, g={g}, nk={nk})"
                            );
                            slot_written[slot_idx] = true;

                            flat_pos = sub_end;
                        }
                    }

                    // 全 (r, kt) がちょうど 1 回カバーされていること。
                    assert!(
                        covered.iter().all(|&c| c),
                        "一部の (r, kt) が未カバーです (t={t}, g={g}, nk={nk})"
                    );

                    // fixup 側の C(r) 式（TP_SK_FIXUP_KERNEL と同一）が、SK 側
                    // が実際に書いた寄与者集合（0..C(r) の連続範囲）と一致する
                    // ことを検証する。
                    for rr in 0..r {
                        let tile_flat_begin = u64::from(rr) * u64::from(nk);
                        let tile_flat_last = tile_flat_begin + u64::from(nk) - 1;
                        let contributors = (tile_flat_last / u64::from(q)
                            - tile_flat_begin / u64::from(q)
                            + 1) as u32;
                        assert!(
                            contributors <= max_c,
                            "C(r={rr}) が max_contributors を超えています (t={t}, g={g}, nk={nk})"
                        );
                        for c in 0..contributors {
                            let slot_idx = (rr as usize) * (max_c as usize) + c as usize;
                            assert!(
                                slot_written[slot_idx],
                                "fixup が加算対象とする (r={rr}, c={c}) を SK 側が書いていません \
                                 (t={t}, g={g}, nk={nk})"
                            );
                        }
                        for c in contributors..max_c {
                            let slot_idx = (rr as usize) * (max_c as usize) + c as usize;
                            assert!(
                                !slot_written[slot_idx],
                                "fixup が加算しない (r={rr}, c={c}) を SK 側が書いています \
                                 （余剰スロット。t={t}, g={g}, nk={nk})"
                            );
                        }
                    }

                    // 3G 上限の証明（実装計画 §3.1 点 6）の実測裏付け。
                    assert!(
                        u64::from(r) * u64::from(max_c) < 3 * u64::from(g),
                        "R*MAXC が 3*G 未満という証明が崩れています (t={t}, g={g}, nk={nk})"
                    );
                }
            }
        }
    }

    /// イシュー #1137: `tiled_f32_kernel_kind`（GPU 不要の純粋関数）が
    /// 整列形状・非整列形状・パイプライン非可用（`pipeline_available =
    /// false`）の全組み合わせで fail-closed に classic へフォールバック
    /// することを検査する。`n=0`／`k=0` は `run_tiled_f32` 側の
    /// `validate_gemm_dims`／`run_f32_kernel` の早期 return で本関数まで
    /// 到達しない形状だが、本関数自体は純粋な整列判定のため
    /// `tiled_pipeline_alignment_ok(0, 0)` の契約どおり「4 の倍数」を
    /// 満たし `Pipeline` を返す（呼び出し元の早期 return が実際の起動を
    /// 防ぐため、本関数の判定だけを見て起動されるわけではない）。
    #[test]
    fn tiled_f32_kernel_kind_falls_back_to_classic_when_unavailable_or_unaligned() {
        // 整列形状（n%4==0 && k%4==0）+ オフセット 0（整列）+ パイプライン
        // 可用 → Pipeline。
        assert_eq!(
            tiled_f32_kernel_kind(true, 0, 256, 256),
            TiledF32Kernel::Pipeline,
            "aligned shape with pipeline available must select Pipeline"
        );
        assert_eq!(
            tiled_f32_kernel_kind(true, 0, 4096, 4096),
            TiledF32Kernel::Pipeline
        );

        // 非整列形状（n%4!=0 または k%4!=0）→ パイプライン可用でも
        // classic へフォールバック（fail-closed）。
        assert_eq!(
            tiled_f32_kernel_kind(true, 0, 257, 256),
            TiledF32Kernel::Classic,
            "n not a multiple of 4 must fall back to Classic even when pipeline is available"
        );
        assert_eq!(
            tiled_f32_kernel_kind(true, 0, 256, 257),
            TiledF32Kernel::Classic,
            "k not a multiple of 4 must fall back to Classic even when pipeline is available"
        );
        assert_eq!(
            tiled_f32_kernel_kind(true, 0, 61, 61),
            TiledF32Kernel::Classic
        );

        // パイプライン非可用（`new` 時のコンパイル失敗・sm_80 未満・
        // swizzle 変種による強制無効化）→ 整列形状でも常に classic。
        assert_eq!(
            tiled_f32_kernel_kind(false, 0, 256, 256),
            TiledF32Kernel::Classic,
            "pipeline unavailable must always select Classic regardless of alignment"
        );
        assert_eq!(
            tiled_f32_kernel_kind(false, 0, 4096, 4096),
            TiledF32Kernel::Classic
        );

        // 境界形状: n=0/k=0 は tiled_pipeline_alignment_ok の定義上
        // 「4 の倍数」を満たすため Pipeline 判定になる（本関数自体の契約。
        // 実際の起動は呼び出し元の m==0||n==0／k==0 早期 return で
        // カーネルへ到達しない。関数ドキュメントコメント参照）。
        assert_eq!(
            tiled_f32_kernel_kind(true, 0, 0, 0),
            TiledF32Kernel::Pipeline
        );
    }

    /// codex-review P0／Cursor Bugbot High 指摘（PR #1164）の回帰テスト:
    /// `CudaGemm::launch_tiled_f32_resident` が渡す `a_offset`（`CudaView`
    /// の連結バッファ先頭からの要素オフセット）が 4 要素（f32 4 個 = 16
    /// バイト）の倍数でない場合、`n`/`k` が cp.async 整列形状を満たし
    /// パイプラインが可用であっても常に classic へ fail-closed に
    /// フォールバックすることを検査する（`tiled_pipeline_offset_aligned`
    /// の契約）。整列オフセット（4 の倍数）では従来どおり Pipeline を
    /// 選ぶことも合わせて確認する。
    #[test]
    fn tiled_f32_kernel_kind_falls_back_to_classic_for_unaligned_a_offset() {
        // 整列形状 + 整列オフセット（4 の倍数）→ Pipeline。
        assert_eq!(
            tiled_f32_kernel_kind(true, 0, 256, 256),
            TiledF32Kernel::Pipeline
        );
        assert_eq!(
            tiled_f32_kernel_kind(true, 4, 256, 256),
            TiledF32Kernel::Pipeline,
            "a_offset that is a multiple of 4 elements (16 bytes) must not block Pipeline"
        );
        assert_eq!(
            tiled_f32_kernel_kind(true, 1024, 256, 256),
            TiledF32Kernel::Pipeline
        );

        // 整列形状だが非整列オフセット（4 の倍数でない）→ n/k・
        // pipeline_available が全て条件を満たしていても classic へ
        // fail-closed にフォールバックする（PR #1164 の主眼）。
        for offset in [1usize, 2, 3, 5, 1023] {
            assert_eq!(
                tiled_f32_kernel_kind(true, offset, 256, 256),
                TiledF32Kernel::Classic,
                "a_offset={offset} not a multiple of 4 must fall back to Classic even when \
                 shape is aligned and pipeline is available"
            );
        }
    }

    /// イシュー #1344: `tiled_pipeline_tile_kind` の閾値判定（GPU 不要の
    /// 純粋関数）を、プレースホルダ閾値（`u32::MAX`）の下で検査する。
    /// GB10 実機実測で閾値定数を確定したら、本テストの期待値も実測結果に
    /// 合わせて更新する（`tiled_f32_kernel_kind_falls_back_to_classic_*`
    /// と同型の表テスト方針）。
    #[test]
    fn tiled_pipeline_tile_kind_falls_back_to_64x64_when_unavailable_or_below_threshold() {
        // 第 2 スロット自体が未コンパイル（`has_128x64 = false`）の場合は
        // 形状に依らず常に 64×64（既定 `TILED_PIPELINE_128X64_PRODUCTION_
        // ENABLED = false` の本番状態と同じ）。
        for (n, k) in [(64u32, 64u32), (4096, 4096), (0, 0)] {
            assert_eq!(
                tiled_pipeline_tile_kind(false, n, k),
                TiledPipelineTile::Bm64Bn64,
                "has_128x64=false must always fall back to Bm64Bn64 regardless of shape \
                 (n={n}, k={k})"
            );
        }

        // 第 2 スロットが利用可能でも、いずれかの軸が確定済み閾値
        // （`TILED_PIPELINE_128X64_MIN_N`/`_MIN_K`。GB10 実機実測根拠は
        // `docs/perf/cuda-gemm-tiled-pipeline.md`「#1344」節）を下回る
        // 形状では 64×64 側になる（AND 条件の fail-closed 契約。`None`
        // 閾値の軸は常に満たすため、その軸単体では検証しない）。
        if let Some(min_n) = TILED_PIPELINE_128X64_MIN_N {
            let k_floor = TILED_PIPELINE_128X64_MIN_K.unwrap_or(0);
            assert_eq!(
                tiled_pipeline_tile_kind(true, min_n - 1, k_floor),
                TiledPipelineTile::Bm64Bn64,
                "n below TILED_PIPELINE_128X64_MIN_N must fall back to Bm64Bn64"
            );
        }
        if let Some(min_k) = TILED_PIPELINE_128X64_MIN_K {
            let n_floor = TILED_PIPELINE_128X64_MIN_N.unwrap_or(0);
            assert_eq!(
                tiled_pipeline_tile_kind(true, n_floor, min_k - 1),
                TiledPipelineTile::Bm64Bn64,
                "k below TILED_PIPELINE_128X64_MIN_K must fall back to Bm64Bn64"
            );
        }

        // 両軸とも確定済み閾値以上（`None` は無条件で満たす扱い）を
        // 満たす場合は 128×64 が選ばれる（AND 条件・境界含む契約の確認。
        // 閾値未確定〈両方 `None`〉の間は任意形状で検証する）。
        let n_at_threshold = TILED_PIPELINE_128X64_MIN_N.unwrap_or(1024);
        let k_at_threshold = TILED_PIPELINE_128X64_MIN_K.unwrap_or(1024);
        assert_eq!(
            tiled_pipeline_tile_kind(true, n_at_threshold, k_at_threshold),
            TiledPipelineTile::Bm128Bn64,
            "both axes meeting the confirmed threshold (or unconstrained) must select \
             Bm128Bn64"
        );
    }

    /// イシュー #856。`CudaGemm::should_launch_wmma_tf32_staged_swizzle`
    /// が実際に `self` へ委譲する `swizzle::should_apply_swizzle` を、
    /// `WMMA_TF32_STAGED_BLOCK_M`/`_N`（64×64）由来のブロック数導出込みで
    /// 検査する CPU 側単体テスト（実機不要。`CudaGemm` インスタンスの
    /// 構築自体は実 GPU コンパイルを要するため `#[ignore]` にせざるを
    /// 得ないが、判定ロジックの入力（raw 次元→ブロック数の導出式）は
    /// 実機非依存で検証できる。`gemm_mma.rs::CudaMmaGemm::
    /// should_launch_swizzle_kernel` は private だが同じ導出式
    /// （`div_ceil` + `should_apply_swizzle`）を使うため、本テストは
    /// `CudaGemm::should_launch_wmma_tf32_staged_swizzle` 自身と同じ式を
    /// 直接呼び出す形で退化させず、公開関数 `swizzle::should_apply_swizzle`
    /// へブロック数を渡す形で再現する）。
    #[test]
    fn wmma_tf32_staged_swizzle_size_condition_matches_expected_shapes() {
        let derive_and_check = |m: u32, n: u32, k: u32| -> bool {
            let num_m_blocks = m.div_ceil(kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_M);
            let num_n_blocks = n.div_ceil(kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_N);
            crate::swizzle::should_apply_swizzle(m, n, num_m_blocks, num_n_blocks, k)
        };

        // 実測承認点 M=N=K=4096（正方形）: 採用（§7.4.1・docs/perf/
        // cuda-gemm-swizzle-ab.md §7.7.6）。
        assert!(
            derive_and_check(4096, 4096, 4096),
            "M=N=K=4096（実測承認点）は適用対象のはずです"
        );
        // 2048 正方形は実測承認点（4096）未満のため非適用（§7.4.1 の
        // サイズ条件付きガードレールが 4096 級正方形限定であることの検査。
        // 512/1024/2048 は劣化 5% 以内を条件に base のまま扱う契約）。
        assert!(
            !derive_and_check(2048, 2048, 2048),
            "M=N=K=2048 は実測承認点（4096）未満のため非適用のはずです"
        );
        // 非正方形（M=8192, N=4096, K=4096）は PR #784 codex-review P1
        // 是正が導入した正方形ガードにより非適用（未検証の非正方形形状への
        // 外挿を防ぐ。`swizzle.rs::SWIZZLE_APPLY_MIN_SQUARE_DIM` 参照）。
        assert!(
            !derive_and_check(8192, 4096, 4096),
            "非正方形（M != N）は正方形ガードにより非適用のはずです"
        );
        // M=N=4096・K=8 は K ガード未達のため非適用（メモリアクセス量・
        // L2 再利用特性が実測承認点と大きく異なる形状への外挿を防ぐ。
        // `swizzle.rs::SWIZZLE_APPLY_MIN_K` 参照）。
        assert!(
            !derive_and_check(4096, 4096, 8),
            "K=8（実測承認点 4096 未満）は K ガードにより非適用のはずです"
        );
    }

    /// parity 非後退契約（イシュー #491）: 基本版 WMMA(TF32) カーネル
    /// （[`CudaGemm::wmma_tf32`] フィールド）専用の非後退ゲート。
    ///
    /// `run_wmma_tf32`（本番唯一の公開 API）は opt カーネルが利用可能な
    /// 環境では常に opt を優先するため（`run_wmma_tf32` ドキュメンテーション
    /// コメント参照）、公開 API 経由では基本版カーネル単独を検査できない。
    /// 本テストは同一モジュール内から `self.wmma_tf32`／
    /// `run_wmma_f32_kernel`（いずれも private）へ直接アクセスすることで、
    /// 公開 API・feature を一切増やさずにこの検査を実現する
    /// （上記 `parity_baseline_fixture` モジュールコメント・PR #640
    /// codex-review 指摘対応参照）。
    ///
    /// fail-closed 契約: 記録済みベースライン行の provenance が未確定
    /// （`ParityBaseline::baseline_provenance_unconfirmed == true`）の
    /// 場合、`assert_no_parity_regression` 側が必ず panic する（黙って
    /// skip しない。`tests/common/parity_baseline.rs` 参照）。実機再測定で
    /// 確定値を記録し `false` へ更新するまで、本テストは実機実行のたびに
    /// fail し続ける契約であり、これは意図した挙動である（実機テストの
    /// 恒常 fail は本リポで既知の受け入れ済み状態。
    /// `docs/backend-cuda-real-device-testing.md` §5.3・§7 参照）。
    #[test]
    #[ignore = "CUDA 実機（compute capability 8.0 以降）必須"]
    fn wmma_tf32_basic_kernel_parity_does_not_regress() {
        let device =
            CudaDevice::new(0).expect("CUDA device must be available on ignored test runner");
        let gemm = CudaGemm::new(&device).expect("WMMA(TF32) kernel compilation must succeed");

        let func = gemm.wmma_tf32.as_ref().expect(
            "basic WMMA(TF32) kernel must be available on this ignored test runner (reason: \
             see wmma_tf32_error)",
        );

        let mut failures: Vec<String> = Vec::new();

        for baseline in super::parity_baseline_fixture::BASELINES
            .iter()
            .filter(|b| b.path == super::parity_baseline_fixture::ParityPath::WmmaTf32)
        {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut rng = bench_harness::rng::Xorshift64Star::new(baseline.seed);
                let a = rng.fill_vec((baseline.m as usize) * (baseline.k as usize));
                let b = rng.fill_vec((baseline.k as usize) * (baseline.n as usize));

                let mut c_ref = vec![0.0f32; (baseline.m as usize) * (baseline.n as usize)];
                fandhe_ai_backend_cpu::matmul_reference_fma(
                    &a,
                    &b,
                    &mut c_ref,
                    baseline.m as usize,
                    baseline.n as usize,
                    baseline.k as usize,
                )
                .expect(
                    "matmul_reference_fma shape validation must pass for well-formed baseline \
                     input",
                );

                validate_gemm_dims(a.len(), b.len(), baseline.m, baseline.n, baseline.k)
                    .expect("baseline fixture shapes must be valid GEMM dimensions");
                validate_wmma_tf32_k_bound(baseline.k)
                    .expect("baseline fixture k must satisfy WMMA(TF32) k bound");

                let c_gpu = gemm
                    .run_wmma_f32_kernel(func, &a, &b, baseline.m, baseline.n, baseline.k)
                    .expect(
                        "basic WMMA(TF32) kernel execution must succeed on this ignored test \
                         runner",
                    );

                let report = fandhe_ai_backend_cpu::compare(&c_gpu, &c_ref)
                    .expect("shape must match baseline fixture");

                super::parity_baseline_fixture::assert_no_parity_regression(
                    baseline.context,
                    &report,
                    baseline,
                );
            }));
            if let Err(err) = result {
                let msg = err
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "panic (詳細不明)".to_string());
                failures.push(format!("{}: {msg}", baseline.context));
            }
        }

        assert!(
            failures.is_empty(),
            "parity 非後退契約 FAIL（{} 件）:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    /// parity 非後退契約（イシュー #491・#500）: opt カーネル
    /// （[`CudaGemm::wmma_tf32_opt`] フィールド）専用の非後退ゲート。
    ///
    /// **PR #678 codex-review P1 指摘対応**: `run_wmma_tf32`（公開唯一の
    /// API）はイシュー #500 で追加された TF32 opt-staged カーネルが利用
    /// 可能かつ cp.async 16 バイト整列条件を満たす形状では staged 経路を
    /// 最優先で選ぶため（`run_wmma_tf32` ドキュメンテーションコメント
    /// 参照）、公開 API 経由では opt カーネル単独を検査できない
    /// （`tests/parity_nonregression.rs` の旧実装はこの分岐を知らずに
    /// `wmma_tf32_opt_available()` の確認だけで opt 専用と誤認しており、
    /// staged 経路の回帰を opt の非後退として黙って見逃す・opt 自体の
    /// 回帰を検出できない、という「opt 非後退テストが staged 経路へ
    /// すり替わる」欠陥があった）。本テストは
    /// [`wmma_tf32_basic_kernel_parity_does_not_regress`] と同型のパターンで
    /// 同一モジュール内から `self.wmma_tf32_opt`／`run_wmma_tf32_opt_kernel`
    /// （いずれも private）へ直接アクセスし、3 段選択を経由せず opt
    /// カーネルを強制実行することで、公開 API・feature を一切増やさずに
    /// この検査を実現する。
    #[test]
    #[ignore = "CUDA 実機（compute capability 8.0 以降）必須"]
    fn wmma_tf32_opt_kernel_parity_does_not_regress() {
        let device =
            CudaDevice::new(0).expect("CUDA device must be available on ignored test runner");
        let gemm = CudaGemm::new(&device).expect("WMMA(TF32) kernel compilation must succeed");

        let func = gemm.wmma_tf32_opt.as_ref().expect(
            "opt WMMA(TF32) kernel must be available on this ignored test runner (reason: see \
             wmma_tf32_opt_error)",
        );

        let mut failures: Vec<String> = Vec::new();

        for baseline in super::parity_baseline_fixture::BASELINES
            .iter()
            .filter(|b| b.path == super::parity_baseline_fixture::ParityPath::WmmaTf32Opt)
        {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut rng = bench_harness::rng::Xorshift64Star::new(baseline.seed);
                let a = rng.fill_vec((baseline.m as usize) * (baseline.k as usize));
                let b = rng.fill_vec((baseline.k as usize) * (baseline.n as usize));

                let mut c_ref = vec![0.0f32; (baseline.m as usize) * (baseline.n as usize)];
                fandhe_ai_backend_cpu::matmul_reference_fma(
                    &a,
                    &b,
                    &mut c_ref,
                    baseline.m as usize,
                    baseline.n as usize,
                    baseline.k as usize,
                )
                .expect(
                    "matmul_reference_fma shape validation must pass for well-formed baseline \
                     input",
                );

                validate_gemm_dims(a.len(), b.len(), baseline.m, baseline.n, baseline.k)
                    .expect("baseline fixture shapes must be valid GEMM dimensions");
                validate_wmma_tf32_opt_k_bound(baseline.k)
                    .expect("baseline fixture k must satisfy WMMA(TF32) opt k bound");

                let c_gpu = gemm
                    .run_wmma_tf32_opt_kernel(func, &a, &b, baseline.m, baseline.n, baseline.k)
                    .expect(
                        "opt WMMA(TF32) kernel execution must succeed on this ignored test \
                         runner",
                    );

                let report = fandhe_ai_backend_cpu::compare(&c_gpu, &c_ref)
                    .expect("shape must match baseline fixture");

                super::parity_baseline_fixture::assert_no_parity_regression(
                    baseline.context,
                    &report,
                    baseline,
                );
            }));
            if let Err(err) = result {
                let msg = err
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "panic (詳細不明)".to_string());
                failures.push(format!("{}: {msg}", baseline.context));
            }
        }

        assert!(
            failures.is_empty(),
            "parity 非後退契約 FAIL（{} 件）:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    /// [`wmma_tf32_opt_kernel_parity_does_not_regress`] と同一の private
    /// field 経由アクセス（`self.wmma_tf32_opt`／`run_wmma_tf32_opt_kernel`）
    /// で `run_wmma_tf32_opt_kernel` を CPU 参照実装と直接照合するヘルパー。
    /// 3 段選択（`run_wmma_tf32`）を経由しないため、cp.async 整列形状でも
    /// opt-staged カーネルへ横取りされず opt カーネル固有のタイル境界
    /// （ブロックタイル 64、共有メモリ K タイル 16）を確実に踏む。
    ///
    /// **イシュー #1106（案 A）**: 本ヘルパーが使う
    /// [`fandhe_ai_backend_cpu::assert_parity`]（複合判定そのものでの厳密
    /// ゼロ fail 判定）は、GB10 実機実測（#1106 reopen コメント・診断ダンプ
    /// `wmma_tf32_opt_kernel_parity_diagnostic_dump_issue_1106`〈修正確定
    /// につき削除済み〉）により、opt カーネルの大半の形状（TF32 丸めの
    /// K 方向蓄積により非ゼロ fail_count を持つのが既知の恒常特性。
    /// opt/basic bit-identical・sm_86/GB10 世代間差分なし。
    /// `docs/perf/cuda-tensor-core-tolerance-opt-remeasurement.md` §5〜§7）
    /// では原理的に成立しないことが判明した。ゼロ fail が実際に成立する
    /// のは 1x1x1（sub-K-tile）のみであり、[`wmma_tf32_opt_kernel_matches_reference_across_shapes`]
    /// はこの 1 形状のみを検査する。非ゼロ fail が判明した残り 8 形状
    /// （64×64×64・128×128×128・512×512×512〈2 シード〉・63×65×33・
    /// 65×63×17・64×96×256・512×512×4096・4096×4096×4096）は
    /// `ParityBaseline::BASELINES` へ実測値付きで移し、
    /// [`wmma_tf32_opt_kernel_parity_does_not_regress`]（baseline 非後退
    /// 方式）が検査する（旧 `wmma_tf32_opt_kernel_k4096_stress` は全ケースが
    /// この移管対象になったため削除済み）。tolerance 定数
    /// （`RELATIVE_TOLERANCE`/`ABSOLUTE_RESCUE_THRESHOLD`）は変更していない
    /// （ユーザー承認 2026-09-02）。
    fn assert_wmma_tf32_opt_kernel_parity(
        gemm: &CudaGemm,
        func: &CudaFunction,
        context: &str,
        seed: u64,
        m: u32,
        n: u32,
        k: u32,
    ) {
        let mut rng = bench_harness::rng::Xorshift64Star::new(seed);
        let a = rng.fill_vec((m as usize) * (k as usize));
        let b = rng.fill_vec((k as usize) * (n as usize));

        let mut c_ref = vec![0.0f32; (m as usize) * (n as usize)];
        fandhe_ai_backend_cpu::matmul_reference_fma(
            &a, &b, &mut c_ref, m as usize, n as usize, k as usize,
        )
        .expect("matmul_reference_fma shape validation must pass for well-formed test input");

        validate_gemm_dims(a.len(), b.len(), m, n, k)
            .expect("test shape must be a valid GEMM dimension");
        validate_wmma_tf32_opt_k_bound(k).expect("test k must satisfy WMMA(TF32) opt k bound");

        let c_gpu = gemm
            .run_wmma_tf32_opt_kernel(func, &a, &b, m, n, k)
            .expect("opt WMMA(TF32) kernel execution must succeed on this ignored test runner");

        fandhe_ai_backend_cpu::assert_parity(context, &c_gpu, &c_ref);
    }

    /// opt カーネル**単独**の厳密ゼロ fail 判定テスト（PR #678
    /// codex-review P1 再指摘対応・イシュー #1106 案 A で対象形状を縮小）。
    ///
    /// GB10 実機実測（[`assert_wmma_tf32_opt_kernel_parity`] ドキュメン
    /// テーションコメント参照）により、`assert_parity`（厳密ゼロ fail
    /// 判定）が実際に成立するのは 1x1x1（sub-K-tile。K 方向蓄積が発生
    /// せず TF32 丸め誤差が蓄積しない）のみと判明した。他の 8 形状
    /// （旧 `cases` に含まれていた 64×64×64・128×128×128・512×512×512・
    /// 63×65×33・65×63×17・64×96×256 と、旧 `wmma_tf32_opt_kernel_k4096_stress`
    /// の 512×512×4096・4096×4096×4096）は `ParityBaseline::BASELINES`
    /// （`wmma_tf32_opt_kernel_parity_does_not_regress` が検査）へ移管した。
    #[test]
    #[ignore = "CUDA 実機（compute capability 8.0 以降）必須"]
    fn wmma_tf32_opt_kernel_matches_reference_across_shapes() {
        let device =
            CudaDevice::new(0).expect("CUDA device must be available on ignored test runner");
        let gemm = CudaGemm::new(&device).expect("WMMA(TF32) kernel compilation must succeed");

        let func = gemm.wmma_tf32_opt.as_ref().expect(
            "opt WMMA(TF32) kernel must be available on this ignored test runner (reason: see \
             wmma_tf32_opt_error)",
        );

        // seed は 3006（元の 7 ケース配列での 1x1x1 の位置 idx=6 に対応する
        // 3000+6）を直接指定する。案 A の縮小前は `3000 + idx` で自動算出
        // していたが、配列を 1 要素へ縮小すると `idx` が 0 に戻り、実測して
        // いない seed=3000（元は 64x64x64 用）が (1,1,1) 形状に誤って
        // 適用されてしまう（イシュー #1106 GB10 全件洗い出しで発覚したバグ。
        // 実測は seed=3006〈0xbbe〉のみ。GB10 実機で fail_count=0/1 を確認
        // 済み。`docs/perf/cuda-parity-baseline.md` §10.5 参照）。
        assert_wmma_tf32_opt_kernel_parity(
            &gemm,
            func,
            "opt kernel shape m=1 n=1 k=1",
            3006,
            1,
            1,
            1,
        );
    }

    /// #500 の目的（cp.async 多段化・fragment 先読みによる TF32 経路の性能
    /// 改善）の実測本体: staged カーネルが opt カーネルを上回ることを、
    /// 同一実行内で 5 回計測した中央値で確認する（`.claude/rules/
    /// coding-rust.md`「ベンチは 5 回計測の中央値」）。
    ///
    /// **PR #678 codex-review P2 指摘対応**: `tests/gemm_wmma_tf32_staged.rs`
    /// の旧実装は独立クレート扱いのため公開 API 経由でしか計測できず、
    /// `run_wmma_tf32`（公開 API）は staged 選択後は opt 単体を分離計測
    /// できないため、doc comment・関数名が主張する「opt を上回る」ことを
    /// 実際には検証していなかった（比較対象が `run_tiled_f32` にすり替わる。
    /// codex-review 指摘）。本テストは `wmma_tf32_opt_kernel_parity_does_not_regress`
    /// と同じ手段（同一モジュール内から `self.wmma_tf32_staged`／
    /// `self.wmma_tf32_opt`（いずれも private）へ直接アクセス）で、staged・
    /// opt 双方を 3 段選択を経由せず強制実行し、同一実行内で TFLOPS を
    /// 直接比較する。`tests/gemm_wmma_tf32_staged.rs::
    /// wmma_tf32_staged_exceeds_tiled_f32_tflops_at_4096`（公開 API 経由の
    /// tiled 比較。受け入れ基準「4096 の対 PyTorch 比が 25.64% を上回る」の
    /// 実測本体）とは別軸の検査である。
    #[test]
    #[ignore = "CUDA 実機（compute capability 8.0 以降）必須。実測記録は \
                docs/perf/cuda-gemm-wmma-tf32-phase-b.md"]
    fn wmma_tf32_staged_kernel_exceeds_opt_kernel_tflops_at_4096() {
        use std::time::Instant;

        let device =
            CudaDevice::new(0).expect("CUDA device must be available on ignored test runner");
        let gemm = CudaGemm::new(&device).expect("WMMA(TF32) kernel compilation must succeed");

        let staged_func = gemm.wmma_tf32_staged.as_ref().expect(
            "staged WMMA(TF32) kernel must be available on this ignored test runner so that the \
             TFLOPS comparison actually exercises the staged kernel (reason: see \
             wmma_tf32_staged_error)",
        );
        let opt_func = gemm.wmma_tf32_opt.as_ref().expect(
            "opt WMMA(TF32) kernel must be available on this ignored test runner so that the \
             comparison baseline is the actual optimized kernel (reason: see wmma_tf32_opt_error)",
        );

        let (m, n, k) = (4096u32, 4096u32, 4096u32);
        let mut rng = bench_harness::rng::Xorshift64Star::new(0xACE1);
        let a = rng.fill_vec((m as usize) * (k as usize));
        let b = rng.fill_vec((k as usize) * (n as usize));

        let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);

        let median_tflops = |run: &dyn Fn() -> Vec<f32>| -> f64 {
            // warmup（NVRTC JIT・クロック遷移の影響を計測から除外する）。
            let _ = run();
            let mut samples = Vec::with_capacity(5);
            for _ in 0..5 {
                let start = Instant::now();
                let _ = run();
                samples.push(start.elapsed().as_secs_f64());
            }
            samples.sort_by(|x, y| x.partial_cmp(y).expect("elapsed seconds must not be NaN"));
            let median = samples[samples.len() / 2];
            (flops / median) / 1e12
        };

        let opt_tflops = median_tflops(&|| {
            gemm.run_wmma_tf32_opt_kernel(opt_func, &a, &b, m, n, k)
                .expect("opt WMMA(TF32) kernel must succeed on CUDA-equipped test runner")
        });
        let staged_tflops = median_tflops(&|| {
            gemm.run_wmma_tf32_staged_kernel(staged_func, &a, &b, m, n, k)
                .expect("staged WMMA(TF32) kernel must succeed on CUDA-equipped test runner")
        });

        assert!(
            staged_tflops > opt_tflops,
            "staged 経路（{staged_tflops:.3} TFLOPS）が opt 経路（{opt_tflops:.3} TFLOPS）を \
             上回りませんでした（M=N=K=4096）"
        );
    }

    #[test]
    fn validate_gemm_dims_accepts_matching_lengths() {
        assert!(validate_gemm_dims(2 * 3, 3 * 4, 2, 4, 3).is_ok());
    }

    /// [`validate_batched_gemm_dims`]（イシュー #1716）の受理・拒否を
    /// 検査する（GPU 不要の純関数）。
    #[test]
    fn validate_batched_gemm_dims_accepts_matching_lengths() {
        // batch=3・m=2, k=3, n=4 → a_len=3*6=18, b_len=3*12=36。
        assert!(validate_batched_gemm_dims(3, 18, 36, 2, 4, 3).is_ok());
    }

    #[test]
    fn validate_batched_gemm_dims_rejects_a_len_mismatch() {
        let err = validate_batched_gemm_dims(3, 17, 36, 2, 4, 3).unwrap_err();
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    #[test]
    fn validate_batched_gemm_dims_rejects_b_len_mismatch() {
        let err = validate_batched_gemm_dims(3, 18, 35, 2, 4, 3).unwrap_err();
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    #[test]
    fn validate_batched_gemm_dims_delegates_i32_bound_check_to_validate_gemm_dims() {
        // per-batch の m*k・k*n・m*n いずれかが i32::MAX を超える形状は
        // `validate_gemm_dims` の既存 i32 積ガードにより batch=1 でも
        // 拒否される（`validate_gemm_dims_rejects_mk_product_exceeding_i32_max`
        // と同型のケースを batch 経由で再検査）。
        let m: u32 = 1 << 16;
        let k: u32 = (1 << 15) + 1;
        let a_len = (m as usize) * (k as usize);
        let err = validate_batched_gemm_dims(1, a_len, k as usize, m, 1, k).unwrap_err();
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    #[test]
    fn validate_batched_gemm_dims_rejects_batch_mul_mk_overflow() {
        // per-batch の m*k（=2*1=2）自体は usize に収まるが、
        // batch=usize::MAX を掛けると usize でオーバーフローするケース。
        // `a_len`/`b_len` の実値は `checked_mul` のオーバーフロー検査が
        // 先に発火するため任意でよい。
        let err =
            validate_batched_gemm_dims(usize::MAX, usize::MAX, usize::MAX, 2, 1, 1).unwrap_err();
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    /// Cursor Bugbot 指摘（PR #1841）の回帰テスト。`k == 0` では per-batch
    /// `m*k`/`k*n` がいずれも 0 になり `expected_a_len`/`expected_b_len`
    /// 検査が `a_len=0`/`b_len=0` で自明に通過するため、`m*n` が大きい
    /// 形状では `run_tiled_f32_batched` の zero-fill 経路（`vec![0.0f32;
    /// batch * mn]`）・`alloc_uninit_f32(batch * mn)` が使う `batch*m*n`
    /// の usize オーバーフローが `m*k`/`k*n` の検査だけでは拒否されない
    /// 欠落があった。`checked_gemm_batched_output_len` の追加検証により
    /// 拒否されることを確認する。
    #[test]
    fn validate_batched_gemm_dims_rejects_batch_mul_mn_overflow_when_k_is_zero() {
        // m=n=32768（2^15）で m*n=2^30 は i32::MAX 未満のため
        // `validate_gemm_dims` 内の i32 積ガードは通過する。k=0 のため
        // mk=kn=0・a_len=b_len=0 で expected_a_len/expected_b_len 検査も
        // 素通りする。batch=usize::MAX を掛けると batch*m*n の
        // `checked_mul` が usize オーバーフローで None を返す。
        let m: u32 = 1 << 15;
        let n: u32 = 1 << 15;
        let batch: usize = usize::MAX;
        let err = validate_batched_gemm_dims(batch, 0, 0, m, n, 0).unwrap_err();
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    /// 上記の姉妹テスト: `batch*m*n` 自体は `usize` に収まるが、
    /// `f32` 要素込みのバイトサイズが `isize::MAX`（`Vec` の allocation
    /// 上限）を超える形状も拒否されることを確認する
    /// （`checked_gemm_batched_output_len` のバイト上限検査。`k == 0`
    /// で `m*k`/`k*n` の検査を迂回する経路）。
    #[test]
    fn validate_batched_gemm_dims_rejects_batch_mul_mn_byte_overflow_when_k_is_zero() {
        // m=n=32768（mn=2^30）・batch=3*2^30 で total=batch*mn=3*2^60。
        // total*4（バイトサイズ）=3*2^62 は u64::MAX 未満で乗算自体は
        // オーバーフローしないが、isize::MAX（2^63-1）を超えるため
        // `checked_gemm_batched_output_len` の明示的なバイト上限検査
        // （`bytes > isize::MAX as usize`）で拒否される。
        let m: u32 = 1 << 15;
        let n: u32 = 1 << 15;
        let batch: usize = 3usize << 30;
        let err = validate_batched_gemm_dims(batch, 0, 0, m, n, 0).unwrap_err();
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    /// [`select_tiled_f32_kernel`]（`tiled_f32_kernel_kind` 経由）の
    /// 選択結果が、[`CudaGemm::run_tiled_f32_batched`] が渡す
    /// `a_offset = i * m * k`（バッチインデックス `i` ごとに変化する）
    /// に依らず、per-batch（`a_offset = 0`）と一致することを検査する
    /// （イシュー #1716。`run_tiled_f32_batched` doc コメント「数値契約
    /// （bit 同一）」節の機械的固定）。
    ///
    /// 整列形状（`n % 4 == 0 && k % 4 == 0`）では `k % 4 == 0` から
    /// `i * m * k` が常に 4 要素の倍数になるため（`n` 側の条件には
    /// 依存しない）全バッチで `Pipeline` が選ばれ、非整列形状では
    /// `tiled_pipeline_alignment_ok` 自体が false のため `a_offset` に
    /// 関わらず常に `Classic` になる。
    #[test]
    fn tiled_f32_kernel_kind_is_uniform_across_batch_offsets_when_aligned() {
        let (n, k) = (256u32, 256u32);
        let baseline = tiled_f32_kernel_kind(true, 0, n, k);
        assert_eq!(baseline, TiledF32Kernel::Pipeline);
        for m in [1usize, 3, 7, 64] {
            for i in 0..8usize {
                let a_offset = i * m * (k as usize);
                assert_eq!(
                    a_offset % 4,
                    0,
                    "k%4==0 の整列形状では m/i に依らず a_offset は常に 4 要素の倍数のはず \
                     (m={m}, i={i})"
                );
                assert_eq!(
                    tiled_f32_kernel_kind(true, a_offset, n, k),
                    baseline,
                    "整列形状でのバッチオフセットはカーネル選択を変えないはず \
                     (m={m}, i={i}, a_offset={a_offset})"
                );
            }
        }
    }

    /// `check_batched_base_alignment`（#4563）: base 0 は常に可、Pipeline 対象形状で a・b いずれかの
    /// base が 4 の倍数でなければ拒否、対象外形状（n または k が 4 の倍数でない）は classic のため可。
    #[test]
    fn batched_base_alignment_check_rejects_only_pipeline_shapes() {
        assert!(check_batched_base_alignment(true, 0, 0, 256, 256).is_ok());
        assert!(check_batched_base_alignment(true, 4, 8, 256, 256).is_ok());
        assert!(matches!(
            check_batched_base_alignment(true, 1, 0, 256, 256),
            Err(CudaError::UnsupportedLaunchLayout { .. })
        ));
        assert!(matches!(
            check_batched_base_alignment(true, 0, 6, 256, 256),
            Err(CudaError::UnsupportedLaunchLayout { .. })
        ));
        assert!(check_batched_base_alignment(true, 1, 3, 257, 256).is_ok());
        assert!(check_batched_base_alignment(true, 1, 3, 256, 255).is_ok());
    }

    /// #4573: pipeline カーネルが無い環境は常に classic を選ぶため、非整列 base も拒否しない
    /// （カーネル選択 `tiled_f32_kernel_kind` と同じ条件）。拒否と Pipeline 選択が同値であることも見る。
    #[test]
    fn batched_base_alignment_check_accepts_unaligned_base_without_pipeline() {
        assert!(check_batched_base_alignment(false, 1, 0, 256, 256).is_ok());
        assert!(check_batched_base_alignment(false, 0, 6, 256, 256).is_ok());
        for (a, b) in [(0usize, 0usize), (1, 0), (0, 6), (4, 8)] {
            for avail in [false, true] {
                let rejected = check_batched_base_alignment(avail, a, b, 256, 256).is_err();
                let pipeline =
                    tiled_f32_kernel_kind(avail, 0, 256, 256) == TiledF32Kernel::Pipeline;
                let aligned = tiled_pipeline_offset_aligned(a) && tiled_pipeline_offset_aligned(b);
                assert_eq!(rejected, pipeline && !aligned);
            }
        }
    }

    /// 否定ガード（#4573）: 常駐 GEMM の入口シグネチャに offset を自己申告する引数を戻させない
    /// （ソースの棚卸し。検索語は自己一致を避けるため分割して組む）。
    #[test]
    fn resident_gemm_entry_signatures_have_no_declared_offset_param() {
        let src = include_str!("gemm.rs");
        let needle_tail = format!("_offset: {}", "usize");
        for name in [
            "launch_tiled_f32_resident",
            "launch_tiled_f32_resident_nt",
            "launch_gemm_dinput_device",
            "launch_gemm_dw_device",
        ] {
            let head = format!("pub(crate) fn {name}(");
            let start = src
                .find(&head)
                .unwrap_or_else(|| panic!("{name} not found"));
            let rest = &src[start..];
            let end = rest.find(") ->").expect("signature end");
            assert!(
                !rest[..end].contains(&needle_tail),
                "{name} must take BasedArg, not a declared offset"
            );
        }
    }

    #[test]
    fn tiled_f32_kernel_kind_is_uniform_across_batch_offsets_when_unaligned() {
        // n=257（4 の倍数でない）→ pipeline_available/a_offset に依らず
        // 常に Classic（tiled_pipeline_alignment_ok が false のため）。
        let (n, k) = (257u32, 256u32);
        let baseline = tiled_f32_kernel_kind(true, 0, n, k);
        assert_eq!(baseline, TiledF32Kernel::Classic);
        for m in [1usize, 3, 7] {
            for i in 0..8usize {
                let a_offset = i * m * (k as usize);
                assert_eq!(tiled_f32_kernel_kind(true, a_offset, n, k), baseline);
            }
        }
    }

    #[test]
    fn validate_gemm_dims_rejects_a_len_mismatch() {
        let err = validate_gemm_dims(5, 12, 2, 4, 3).unwrap_err();
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    #[test]
    fn validate_gemm_dims_rejects_b_len_mismatch() {
        let err = validate_gemm_dims(6, 11, 2, 4, 3).unwrap_err();
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    #[test]
    fn validate_gemm_dims_rejects_mk_overflow() {
        let err = validate_gemm_dims(0, 0, u32::MAX, 1, u32::MAX).unwrap_err();
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    #[test]
    fn validate_gemm_dims_rejects_i32_max_exceeding_dims() {
        // usize (64bit) では m*k はオーバーフローしないが、カーネル引数
        // が i32 のため i32::MAX 超過は別途拒否される必要がある。
        let m = (i32::MAX as u32) + 1;
        let a_len = m as usize;
        let err = validate_gemm_dims(a_len, 1, m, 1, 1).unwrap_err();
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    #[test]
    fn validate_gemm_dims_accepts_zero_m_or_n_as_noop_shape() {
        // m==0／n==0 は `backend-cpu::gemm_naive` と同じ no-op 形状として
        // 許容する（Cursor Bugbot 指摘 #240。カーネル起動自体は `run_naive_*`
        // 側の早期 return で回避するため、検証自体は拒否しない）。
        assert!(validate_gemm_dims(0, 3 * 4, 0, 4, 3).is_ok());
        assert!(validate_gemm_dims(4 * 3, 0, 4, 0, 3).is_ok());
    }

    #[test]
    fn validate_gemm_dims_rejects_mk_product_exceeding_i32_max() {
        // m*k は usize（64bit）に収まるが、カーネル側の `row * k + p` は
        // i32 算術のためインデックスがラップしうる（Cursor Bugbot 指摘
        // #240）。m/n/k 個々は i32::MAX 以下でも積が超過するケースを拒否する。
        //
        // Cursor Bugbot 指摘（PR #240 再指摘）: a_len/b_len を
        // validate_gemm_dims の長さチェック（mk/kn との一致検査）を
        // 通過する値にしないと、意図した i32 積ガードに到達する前に
        // 長さ不一致エラーで reject されてしまい、このガードを削除しても
        // テストが pass し続ける（意図した経路をロックできない）。
        // よって b_len は k*n（このケースは n=1 なので k）に正しく合わせる。
        let m: u32 = 1 << 16; // 65536
        let n: u32 = 1;
        let k: u32 = 1 << 16; // 65536 → m*k = 2^32 > i32::MAX
        let a_len = (m as usize) * (k as usize);
        let b_len = (k as usize) * (n as usize);
        let err = validate_gemm_dims(a_len, b_len, m, n, k).unwrap_err();
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    #[test]
    fn validate_gemm_dims_rejects_kn_product_exceeding_i32_max() {
        // 上記と同じ理由で a_len を m*k（このケースは m=1 なので k）に
        // 正しく合わせ、長さチェックを通過させたうえで k*n の積ガードへ
        // 到達させる。
        let m: u32 = 1;
        let k: u32 = 1 << 16;
        let n: u32 = 1 << 16;
        let a_len = (m as usize) * (k as usize);
        let b_len = (k as usize) * (n as usize);
        let err = validate_gemm_dims(a_len, b_len, m, n, k).unwrap_err();
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    #[test]
    fn validate_gemm_dims_rejects_mn_product_exceeding_i32_max() {
        // 上記と同じ理由で b_len を k*n（このケースは k=1 なので n）に
        // 正しく合わせ、長さチェックを通過させたうえで m*n の積ガードへ
        // 到達させる。
        let m: u32 = 1 << 16;
        let n: u32 = 1 << 16;
        let k: u32 = 1;
        let a_len = (m as usize) * (k as usize);
        let b_len = (k as usize) * (n as usize);
        let err = validate_gemm_dims(a_len, b_len, m, n, k).unwrap_err();
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    #[test]
    fn validate_tiled_k_bound_accepts_ordinary_k() {
        assert!(validate_tiled_k_bound(4096).is_ok());
        assert!(validate_tiled_k_bound(0).is_ok());
    }

    #[test]
    fn validate_tiled_k_bound_rejects_k_exceeding_limit() {
        let limit = i32::MAX as u32 - (kernels::TILE - 1);
        assert!(validate_tiled_k_bound(limit).is_ok());
        let err = validate_tiled_k_bound(limit + 1).unwrap_err();
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    // `validate_tiled_k_bound`（`kernels::TILE`=32 基準）を `TILED_F32`
    // （`TILED_F32_BK`=16 基準）にもそのまま流用してよいという判断
    // （同関数のドキュメンテーションコメント参照）は「`TILE` >
    // `TILED_F32_BK`（同関数が計算する上限のほうが厳しい＝安全側）」
    // という前提に依存する。この前提はコメントに文章として書かれて
    // いるのみで機械検証されていなかったため、コンパイル時定数検査で
    // 固定する（レビュー指摘。イシュー #1032）。将来どちらかの定数の
    // 変更で前提が崩れた場合はビルドが失敗し、`TILED_F32` 専用の
    // `k` 上限検証関数の新設が必要になったことに気づける。
    const _: () = assert!(
        kernels::TILE > kernels::TILED_F32_BK,
        "TILE が TILED_F32_BK 以下になったため、\
         validate_tiled_k_bound を TILED_F32 経路へ流用する前提が崩れている"
    );

    #[test]
    fn launch_config_grid_dim_covers_m_and_n_via_div_ceil() {
        // 17x19 を 16x16 ブロックで覆うには grid (2, 2) が必要
        // （div_ceil(17,16)=2, div_ceil(19,16)=2）。
        let cfg = launch_config(17, 19, (16, 16, 1));
        assert_eq!(cfg.grid_dim, (2, 2, 1));
        assert_eq!(cfg.block_dim, (16, 16, 1));
    }

    #[test]
    fn validate_wmma_tf32_k_bound_accepts_ordinary_k() {
        assert!(validate_wmma_tf32_k_bound(4096).is_ok());
        assert!(validate_wmma_tf32_k_bound(0).is_ok());
    }

    #[test]
    fn validate_wmma_tf32_k_bound_rejects_k_exceeding_limit() {
        let limit = i32::MAX as u32 - (kernels::WMMA_TF32_K_TILE - 1);
        assert!(validate_wmma_tf32_k_bound(limit).is_ok());
        let err = validate_wmma_tf32_k_bound(limit + 1).unwrap_err();
        assert!(matches!(err, CudaError::InvalidShape { .. }));
    }

    #[test]
    fn wmma_tf32_launch_config_grid_dim_covers_m_and_n_via_block_tile_div_ceil() {
        // 33x31 を 32x32 ブロックタイルで覆うには grid (1, 2) が必要
        // （div_ceil(31,32)=1 が n=31 に対応する x、div_ceil(33,32)=2 が
        // m=33 に対応する y。`wmma_tf32_launch_config(m, n)` の呼び出し順は
        // launch_config と同じく (m, n) だが、grid_dim は (n 由来, m 由来)
        // の順で構築される）。
        let cfg = wmma_tf32_launch_config(33, 31);
        assert_eq!(cfg.grid_dim, (1, 2, 1));
        // ブロック次元は「タイル一辺」ではなく WMMA_TF32_THREADS（128 スレッド
        // 1 次元）である点が naive/tiled 版の launch_config と異なる
        // （wmma_tf32_launch_config ドキュメンテーションコメント参照）。
        assert_eq!(cfg.block_dim, WMMA_TF32_BLOCK_DIM);
        assert_eq!(cfg.block_dim, (kernels::WMMA_TF32_THREADS, 1, 1));
    }

    #[test]
    fn validate_wmma_tf32_opt_k_bound_accepts_ordinary_k() {
        assert!(validate_wmma_tf32_opt_k_bound(4096).is_ok());
        assert!(validate_wmma_tf32_opt_k_bound(0).is_ok());
    }

    /// PR #256 レビュー指摘（chatgpt-codex-connector）の回帰テスト:
    /// 旧実装（`i32::MAX - (WMMA_TF32_OPT_K_TILE - 1)` の定数近似）は
    /// `2_147_483_633..=2_147_483_640` を安全にもかかわらず `InvalidShape`
    /// として拒否していた。厳密計算版はこの範囲全体を受理し、かつ
    /// [`validate_gemm_dims`] が許容する上限そのもの（`i32::MAX`）まで
    /// 一貫して受理する（`WMMA_TF32_OPT_K_TILE`（16）が `i32::MAX + 1`
    /// （`2^31`）の約数であるため、`k <= i32::MAX` の範囲内で本関数は理論上
    /// 常に `Ok` になる。関数側ドキュメンテーションコメント参照）。
    #[test]
    fn validate_wmma_tf32_opt_k_bound_accepts_full_range_up_to_i32_max() {
        for k in 2_147_483_633u32..=2_147_483_640u32 {
            assert!(
                validate_wmma_tf32_opt_k_bound(k).is_ok(),
                "k={k} must be accepted (largest computed index is exactly i32::MAX, not an overflow)"
            );
        }
        assert!(validate_wmma_tf32_opt_k_bound(i32::MAX as u32).is_ok());
    }

    #[test]
    fn wmma_tf32_opt_launch_config_grid_dim_covers_m_and_n_via_block_tile_div_ceil() {
        // 65x63 を 64x64 ブロックタイルで覆うには grid (1, 2) が必要
        // （div_ceil(63,64)=1 が n=63 に対応する x、div_ceil(65,64)=2 が
        // m=65 に対応する y。wmma_tf32_launch_config のテストと同じ
        // 呼び出し順・grid_dim 順の契約）。
        let cfg = wmma_tf32_opt_launch_config(65, 63);
        assert_eq!(cfg.grid_dim, (1, 2, 1));
        assert_eq!(cfg.block_dim, WMMA_TF32_OPT_BLOCK_DIM);
        assert_eq!(
            cfg.block_dim,
            (kernels_wmma_opt::WMMA_TF32_OPT_THREADS, 1, 1)
        );
    }

    #[test]
    fn wmma_tf32_opt_launch_config_exact_multiple_shape_has_no_extra_tile() {
        let cfg = wmma_tf32_opt_launch_config(128, 192);
        assert_eq!(cfg.grid_dim, (3, 2, 1));
    }

    // ========================================================================
    // TF32 opt-staged（イシュー #500）
    // ========================================================================

    #[test]
    fn validate_wmma_tf32_staged_k_bound_accepts_ordinary_k() {
        assert!(validate_wmma_tf32_staged_k_bound(4096).is_ok());
        assert!(validate_wmma_tf32_staged_k_bound(0).is_ok());
    }

    /// [`validate_wmma_tf32_opt_k_bound_accepts_full_range_up_to_i32_max`]
    /// と同じ根拠。`WMMA_TF32_STAGED_K_TILE`（16）は
    /// `WMMA_TF32_OPT_K_TILE` と同値のため同一の受理範囲を持つ。
    #[test]
    fn validate_wmma_tf32_staged_k_bound_accepts_full_range_up_to_i32_max() {
        for k in 2_147_483_633u32..=2_147_483_640u32 {
            assert!(
                validate_wmma_tf32_staged_k_bound(k).is_ok(),
                "k={k} must be accepted (largest computed index is exactly i32::MAX, not an overflow)"
            );
        }
        assert!(validate_wmma_tf32_staged_k_bound(i32::MAX as u32).is_ok());
    }

    /// [`wmma_tf32_staged_alignment_ok`] が cp.async 16 バイト転送粒度
    /// （f32 4 要素）の整列条件を正しく判定することを検証する
    /// （`gemm_mma.rs::validate_mma_alignment_accepts_multiples_of_eight`
    /// と同方針だが、こちらは 3 段フォールバックの経路選択条件のため
    /// `Result` ではなく `bool` を返す）。
    #[test]
    fn wmma_tf32_staged_alignment_ok_accepts_multiples_of_four_and_rejects_others() {
        assert!(wmma_tf32_staged_alignment_ok(64, 32));
        assert!(wmma_tf32_staged_alignment_ok(4, 4));
        assert!(wmma_tf32_staged_alignment_ok(0, 0));
        assert!(!wmma_tf32_staged_alignment_ok(65, 32)); // n が 4 の倍数でない
        assert!(!wmma_tf32_staged_alignment_ok(64, 33)); // k が 4 の倍数でない
        assert!(!wmma_tf32_staged_alignment_ok(65, 33)); // 両方とも 4 の倍数でない
    }

    #[test]
    fn wmma_tf32_staged_launch_config_grid_dim_covers_m_and_n_via_block_tile_div_ceil() {
        // wmma_tf32_opt_launch_config_grid_dim_covers_m_and_n_via_block_tile_div_ceil
        // と同一形状（ブロックタイルは既存 opt 版と同じ 64×64）。
        let cfg = wmma_tf32_staged_launch_config(65, 63);
        assert_eq!(cfg.grid_dim, (1, 2, 1));
        assert_eq!(cfg.block_dim, WMMA_TF32_STAGED_BLOCK_DIM);
        assert_eq!(
            cfg.block_dim,
            (kernels_wmma_opt::WMMA_TF32_STAGED_THREADS, 1, 1)
        );
    }

    #[test]
    fn wmma_tf32_staged_launch_config_exact_multiple_shape_has_no_extra_tile() {
        let cfg = wmma_tf32_staged_launch_config(128, 192);
        assert_eq!(cfg.grid_dim, (3, 2, 1));
    }

    /// イシュー #856 受け入れ基準（実機検証）: [`CudaGemm::new`]（本番既定
    /// コンストラクタ）が実際に `wmma_tf32_staged_swizzle`（サイズ条件付き
    /// swizzle 変種）を結線していることを確認する
    /// （`gemm_mma.rs::CudaMmaGemm::
    /// mma_f16_new_wires_size_conditional_swizzle_into_production_constructor`
    /// と同型の 3 分岐検査）。
    ///
    /// `#[ignore]`: `CudaDevice::new` が CUDA 実機を要求するため
    /// （本ファイル冒頭コメント「検証状態」）。DGX Spark GB10 等の実機で
    /// `cargo test -p fandhe-ai-backend-cuda --lib --release -- --ignored --nocapture
    /// wmma_tf32_staged_new_wires_size_conditional_swizzle_into_production_constructor`
    /// から実行する。feature 非依存（`wmma_tf32_staged_swizzle`
    /// フィールド・`CudaGemm::new` はいずれも feature ゲートされていない
    /// ため、`internal-diagnostics` を要求しない）。
    #[test]
    #[ignore = "CUDA 実機（compute capability 8.0 以降）必須"]
    fn wmma_tf32_staged_new_wires_size_conditional_swizzle_into_production_constructor() {
        let device =
            CudaDevice::new(0).expect("CUDA device must be available on ignored test runner");
        let production =
            CudaGemm::new(&device).expect("CudaGemm::new must succeed on ignored test runner");

        if !production.wmma_tf32_staged_available() {
            // staged base 自体がこの device で使用不能な場合、swizzle 変種
            // も試みられない契約（`new` 実装参照）。この分岐は
            // `wmma_tf32_staged_available` を主張する他テストで既に
            // カバーされているため、本テストは何もしない。
            return;
        }

        let expected_group_width_if_compile_succeeds =
            device.multiprocessor_count().map(|num_sms| {
                crate::swizzle::select_swizzle_group_width(
                    num_sms,
                    kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_M,
                    kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_N,
                )
            });

        match (
            device.multiprocessor_count(),
            production.wmma_tf32_staged_swizzle_group_width(),
            production.wmma_tf32_staged_swizzle_unavailable_reason(),
        ) {
            (None, actual_group_width, reason) => {
                // 分岐 (a): SM 数取得失敗。
                assert_eq!(
                    actual_group_width, None,
                    "分岐 (a)（SM 数取得失敗）では wmma_tf32_staged_swizzle_group_width は \
                     None のはずです"
                );
                assert_eq!(
                    reason, None,
                    "分岐 (a)（SM 数取得失敗）では \
                     wmma_tf32_staged_swizzle_unavailable_reason は None のはずです \
                     （コンパイル自体を試みていないため）"
                );
            }
            (Some(_), Some(actual_group_width), reason) => {
                // 分岐 (b): SM 数取得成功・コンパイル成功。
                assert_eq!(
                    Some(actual_group_width),
                    expected_group_width_if_compile_succeeds,
                    "分岐 (b)（SM 数取得成功・コンパイル成功）では \
                     wmma_tf32_staged_swizzle_group_width が select_swizzle_group_width の \
                     動的選択幅と一致するはずです"
                );
                assert_eq!(
                    reason, None,
                    "分岐 (b)（コンパイル成功）では \
                     wmma_tf32_staged_swizzle_unavailable_reason は None のはずです"
                );
                // 分岐 (b) では、実測承認点 M=N=K=4096（正方形）で
                // should_launch_wmma_tf32_staged_swizzle が true を返す
                // （＝ launch_wmma_tf32/run_wmma_tf32 が実際に swizzle
                // 変種を起動する）ことも合わせて確認する。
                assert!(
                    production.wmma_tf32_staged_swizzle_applies(4096, 4096, 4096),
                    "分岐 (b) では M=N=K=4096 で swizzle 変種が適用されるはずです"
                );
            }
            (Some(_), None, reason) => {
                // 分岐 (c): SM 数取得成功・コンパイル失敗（fail-soft 縮退）。
                assert!(
                    reason.is_some(),
                    "分岐 (c)（SM 数取得成功・コンパイル失敗）では \
                     wmma_tf32_staged_swizzle_unavailable_reason に失敗理由が記録されている \
                     はずです"
                );
                assert!(
                    !production.wmma_tf32_staged_swizzle_applies(4096, 4096, 4096),
                    "分岐 (c)（変種未保持）では swizzle 変種は適用されないはずです"
                );
            }
        }
    }

    /// イシュー #741 受け入れ基準（実機検証）:
    /// [`CudaGemm::new_with_tf32_staged_swizzle`] が生成する各
    /// `group_width` の変種が、[`CudaGemm::new_without_tf32_staged_swizzle`]
    /// （base。TF32 opt-staged 経路。イシュー #856 で `CudaGemm::new` から
    /// 切替——本番結線後は `new` 自体が形状によって swizzle 変種を選び
    /// うるため、恒久的に swizzle 無適用を保証する本コンストラクタを base
    /// に使う）と**ビット一致**の出力を返すことを確認する。
    ///
    /// swizzle はブロックがどの `(m_block, n_block)` を担当するかの割り当て
    /// のみを変え、各ブロック内部の計算（wmma フラグメントロード・
    /// アキュムレート順序）は変えないため（`kernels_wmma_opt.rs::
    /// wmma_tf32_f32_staged_source_with_swizzle` ドキュメンテーション
    /// コメント参照）、`gemm_mma.rs::
    /// mma_f16_swizzle_variant_matches_base_bit_exact_output` と同じ論法
    /// で tolerance を使わない bit 等値で主張できる（`.claude/rules/
    /// coding-rust.md` の「バックエンド間数値一致テストの許容誤差を単独で
    /// 緩和しない」契約に抵触しない。swizzle 変種間比較はバックエンド間
    /// 比較ではなく同一バックエンド内の実装詳細比較のため tolerance の
    /// 対象外）。
    ///
    /// `group_width` は動的選択結果（`device.multiprocessor_count()`
    /// 実測値ベース）に加え、参考として固定候補 `8`/`16` も検査する
    /// （実装計画 4 節「ステップ 5」）。
    ///
    /// fail-closed（実装計画 4 節「ステップ 5」）: staged カーネルが
    /// `CudaGemm::new` 時点でコンパイル・ロードに失敗する環境では
    /// `wmma_tf32_staged_available()` の assert が先に落ち、本テストが
    /// 静かに basic 経路同士の空比較へ退化しない。
    ///
    /// 形状: 全形状とも staged 整列条件（`n % 4 == 0 && k % 4 == 0`）を
    /// 満たす:
    /// - `(512, 512, 512)`: ブロックタイル（`WMMA_TF32_STAGED_BLOCK_M/N`
    ///   = 64）の整数倍（`num_m_blocks=8`）。group_width=8 では
    ///   `full_groups=1・remainder=0`（remainder 分岐は経由しない）、
    ///   group_width=16 では `full_groups=0・remainder=8`（remainder
    ///   分岐のみ経由）となり、両分岐を候補幅間でカバーする。
    /// - `(80, 136, 160)`: タイル端形状（`m` がブロックタイル非整数倍）。
    /// - `(1088, 256, 2048)`: `gemm_mma.rs` の f16 側 bit 一致テストと
    ///   同じ `full_groups` 分岐形状（`num_m_blocks=17`）を再利用し、
    ///   TF32 側でも full_groups・remainder の両分岐を group_width∈
    ///   {8,16} 双方で経由させる。
    ///
    /// `#[ignore]`: 本セッションは NVRTC 非搭載のため実行できない。DGX
    /// Spark GB10 等の実機で `cargo test -p fandhe-ai-backend-cuda --lib --release
    /// --features internal-diagnostics -- --ignored --nocapture
    /// wmma_tf32_staged_swizzle_variant_matches_base_bit_exact_output` から
    /// 実行する。`internal-diagnostics` feature（既定 off）でのみコンパイル
    /// される（[`CudaGemm::new_with_tf32_staged_swizzle`] 自体が同 feature
    /// でゲートされているため）。
    #[cfg(feature = "internal-diagnostics")]
    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等、compute capability 8.0 以降）必須"]
    fn wmma_tf32_staged_swizzle_variant_matches_base_bit_exact_output() {
        let device =
            CudaDevice::new(0).expect("CUDA device must be available on ignored test runner");
        // イシュー #856: `CudaGemm::new`（本番既定コンストラクタ）ではなく
        // `new_without_tf32_staged_swizzle` を base に使う。本番結線後は
        // `new` 自体が SM 数実測成功時に swizzle 変種を追加コンパイルする
        // ため、`shapes` に将来 M=N=K>=4096 の正方形を追加した場合に `new`
        // のままだと base 自身が swizzle 変種を計測してしまい、本テストが
        // 自明に pass する A/A 誤認へ退化する
        // （`new_without_tf32_staged_swizzle` ドキュメンテーションコメント
        // 「導入理由」節・`examples/gemm_wmma_tf32_swizzle_bench.rs` の同型
        // 是正参照）。
        let base = CudaGemm::new_without_tf32_staged_swizzle(&device)
            .expect("base new_without_tf32_staged_swizzle must succeed on ignored test runner");
        assert!(
            base.wmma_tf32_staged_available(),
            "TF32 opt-staged kernel must be available on ignored test runner \
             (reason: {:?}); a fallback-to-basic comparison would degenerate \
             into a no-op",
            base.wmma_tf32_staged_unavailable_reason()
        );

        let num_sms = device.multiprocessor_count().unwrap_or(1).max(1);
        let dynamic_group_width = crate::swizzle::select_swizzle_group_width(
            num_sms,
            kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_M,
            kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_N,
        );

        // 3 形状のうち (512,512,512) は M=N だが実測承認点 4096 未満のため
        // 現行の should_apply_swizzle では非適用（base に `new` を使っても
        // 現状は A/A 化しない）。上記コメントのとおり将来 4096 級正方形を
        // 追加する場合に備え、base は恒久的に `new_without_tf32_staged_
        // swizzle` を使う契約とする。
        let shapes: [(u32, u32, u32); 3] = [(512, 512, 512), (80, 136, 160), (1088, 256, 2048)];
        let seed: u64 = 424_243;

        for group_width in [dynamic_group_width, 8, 16] {
            let variant = CudaGemm::new_with_tf32_staged_swizzle(&device, group_width)
                .unwrap_or_else(|err| {
                    panic!("group_width={group_width}: new_with_tf32_staged_swizzle failed: {err}")
                });

            for &(m, n, k) in &shapes {
                let mut rng = bench_harness::rng::Xorshift64Star::new(seed);
                let a: Vec<f32> = rng.fill_vec((m as usize) * (k as usize));
                let b: Vec<f32> = rng.fill_vec((k as usize) * (n as usize));

                let base_c = base.run_wmma_tf32(&a, &b, m, n, k).unwrap_or_else(|err| {
                    panic!("base run_wmma_tf32 failed for shape (m={m}, n={n}, k={k}): {err}")
                });
                let variant_c = variant
                    .run_wmma_tf32(&a, &b, m, n, k)
                    .unwrap_or_else(|err| {
                        panic!(
                            "group_width={group_width} run_wmma_tf32 failed for shape \
                         (m={m}, n={n}, k={k}): {err}"
                        )
                    });

                assert_eq!(
                    variant_c, base_c,
                    "shape (m={m}, n={n}, k={k}) group_width={group_width}: swizzle \
                     変種の出力が base と bit 一致しません（remap がブロック内部の \
                     計算・アキュムレート順序に影響していないか確認すること）"
                );
            }
        }
    }

    /// イシュー #1034 受け入れ基準（実機検証）: [`CudaGemm::
    /// new_with_tiled_f32_swizzle`] が生成する本番既定 f32 経路
    /// （`TILED_F32`）の swizzle 変種が、`CudaGemm::new`（base）と
    /// **ビット一致**の出力を返すことを確認する。
    ///
    /// swizzle はブロック割り当て（どの `(m_block, n_block)` をどの物理
    /// ブロックが担当するか）のみを変え、各ブロック内部の積和順序・
    /// アキュムレート方式は変えないため、`wmma_tf32_staged_swizzle_
    /// variant_matches_base_bit_exact_output` と同じ論法で tolerance を
    /// 使わない bit 等値で主張できる（同一バックエンド内の実装詳細比較の
    /// ため `.claude/rules/coding-rust.md` の許容誤差緩和禁止契約の対象
    /// 外）。**本番既定コンストラクタ `CudaGemm::new` は `tiled_f32` へ
    /// サイズ条件付き動的変種を一切構築しない**（`new_with_tiled_f32_
    /// swizzle` ドキュメンテーションコメント「本番結線は本イシューの
    /// スコープ外」節）ため、`wmma_tf32_staged_swizzle_variant_matches_
    /// base_bit_exact_output` と異なり base に専用の `new_without_*`
    /// バリアントは不要（`CudaGemm::new` をそのまま base として使っても
    /// A/A 誤認は生じない）。
    ///
    /// `group_width` は動的選択結果（`device.multiprocessor_count()`
    /// 実測値ベース。`kernels::TILE` x `kernels::TILE` ブロックタイル）に
    /// 加え、参考として固定候補 `8`/`16` も検査する。
    ///
    /// 形状（`kernels::TILE` = 32 を基準に `wmma_tf32_staged_swizzle_
    /// variant_matches_base_bit_exact_output`〈ブロックタイル 64〉と同じ
    /// ブロック数比になるよう縮尺した）:
    /// - `(256, 256, 256)`: `num_m_blocks=8`。group_width=8 では
    ///   `full_groups=1・remainder=0`（remainder 分岐は経由しない）、
    ///   group_width=16 では `full_groups=0・remainder=8`（remainder
    ///   分岐のみ経由）となり、両分岐を候補幅間でカバーする。
    /// - `(80, 136, 160)`: タイル端形状（いずれの次元も `TILE`〈32〉の
    ///   非整数倍。手動境界チェック分岐も併せて踏む）。
    /// - `(544, 256, 2048)`: `num_m_blocks=17`。group_width∈{8,16} 双方で
    ///   full_groups・remainder の両分岐を経由させる（`wmma_tf32_staged_
    ///   swizzle_variant_matches_base_bit_exact_output` の `(1088, 256,
    ///   2048)`〈`num_m_blocks=17`〉と同じブロック数比）。
    ///
    /// `#[ignore]`: 本セッションは NVRTC 非搭載のため実行できない。DGX
    /// Spark GB10 等の実機で `cargo test -p fandhe-ai-backend-cuda --lib --release
    /// --features internal-diagnostics -- --ignored --nocapture
    /// tiled_f32_swizzle_variant_matches_base_bit_exact_output` から実行
    /// する。`internal-diagnostics` feature（既定 off）でのみコンパイル
    /// される（[`CudaGemm::new_with_tiled_f32_swizzle`] 自体が同 feature
    /// でゲートされているため）。
    #[cfg(feature = "internal-diagnostics")]
    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）必須"]
    fn tiled_f32_swizzle_variant_matches_base_bit_exact_output() {
        let device =
            CudaDevice::new(0).expect("CUDA device must be available on ignored test runner");
        let base =
            CudaGemm::new(&device).expect("base CudaGemm::new must succeed on ignored test runner");

        let num_sms = device.multiprocessor_count().unwrap_or(1).max(1);
        // イシュー #1139: #1032（PR #1072）のレジスタブロッキング導入で
        // `TILED_F32` のブロックタイルは `TILE`（32）ではなく `TILED_F32_BM`/
        // `BN`（64）になったため、単位を揃えて選択する（`lib.rs::
        // Diagnostics::tiled_f32_swizzle_group_width` と同じ是正）。
        let dynamic_group_width = crate::swizzle::select_swizzle_group_width(
            num_sms,
            kernels::TILED_F32_BM,
            kernels::TILED_F32_BN,
        );

        let shapes: [(u32, u32, u32); 3] = [(256, 256, 256), (80, 136, 160), (544, 256, 2048)];
        let seed: u64 = 424_244;

        for group_width in [dynamic_group_width, 8, 16] {
            let variant = CudaGemm::new_with_tiled_f32_swizzle(&device, group_width)
                .unwrap_or_else(|err| {
                    panic!("group_width={group_width}: new_with_tiled_f32_swizzle failed: {err}")
                });

            for &(m, n, k) in &shapes {
                let mut rng = bench_harness::rng::Xorshift64Star::new(seed);
                let a: Vec<f32> = rng.fill_vec((m as usize) * (k as usize));
                let b: Vec<f32> = rng.fill_vec((k as usize) * (n as usize));

                // イシュー #1137: base 側は常に classic 版（swizzle 非適用の
                // `kernels::TILED_F32`）で固定する。`run_tiled_f32`（無印）
                // は #1137 以降 cp.async パイプライン版へ形状条件付きで
                // 分岐しうるため、整列形状では base と variant
                // （`new_with_tiled_f32_swizzle` がパイプラインを強制無効化
                // 済み）とでカーネル系統そのものが異なってしまい、swizzle
                // の remap 差分のみを検査するという本テストの前提が崩れる。
                let base_c = base
                    .run_tiled_f32_classic(&a, &b, m, n, k)
                    .unwrap_or_else(|err| {
                        panic!(
                            "base run_tiled_f32_classic failed for shape (m={m}, n={n}, k={k}): {err}"
                        )
                    });
                let variant_c = variant
                    .run_tiled_f32(&a, &b, m, n, k)
                    .unwrap_or_else(|err| {
                        panic!(
                            "group_width={group_width} run_tiled_f32 failed for shape \
                         (m={m}, n={n}, k={k}): {err}"
                        )
                    });

                assert_eq!(
                    variant_c, base_c,
                    "shape (m={m}, n={n}, k={k}) group_width={group_width}: swizzle \
                     変種の出力が base と bit 一致しません（remap がブロック内部の \
                     計算・アキュムレート順序に影響していないか確認すること）"
                );
            }
        }
    }

    /// イシュー #1034 受け入れ基準（実機検証）: [`CudaGemm::
    /// new_with_tiled_f32_swizzle`] の swizzle 変種が CPU 参照実装
    /// （[`fandhe_ai_backend_cpu::matmul_reference_fma`]）と統一複合判定
    /// （相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満。
    /// `.claude/rules/coding-rust.md`）で一致することを確認する。
    ///
    /// `tiled_f32_swizzle_variant_matches_base_bit_exact_output` は変種と
    /// base の**相互**一致のみを検査するため、base 自体が CPU 参照実装と
    /// parity を保っているか（tolerance を用いた真の数値正当性）は別途
    /// 検査する必要がある（`tests/gemm_tiled.rs::
    /// assert_tiled_f32_matches_cpu_reference` が base 側で既に検査
    /// 済みだが、swizzle 変種側も独立して同じ主張を成立させておく）。
    ///
    /// `#[ignore]`: 本セッションは NVRTC 非搭載のため実行できない。DGX
    /// Spark GB10 等の実機で `cargo test -p fandhe-ai-backend-cuda --lib --release
    /// --features internal-diagnostics -- --ignored --nocapture
    /// tiled_f32_swizzle_variant_matches_cpu_reference` から実行する。
    #[cfg(feature = "internal-diagnostics")]
    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等）必須"]
    fn tiled_f32_swizzle_variant_matches_cpu_reference() {
        let device =
            CudaDevice::new(0).expect("CUDA device must be available on ignored test runner");

        let num_sms = device.multiprocessor_count().unwrap_or(1).max(1);
        // イシュー #1139: #1032（PR #1072）のレジスタブロッキング導入で
        // `TILED_F32` のブロックタイルは `TILE`（32）ではなく `TILED_F32_BM`/
        // `BN`（64）になったため、単位を揃えて選択する（`lib.rs::
        // Diagnostics::tiled_f32_swizzle_group_width` と同じ是正）。
        let dynamic_group_width = crate::swizzle::select_swizzle_group_width(
            num_sms,
            kernels::TILED_F32_BM,
            kernels::TILED_F32_BN,
        );

        let shapes: [(u32, u32, u32); 3] = [(256, 256, 256), (80, 136, 160), (544, 256, 2048)];
        let seed: u64 = 424_245;

        for group_width in [dynamic_group_width, 8, 16] {
            let variant = CudaGemm::new_with_tiled_f32_swizzle(&device, group_width)
                .unwrap_or_else(|err| {
                    panic!("group_width={group_width}: new_with_tiled_f32_swizzle failed: {err}")
                });

            for &(m, n, k) in &shapes {
                let mut rng = bench_harness::rng::Xorshift64Star::new(seed);
                let a: Vec<f32> = rng.fill_vec((m as usize) * (k as usize));
                let b: Vec<f32> = rng.fill_vec((k as usize) * (n as usize));

                let mut c_ref = vec![0.0f32; (m as usize) * (n as usize)];
                fandhe_ai_backend_cpu::matmul_reference_fma(
                    &a, &b, &mut c_ref, m as usize, n as usize, k as usize,
                )
                .expect("matmul_reference_fma shape validation must pass for test input");

                let c_gpu = variant
                    .run_tiled_f32(&a, &b, m, n, k)
                    .unwrap_or_else(|err| {
                        panic!(
                            "group_width={group_width} run_tiled_f32 failed for shape \
                         (m={m}, n={n}, k={k}): {err}"
                        )
                    });

                fandhe_ai_backend_cpu::assert_parity(
                    &format!(
                        "tiled f32 swizzle (group_width={group_width}) CPU/GPU parity \
                         (shape m={m} n={n} k={k})"
                    ),
                    &c_gpu,
                    &c_ref,
                );
            }
        }
    }

    /// イシュー #743 受け入れ基準（実機検証）: [`CudaGemm::
    /// new_with_tf32_staged_pads`] が生成する SMEM パディング変種が、
    /// [`CudaGemm::new`]（base）と**ビット一致**の出力を返すことを確認
    /// する。
    ///
    /// パディングはタイル行ストライドのみを変え、各ブロック内部の計算・
    /// アキュムレート順序は変えない（`kernels_wmma_opt.rs::
    /// wmma_tf32_f32_staged_source_with_pads` ドキュメンテーションコメント
    /// 参照）ため、
    /// `wmma_tf32_staged_swizzle_variant_matches_base_bit_exact_output` と
    /// 同じ論法で tolerance を使わない bit 等値で主張できる（同変種間比較は
    /// バックエンド間比較ではなく同一バックエンド内の実装詳細比較のため
    /// `.claude/rules/coding-rust.md` の許容誤差緩和禁止契約の対象外）。
    ///
    /// `(a_pad, b_pad)` 候補: `(WMMA_TF32_STAGED_A_PAD, WMMA_TF32_STAGED_B_PAD)`
    /// （本番既定値と同一構成。恒等変換として byte 完全一致の回帰も兼ねる）
    /// と `(WMMA_TF32_STAGED_A_PAD, WMMA_TF32_STAGED_B_PAD + 4)`（72。
    /// バンクコンフリクト解消候補。本ファイル `WMMA_TF32_STAGED_B_PAD`
    /// 直下コメント参照）。
    ///
    /// `#[ignore]`: 本セッションは NVRTC 非搭載のため実行できない。DGX
    /// Spark GB10 等の実機で `cargo test -p fandhe-ai-backend-cuda --lib --release
    /// --features internal-diagnostics -- --ignored --nocapture
    /// wmma_tf32_staged_pad_variant_matches_base_bit_exact_output` から
    /// 実行する。`internal-diagnostics` feature（既定 off）でのみ
    /// コンパイルされる（[`CudaGemm::new_with_tf32_staged_pads`] 自体が
    /// 同 feature でゲートされているため）。
    #[cfg(feature = "internal-diagnostics")]
    #[test]
    #[ignore = "CUDA 実機（DGX Spark GB10 等、compute capability 8.0 以降）必須"]
    fn wmma_tf32_staged_pad_variant_matches_base_bit_exact_output() {
        let device =
            CudaDevice::new(0).expect("CUDA device must be available on ignored test runner");
        let base =
            CudaGemm::new(&device).expect("base CudaGemm::new must succeed on ignored test runner");
        assert!(
            base.wmma_tf32_staged_available(),
            "TF32 opt-staged kernel must be available on ignored test runner \
             (reason: {:?}); a fallback-to-basic comparison would degenerate \
             into a no-op",
            base.wmma_tf32_staged_unavailable_reason()
        );

        let shapes: [(u32, u32, u32); 3] = [(512, 512, 512), (80, 136, 160), (1088, 256, 2048)];
        let seed: u64 = 743_001;

        let candidates: [(u32, u32); 2] = [
            (
                kernels_wmma_opt::WMMA_TF32_STAGED_A_PAD,
                kernels_wmma_opt::WMMA_TF32_STAGED_B_PAD,
            ),
            (
                kernels_wmma_opt::WMMA_TF32_STAGED_A_PAD,
                kernels_wmma_opt::WMMA_TF32_STAGED_B_PAD + 4,
            ),
        ];

        for (a_pad, b_pad) in candidates {
            let variant = CudaGemm::new_with_tf32_staged_pads(&device, a_pad, b_pad)
                .unwrap_or_else(|err| {
                    panic!("a_pad={a_pad} b_pad={b_pad}: new_with_tf32_staged_pads failed: {err}")
                });

            for &(m, n, k) in &shapes {
                let mut rng = bench_harness::rng::Xorshift64Star::new(seed);
                let a: Vec<f32> = rng.fill_vec((m as usize) * (k as usize));
                let b: Vec<f32> = rng.fill_vec((k as usize) * (n as usize));

                let base_c = base.run_wmma_tf32(&a, &b, m, n, k).unwrap_or_else(|err| {
                    panic!("base run_wmma_tf32 failed for shape (m={m}, n={n}, k={k}): {err}")
                });
                let variant_c = variant
                    .run_wmma_tf32(&a, &b, m, n, k)
                    .unwrap_or_else(|err| {
                        panic!(
                            "a_pad={a_pad} b_pad={b_pad} run_wmma_tf32 failed for shape \
                         (m={m}, n={n}, k={k}): {err}"
                        )
                    });

                assert_eq!(
                    variant_c, base_c,
                    "shape (m={m}, n={n}, k={k}) a_pad={a_pad} b_pad={b_pad}: pad \
                     変種の出力が base と bit 一致しません（パディング変更がタイル \
                     行ストライド以外に影響していないか確認すること）"
                );
            }
        }
    }

    /// イシュー #994 受け入れ基準（実機検証）: [`CudaGemm::
    /// new_tf32_opt_only`]／[`CudaGemm::new_tf32_basic_only`] が、それぞれ
    /// 意図したカーネル種別（可用性フラグ）を強制することを確認する。
    /// 数値一致（誤差分布）は `examples/wmma_tolerance_probe.rs
    /// --tf32-kernel opt/basic` の実機計測（`docs/perf/
    /// cuda-tensor-core-tolerance-opt-remeasurement.md`）側の責務であり、
    /// 本テストは「この診断入口が正しくルーティングを固定するか」のみを
    /// 検証する（数値判定はしない）。
    ///
    /// - `new_tf32_opt_only`: `wmma_tf32_staged_available() == false` かつ
    ///   `wmma_tf32_opt_available() == true` であることを assert する。
    /// - `new_tf32_basic_only`: 両方 `false`（staged・opt とも不能）かつ
    ///   `run_wmma_tf32` が 64×64×64 で `Ok` を返す（basic 経路が実際に
    ///   起動できる）ことを assert する。
    ///
    /// `#[ignore]`: 本セッションは NVRTC 非搭載のため実行できない。DGX
    /// Spark GB10 等の実機で `cargo test -p fandhe-ai-backend-cuda --lib
    /// --release --features internal-diagnostics -- --ignored --nocapture
    /// wmma_tf32_diagnostic_constructors_force_expected_kernel` から実行
    /// する。`internal-diagnostics` feature（既定 off）でのみコンパイル
    /// される（診断コンストラクタ自体が同 feature でゲートされているため）。
    #[cfg(feature = "internal-diagnostics")]
    #[test]
    #[ignore = "CUDA 実機（compute capability 8.0 以降）必須"]
    fn wmma_tf32_diagnostic_constructors_force_expected_kernel() {
        let device =
            CudaDevice::new(0).expect("CUDA device must be available on ignored test runner");

        let opt_only = CudaGemm::new_tf32_opt_only(&device)
            .expect("new_tf32_opt_only must succeed when the opt kernel is available");
        assert!(
            !opt_only.wmma_tf32_staged_available(),
            "new_tf32_opt_only must disable the staged path (routing must fall through to opt)"
        );
        assert!(
            opt_only.wmma_tf32_opt_available(),
            "new_tf32_opt_only must keep the opt kernel available"
        );

        let basic_only = CudaGemm::new_tf32_basic_only(&device)
            .expect("new_tf32_basic_only must succeed when the basic kernel is available");
        assert!(
            !basic_only.wmma_tf32_staged_available(),
            "new_tf32_basic_only must disable the staged path"
        );
        assert!(
            !basic_only.wmma_tf32_opt_available(),
            "new_tf32_basic_only must disable the opt path (routing must fall through to basic)"
        );
        basic_only
            .run_wmma_tf32(&[1.0f32; 64 * 64], &[1.0f32; 64 * 64], 64, 64, 64)
            .expect("run_wmma_tf32 must succeed via the forced basic path for a 64x64x64 shape");
    }
}
