//! Metal バックエンド。`tensor-core` の演算グラフノードを MSL カーネル（simdgroup 系命令を含む）へ変換して実行する。
//!
//! - バインディング: `wgpu` ではなく `objc2-metal` を直接呼ぶ（同一 tiled GEMM で約 2.3 倍速く、`simdgroup_matrix` は WGSL から使えない）。
//!   比較は境界検査省略の正当化に使わない（REQ-8）。根拠は `docs/backend-metal-wgpu-decision.md`。
//! - cfg: `objc2` 系は `cfg(target_os = "macos")` で分離し、FFI 境界の `unsafe` には理由コメントを付す。
//!   [`pad`]・[`tile`]・[`layout`] は FFI に触れない純粋関数群で cfg を付けず、Linux でも単体テストが回る。
//! - 数値契約: `backend-cpu` との一致は「相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満」。
//!   FMA 契約は CPU 参照（`f32::mul_add`）と揃え、カーネルの手動境界検査は省略しない（REQ-8）。
//! - GEMM 経路: `gemm::MetalGemm::dispatch_backend_auto` が `select_gemm_kernel`（`docs/dispatch-rules-design.md`）に従う。
//!   タイル構成は [`tile::select`]（形状のみ）で選ぶ。[`tile::select_with_occupancy`] は `ideal_groups` の係数が暫定のため
//!   `dispatch_auto` へ未結線で、性能非劣化の実機確認（`docs/perf/metal-gemm-occupancy-select.md` §5）後に切り替える（#684）。
//! - f16: `dispatch_f16_*_unverified` は精度未検証のため `#[doc(hidden)]` とし、`ops::MetalBackendOps`・`dispatch_backend_auto` へ
//!   結線しない。`crate::typed_f16` だけが `dispatch_f16_auto_unverified` を呼ぶ。実機検証は #799、統合の承認は #1651 が未了。
//! - 行カーネル: `rmsnorm`・`softmax` は `row_kernel` に経路選択を集約する。`dispatch_sync` が動的 threadgroup memory を
//!   設定できないため 1 パス経路は固定長配列を使う。softmax の CUDA 直接 parity 相手（#594）は未実装。
//! - 転置 view: `layout::classify_2d` が `Some` なら `contiguous()` を介さず strided 経路へ渡し、`None`（stride 0 等）だけコピーする。
//!   `gemm_simdgroup_tiled` 系への転置ロードは未対応（#1037）。設計は `docs/backend-metal-transpose-collapse-design.md`。
//! - コマンドバッファ共有バッチ: `MetalContext::encode`／`synchronize` が担い、`dispatch_sync` は encode + 即 synchronize。
//!   `sgd.rs`・`adam.rs` は `encode` 直結で `DispatchFailureCell` を同一ロック区間で登録し、同期点はホスト実体化だけ。
//!   設計は `docs/backend-metal-command-batching-design.md`。

// `context.rs::MetalContext::encode`／`flush`／`synchronize`
// （イシュー #1017）のうち `objc2-metal` の型に触れない部分（ラベル
// 記録・自動 flush 判定・失敗伝播・診断メッセージ整形）を切り出した
// モジュール。`generic_cache`／`row_kernel`／`pad`／`tile` と同じ設計
// 判断で `cfg(target_os = "macos")` を付けず、Linux（本実装環境・CI）
// でも単体テストが回るようにする。
pub(crate) mod batch_state;
// イシュー #2114: Metal デバイス存在確認キャッシュ（opt-in・既定 OFF）と infer GPU 起動固定費の
// 診断カウンタ。objc2 に触れない純 Rust のため `cfg(target_os = "macos")` を付けず、Linux CI でも
// 状態機械の単体テストが回る（`batch_state` と同じ判断。設計は `fixed_cost_diag.rs` 冒頭）。
// `#[doc(hidden)] pub` は facade（`resolve_ops`）との crate 間結線用の内部面で、facade からは再公開しない。
#[doc(hidden)]
pub mod fixed_cost_diag;
// `buffer.rs::MetalBuffer::read_to_vec` の readback 宛先ポリシー（イシュー
// #2112。既定 OFF・env `FANDHE_AI_METAL_READBACK_DEST` で opt-in）。`objc2`
// 系 FFI に触れない純ロジックのため `batch_state` と同じ判断で cfg を付けず、
// Linux でも単体テストが回る。
pub(crate) mod readback_policy;
// `context.rs::MetalContext::synchronize`／`pool.rs::PooledMetalHandle::
// Drop`（イシュー #1021）が「保留中のプール返却列」へ push・合流する
// 判定ロジック（`objc2` 系 FFI に触れない）を切り出したモジュール。
// `batch_state`／`generic_cache` と同じ設計判断で `cfg(target_os =
// "macos")` を付けず、Linux（本実装環境・CI）でも単体テストが回る
// ようにする（`pool_pending.rs` モジュール冒頭コメント参照）。
#[cfg(target_os = "macos")]
pub mod bce;
// BatchNorm1d／2d 順伝播カーネルの起動 API（イシュー #1736・親
// #1608）。`layer_norm.rs` と同じ「カーネル起動は macOS 限定・
// ホストモデルは Linux 実行可能」の 2 ファイル構成
// （`batch_norm_model.rs` は下記の cfg なしブロックで宣言）。
#[cfg(target_os = "macos")]
pub mod batch_norm;
pub mod batch_norm_model;
#[cfg(target_os = "macos")]
pub mod buffer;
#[cfg(target_os = "macos")]
pub mod context;
pub(crate) mod pool_pending;
// `ops::MetalBackendOps` からのみ参照する内部モジュール（CUDA 側
// `context_cache`〈feat/929-cuda-ctx-cache〉と同じ可視性方針）。
// `MetalContext`／`MetalGemm` 等の公開型はここを経由せず既存の `pub use`
// でも到達可能なため、本モジュール自体は非公開のままでよい。
#[cfg(target_os = "macos")]
pub(crate) mod context_cache;
#[cfg(target_os = "macos")]
pub mod device;
#[cfg(target_os = "macos")]
pub mod elementwise;
#[cfg(target_os = "macos")]
pub mod error;
// `context_cache` のコア判定ロジック（ヒット判定・ビルド・poison 変換）を切り出したモジュール。`pad`／`tile`／`row_kernel` と同じ設計で
// `objc2` 系 FFI に触れないため `cfg(target_os = "macos")` を付けず、Linux CI でも汎用キャッシュ契約
// （ヒットの clone・ビルド失敗の非キャッシュ・poison 時 fail-closed）を検証できる。
#[cfg(target_os = "macos")]
pub mod gemm;
// イシュー #1189: `bench-fandhe --task gemm --mode reuse --phases`
// （framework-compare。CUDA 側イシュー #1182 の Metal 版）の `matmul`
// 区間内訳（upload／encode／commit_wait／readback／host_copy）を実測
// 分解する診断テスト。`gemm::MetalGemm::diag_encode_tiled_nn`
// （`#[cfg(test)] pub(crate)`）・`context_cache::{cached_context,
// cached_gemm}` へ到達する必要があるため、CUDA 側 `gemm_reuse_phase_
// diag_tests.rs` と同じ理由でクレートルートの兄弟モジュールとして
// 配置する。`objc2` 系 FFI 型（`MetalBuffer`・`MetalContext`）に触れる
// ため `cfg(target_os = "macos")` も付ける（`buffer`／`context`／`gemm`
// と同じ判断）。プロダクションコード（`gemm.rs` の既存関数・`buffer.rs`）
// は無変更（`gemm.rs` への追加は新規 `pub(crate)` ヘルパのみ）。
// `context.rs::synchronize` はイシュー #1276 で本体を `synchronize_
// observed`（完了バッチごとのオブザーバ付き）へ切り出し、本番
// `synchronize()` は no-op オブザーバで呼ぶ薄いラッパーへ変更した
// （挙動・エラー伝播・ロック区間は不変。AC-2）。`synchronize_with_gpu_
// timestamps`（`BatchGpuTimestamps` を返す。イシュー #1259 で
// `internal-diagnostics` feature 限定の `pub` へ公開化し
// `examples/gemm_transpose_route_ab_bench.rs` からも到達可能にした。
// 既定ビルドでは `pub(crate)` に絞る。`Cargo.toml` の feature コメント
// 参照）が `kernel_gpu`（GPUStartTime/GPUEndTime）変種の実体。
#[cfg(all(test, target_os = "macos"))]
mod gemm_reuse_phase_diag_tests;
// イシュー #2114: infer（784→256→ReLU→10・batch 64）の wall 時間と GPU busy（GPUStart/EndTime）の
// 差から GPU 起動・同期の固定費を record-only で診断する。`synchronize_with_gpu_timestamps` は
// 既定ビルドで `pub(crate)` のため crate 内部の兄弟モジュールとして置く（`gemm_reuse_phase_diag_tests` と同型）。
#[cfg(all(test, target_os = "macos"))]
mod infer_fixed_cost_diag_tests;
// E2 特殊化版（`spec_source`／`gemm::MetalGemm::new_with_source_
// specialization`。イシュー #1288）の `MTLComputePipelineState` 反射値・
// N=1024/2048/4096 純カーネル時間（GPU タイムスタンプ）を base（function
// constant 経路）/head（ソーステキスト特殊化経路）で before/after 比較
// する診断テスト（イシュー #1289）。`gemm::MetalGemm::
// diag_tile_pipeline_reflection`（`#[cfg(test)] pub(crate)`）・
// `gemm_reuse_phase_diag_tests::run_size_with`（`pub(crate)`。同一
// フェーズ分解ロジックを任意の `MetalGemm` インスタンスで再利用する
// ために本イシューで `pub(crate)` 化）へ到達するため、`gemm_reuse_
// phase_diag_tests` と同じ理由でクレートルートの兄弟モジュールとして
// 配置する。`objc2` 系 FFI 型に触れるため同じ `cfg(all(test,
// target_os = "macos"))` を付ける。プロダクションコード（`gemm.rs`
// の既存関数・`gemm_reuse_phase_diag_tests.rs` の既存フェーズ分解
// ロジック本体）は無変更。
#[cfg(all(test, target_os = "macos"))]
mod gemm_spec_source_diag_tests;
// E3 フラグメントロード方式候補（`tile::FragLoadConfig`。イシュー #1293で
// 実装・bit 一致を自己検証済み）の N=1024/2048/4096 純カーネル時間
// （GPU タイムスタンプ）を 5 候補（`tgp-k1`/`tgp-k2`/`device-legacy`/
// `device-hoisted-k1`/`device-hoisted-k2`）で計測し有効性を判定する
// 診断テスト（イシュー #1295）。`gemm::MetalGemm::new_with_frag_load`
// （`pub`。イシュー #1293）・`gemm_reuse_phase_diag_tests::
// measure_one_phase_trial`（`pub(crate)`）へ到達するため、
// `gemm_spec_source_diag_tests` と同じ理由でクレートルートの兄弟
// モジュールとして配置する。`objc2` 系 FFI 型に触れるため同じ
// `cfg(all(test, target_os = "macos"))` を付ける。プロダクションコード
// （`gemm.rs`／`tile.rs`／`shaders/gemm.metal`）は無変更。
#[cfg(all(test, target_os = "macos"))]
mod gemm_frag_load_diag_tests;
// E4 協調ロードレイアウト候補（`tile::CoopLoadConfig`。イシュー #1298 で
// 実装・bit 一致を自己検証済み）の N=1024/2048/4096 純カーネル時間
// （GPU タイムスタンプ）を 6 候補（`L0-P4`〈本番既定〉/`L0-P0`/`L0-P8`/
// `L1-P0`/`L1-P4`/`L1-P8`）で計測し有効性を判定する診断テスト
// （イシュー #1300）。`gemm::MetalGemm::new_with_coop_load`（`pub`。
// イシュー #1298）・`gemm_reuse_phase_diag_tests::measure_one_phase_
// trial`（`pub(crate)`）・`tile::CoopLoadConfig::pad_elems`／
// `TileConfig::shared_mem_bytes_for_pad`（いずれも `pub(crate)`）へ
// 到達するため、`gemm_frag_load_diag_tests` と同じ理由でクレートルート
// の兄弟モジュールとして配置する。`objc2` 系 FFI 型に触れるため同じ
// `cfg(all(test, target_os = "macos"))` を付ける。プロダクションコード
// （`gemm.rs`／`tile.rs`／`shaders/gemm.metal`）は無変更。
#[cfg(all(test, target_os = "macos"))]
mod gemm_coop_load_diag_tests;
// 協調ロードの threadgroup メモリ格納位置 XOR swizzle 軸（`tile::
// SmemSwizzle`。イシュー #1970 で実装・Linux 実行可能な範囲で bit 一致を
// 自己検証済み）の N=512/1024/2048/4096 純カーネル時間（GPU タイム
// スタンプ）を 7 arm（`L0-P4-S0`〈本番既定〉/`L0-P0-S0`/`L0-P4-S1`/
// `L0-P0-S1`/`L0-P8-S1`/`L0-P4-S2`/`L0-P0-S2`）で計測し有効性を判定する
// 診断テスト。`gemm::MetalGemm::new_with_smem_swizzle`（`pub`。イシュー
// #1970）・`gemm_reuse_phase_diag_tests::measure_one_phase_trial`
// （`pub(crate)`）・`tile::SmemSwizzle`／`CoopLoadConfig::pad_elems`
// （いずれも `pub`／`pub(crate)`）へ到達するため、`gemm_coop_load_diag_
// tests` と同じ理由でクレートルートの兄弟モジュールとして配置する。
// `objc2` 系 FFI 型に触れるため同じ `cfg(all(test, target_os = "macos"))`
// を付ける。プロダクションコード（`gemm.rs`／`tile.rs`／
// `shaders/gemm.metal`）は無変更。
#[cfg(all(test, target_os = "macos"))]
mod gemm_smem_swizzle_diag_tests;
// candle／MLX steel 解析差分由来の GEMM 候補（`UNROLL_LOAD_ENABLED`・candle 相当
// タイル選択との組合せ。イシュー #2110。`docs/perf/metal-gemm-steel-candidates.md`）
// の bit 一致・CPU 参照 parity の自己検証と kernel_gpu 5 run A/B ハーネス。
// `MetalGemm::new_with_steel_candidate`（`#[cfg(test)] pub(crate)`）・
// `tile::STEEL_ARMS`（`#[cfg(test)]`）・`gemm_reuse_phase_diag_tests` の
// `pub(crate)` 面へ到達するため、`gemm_smem_swizzle_diag_tests` と同じ理由で
// クレートルートの兄弟モジュールとして配置し、同じ
// `cfg(all(test, target_os = "macos"))` を付ける。実機実測・結線判断は #2111。
#[cfg(all(test, target_os = "macos"))]
mod gemm_steel_candidate_diag_tests;
// simdgroup 交互配置候補（`FRAG_INTERLEAVE_ENABLED`・index 19。イシュー #3211。
// `docs/perf/metal-gemm-steel-candidates.md` §10）の bit 一致・CPU 参照 parity の
// 自己検証。`MetalGemm::new_with_frag_interleave`（`#[cfg(test)] pub(crate)`）と
// `gemm_reuse_phase_diag_tests` の `pub(crate)` 面へ到達するため
// `gemm_steel_candidate_diag_tests` と同じ理由でクレートルートの兄弟モジュールとして
// 配置し、同じ `cfg(all(test, target_os = "macos"))` を付ける。
#[cfg(all(test, target_os = "macos"))]
mod gemm_frag_interleave_diag_tests;
// イシュー #3212: 上記交互配置候補の Mac mini 純カーネル A/B（到達追跡・CPU 参照
// parity・bit 一致・`kernel_gpu` 計測）。全件 `#[ignore]`・診断専用。`pub(crate)` の
// `new_with_frag_interleave`／`gemm_reuse_phase_diag_tests` 面へ届くためクレートルートの
// 兄弟として置く。呼び出し元は
// `docs/perf/logs/metal-frag-interleave-ab-macmini-3212/orchestrate_macmini.sh`。
#[cfg(all(test, target_os = "macos"))]
mod gemm_frag_interleave_ab_diag_tests;
// イシュー #4160: N≥1024 限定の steel 候補 T0U-LU-FB（`tile::STEEL_LARGE_N_ENABLED`。#4166 で既定 ON）の
// Mac mini 純カーネル A/B（到達追跡・bit 一致・CPU 参照 parity・`kernel_gpu` 計測）。
// 全件 `#[ignore]`・診断専用。`pub(crate)` の `new_with_steel_large_n` 面へ届くため
// クレートルートの兄弟として置く。呼び出し元は
// `docs/perf/logs/metal-steel-large-n-ab-macmini-4160/orchestrate_macmini.sh`。
#[cfg(all(test, target_os = "macos"))]
mod gemm_steel_large_n_diag_tests;
// E6 タイルクラス分割（`tile::TileClassMode`。イシュー #1327）の
// N=1024/2048/4096 純カー
// ネル時間（GPU タイムスタンプ）を候補 0/4/5/8（`tile::CANDIDATES`）で
// base（`TileClassMode::Legacy`）/head（`TileClassMode::Split`）比較し
// 有効性を判定する診断テスト（イシュー #1328）。`gemm::MetalGemm::
// new_with_tile_class`（`pub`。イシュー #1327）・`gemm::MetalGemm::
// tile_class_mode`（`#[cfg(test)] pub(crate)`）・`gemm_reuse_phase_diag_
// tests::measure_one_phase_trial`（`pub(crate)`）・`tile::CANDIDATES`
// （`pub(crate)`）へ到達するため、`gemm_coop_load_diag_tests` と同じ
// 理由でクレートルートの兄弟モジュールとして配置する。`objc2` 系 FFI 型
// に触れるため同じ `cfg(all(test, target_os = "macos"))` を付ける。
// プロダクションコード（`tile.rs`／`shaders/gemm.metal`）は無変更
// （`gemm.rs` は本イシューで `encode_tiled_by_class` を挙動不変の
// `plan_tiled_by_class`／`encode_tiled_plan` へリファクタしたのみ）。
#[cfg(all(test, target_os = "macos"))]
mod gemm_tile_class_diag_tests;
// E7 実測（イシュー #1324/#1329 に続く採否判断。イシュー #1330）:
// `tile::CANDIDATES[9]`（64×64・`bk=32`。イシュー #1329。
// K ループ 1 反復あたりの `threadgroup_barrier` 往復を半減させる
// 狙い）の N=1024/2048/4096 純カーネル時間（GPU タイムスタンプ）を
// A 系列（`CANDIDATES[0]`。同じ 64×64・`bk=16`）・B 系列（`tile::
// select_for_device` の本番選択構成）で比較し、`tile::select` への
// `CANDIDATES[9]` 組み込み可否を判定する診断テスト。`gemm::MetalGemm::
// diag_encode_tiled_nn`（`#[cfg(test)] pub(crate)`）・
// `gemm_reuse_phase_diag_tests::{measure_one_phase_trial, WARMUP_TRIALS,
// MEASURED_TRIALS, gen_square_ab, median_of}`（いずれも `pub(crate)`）・
// `tile::{CANDIDATES, select_for_device}` へ到達するため、
// `gemm_tile_class_diag_tests` と同じ理由でクレートルートの兄弟
// モジュールとして配置する。`objc2` 系 FFI 型に触れるため同じ
// `cfg(all(test, target_os = "macos"))` を付ける。プロダクションコード
// （`tile.rs`／`gemm.rs`／`shaders/gemm.metal`）は無変更（診断テスト
// 追加のみ。ADOPT 時の `tile.rs` 変更は別途 docs 判断を経て行う）。
#[cfg(all(test, target_os = "macos"))]
mod gemm_bk32_diag_tests;
// E8 実測（イシュー #1325/#1331 に続く採否判断。イシュー #1332）:
// `tile::CANDIDATES[10]`（128×64・`bk=16`・2×2 simdgroup。イシュー
// #1331。threadgroup タイル拡張によるタイル再利用率
// 向上の狙い）の N=1024/2048/4096 純カーネル時間（GPU タイムスタンプ）
// を A 系列（`CANDIDATES[0]`／`[3]`）・B 系列（`tile::select_for_
// device` の本番選択構成）で比較し、`tile::select` への
// `CANDIDATES[10]` 組み込み可否を判定する診断テスト。`gemm::MetalGemm::
// diag_encode_tiled_nn`（`#[cfg(test)] pub(crate)`）・
// `gemm_reuse_phase_diag_tests::{gen_square_ab, measure_one_phase_
// trial, MEASURED_TRIALS, WARMUP_TRIALS, median_of}`（いずれも
// `pub(crate)`）・`gemm_bk32_diag_tests::run_ab_pair`（`pub(crate)`。
// E7/E8 で共有する交互測定・fail-closed 検証ヘルパ）・`tile::
// {CANDIDATES, select_for_device}` へ到達するため、
// `gemm_bk32_diag_tests` と同じ理由でクレートルートの兄弟モジュールと
// して配置する。`objc2` 系 FFI 型に触れるため同じ
// `cfg(all(test, target_os = "macos"))` を付ける。プロダクションコード
// （`tile.rs`／`gemm.rs`／`shaders/gemm.metal`）は無変更（診断テスト
// 追加のみ。ADOPT 時の `tile.rs` 変更は別途 docs 判断を経て行う）。
#[cfg(all(test, target_os = "macos"))]
mod gemm_bm128_diag_tests;
// イシュー #3208: m=64 級 GEMM 向け細タイル候補（`tile::M64_THIN_CANDIDATES`。
// 既定 OFF）の実機 bit 一致テスト。`pub(crate)` 定数へ届くため兄弟モジュール
// として置く。全件 `#[ignore]`・プロダクションコードは tile.rs の追加のみ。
#[cfg(all(test, target_os = "macos"))]
mod gemm_m64_thin_tile_diag_tests;
// イシュー #3209: 上記 m=64 細タイル候補の Mac mini 純カーネル A/B（到達追跡・
// CPU 参照 parity・`kernel_gpu` 計測）。全件 `#[ignore]`・診断専用。
// 呼び出し元は `docs/perf/logs/metal-m64-thin-tile-ab-macmini-3209/orchestrate_macmini.sh`。
#[cfg(all(test, target_os = "macos"))]
mod gemm_m64_thin_tile_ab_diag_tests;
// イシュー #1326 調査: Metal 4 `tensor<>`＋Metal Performance Primitives
// （`matmul2d`）の可用性・`objc2-metal =0.3.2` バインディングからの
// 到達性・純カーネル時間（GPU タイムスタンプ）を実測し、「完全自作
// コア」（REQ-1）との整合をユーザーが判断するための材料を整備する
// 診断テスト群。`crate::context::MetalContext`・`crate::buffer::
// MetalBuffer`・`crate::pipeline::{compile_options, make_pipeline}`・
// `crate::gemm_reuse_phase_diag_tests::{gen_square_ab, median_of}`・
// `crate::gemm::MetalGemm::diag_encode_tiled_nn`・`crate::tile::
// select_for_device` へ到達するため、既存診断テスト群と同じ理由で
// クレートルートの兄弟モジュールとして配置する。`objc2` 系 FFI 型に
// 触れるため同じ `cfg(all(test, target_os = "macos"))` を付ける。
// プロダクションコード（`tile.rs`／`gemm.rs`／`shaders/gemm.metal`）は
// 無変更（調査限定・診断テスト追加のみ。本番結線は本イシューの
// スコープ外）。
#[cfg(all(test, target_os = "macos"))]
mod gemm_mpp_diag_tests;
// hfrag 候補（half フラグメント／f32 累算。イシュー #1369・親 #1368
// E9）の純カーネル専有時間（GPU タイムスタンプ）を M4 Max で 5 回中央値
// 比較し、opt-in 候補として前進させる価値があるかを判定する診断テスト
// 群（イシュー #1370）。`gemm::MetalGemm::diag_encode_tiled_hfrag_nn`
// （`#[cfg(test)] pub(crate)`。イシュー #1369）・`gemm_reuse_phase_diag_
// tests::{DiagKernel, measure_one_phase_trial_with}`（イシュー #1370 で
// 新設）・`gemm_bk32_diag_tests::run_ab_pair_kernels`（同じくイシュー
// #1370 で一般化）・`tile::{CANDIDATES, select_for_device}` へ到達する
// ため、既存診断テスト群と同じ理由でクレートルートの兄弟モジュールと
// して配置する。`objc2` 系 FFI 型に触れるため同じ
// `cfg(all(test, target_os = "macos"))` を付ける。プロダクションコード
// （`tile.rs`／`gemm.rs`／`shaders/gemm.metal`）は無変更（診断テスト
// 追加のみ。opt-in 候補としての前進可否は `docs/perf/
// metal-gemm-hfrag-candidate.md` §9 側で判断する）。
#[cfg(target_os = "macos")]
pub mod gather_scatter;
// イシュー #1757: interpolate（`torch.nn.functional.interpolate
// (mode='nearest')` 相当）起動 API。`gather_scatter.rs` と同じ
// 「カーネル起動は macOS 限定・ホストモデルは Linux 実行可能」の
// 2 ファイル構成（`interpolate_model.rs` は下記の `cfg` なし
// ブロックで宣言）。
// イシュー #1756: pad（`torch.nn.functional.pad(mode='constant')`
// 相当）起動 API。`gather_scatter.rs` と同じ「カーネル起動は macOS
// 限定・ホストモデルは Linux 実行可能」の 2 ファイル構成
// （`constant_pad_model.rs` は下記の `cfg` なしブロックで宣言）。
#[cfg(target_os = "macos")]
pub mod constant_pad;
#[cfg(all(test, target_os = "macos"))]
mod gemm_hfrag_diag_tests;
#[cfg(target_os = "macos")]
pub mod interpolate;
// thread_elements() 方式 BlockMMA 候補（イシュー #1693）の純カーネル
// 専有時間を本番選択構成（`tile::select_for_device`）と M4 Max 実機で
// A/B 比較する診断テスト群（イシュー #1694）。`gemm::MetalGemm::{new,
// new_with_mma_frag_load, mma_frag_load}`（`new_with_mma_frag_load`／
// `mma_frag_load` は #1693 で追加）・`gemm_reuse_phase_diag_tests::
// {measure_one_phase_trial, WARMUP_TRIALS, MEASURED_TRIALS,
// gen_square_ab, median_of}`・`tile::select_for_device` へ到達する
// ため、既存診断テスト群と同じ理由でクレートルートの兄弟モジュールと
// して配置する。`objc2` 系 FFI 型に触れるため同じ
// `cfg(all(test, target_os = "macos"))` を付ける。プロダクションコード
// （`tile.rs`／`gemm.rs`／`shaders/gemm.metal`）は無変更（診断テスト
// 追加のみ。組み込み可否は `docs/perf/metal-gemm-thread-elements-
// candidate.md` §7 側で判断する）。
#[cfg(all(test, target_os = "macos"))]
mod gemm_te_diag_tests;
// readout legacy 後退（イシュー #1520。`docs/perf/metal-gemm-candle-
// gate-remeasurement.md` §17）の 4 腕診断ハーネス（イシュー #1695。
// CUDA 側 `readout_regression_diag_tests_1436.rs`〈イシュー #1436〉と
// 同型）。腕定義・純関数ヘルパ本体（`ReadoutArm`・`checksum_f64` 等）は
// `objc2` 系 FFI に触れないため `gather_scatter_model`／`soft_f64` と
// 同じ判断で `cfg(target_os = "macos")` を付けず Linux（本実装環境・CI）
// でも単体テストが回る。非 test ビルドで `dead_code` にならないよう
// `#[cfg(test)]` を付ける（本モジュールの利用箇所はいずれもテスト
// コードのみ）。
#[cfg(test)]
mod readout_regression_diag_arms;
// 上記ハーネスの実機依存テスト本体。`context_cache::{cached_context,
// cached_gemm}`・`gemm::MetalGemm::diag_encode_tiled_nn`（いずれも
// `#[cfg(test)] pub(crate)`）・`buffer::MetalBuffer::read_into_slice`
// （`#[cfg(test)] pub(crate)`。本イシューで追加）へ到達するため、
// 既存診断テスト群と同じ理由でクレートルートの兄弟モジュールとして
// 配置する。`objc2` 系 FFI 型に触れるため同じ
// `cfg(all(test, target_os = "macos"))` を付ける。プロダクションコード
// （`gemm.rs`／`ops.rs`〈`dispatch_auto` 系〉／`memory.rs`／
// `context.rs`／`pool.rs`）は無変更（`buffer.rs` は新規 `#[cfg(test)]`
// 限定ヘルパ `read_into_slice` の追加のみ）。実機実測・機構記録は
// 兄弟イシュー #1696 が担う。
pub(crate) mod generic_cache;
#[cfg(all(test, target_os = "macos"))]
mod readout_regression_diag_tests_1695;
// `gather_scatter.metal`（`gather_f32`／`scatter_overwrite_f32`／
// `scatter_add_f32`）のホスト側逐語モデル（イシュー #1778）。`soft_f64`・
// `layout`／`pad` と同じ設計判断で `objc2` 系 FFI に触れないため
// `cfg(target_os = "macos")` を付けず、Linux（本実装環境・CI）でも
// 単体テストが回る。
pub mod gather_scatter_model;
// `interpolate.metal::interpolate_nearest_f32` のホスト側逐語モデル
// （イシュー #1757）。`gather_scatter_model` と同じ設計判断で `objc2`
// 系 FFI に触れないため `cfg(target_os = "macos")` を付けず、
// Linux（本実装環境・CI）でも単体テストが回る。
// `constant_pad.metal::constant_pad_f32` のホスト側逐語モデル（イシュー
// #1756）。`gather_scatter_model` と同じ設計判断で `objc2` 系 FFI に
// 触れないため `cfg(target_os = "macos")` を付けず、Linux（本実装環境・
// CI）でも単体テストが回る。
pub mod constant_pad_model;
// `im2col.metal::im2col_f32`／`col2im_f32` のホスト側逐語モデル
// （イシュー #1768）。`gather_scatter_model` と同じ設計判断で `objc2`
// 系 FFI に触れないため `cfg(target_os = "macos")` を付けず、
// Linux（本実装環境・CI）でも単体テストが回る。
#[cfg(target_os = "macos")]
pub mod half_buffer;
#[cfg(target_os = "macos")]
pub mod huber;
pub mod im2col_model;
// 常駐チェーンの Conv2d forward の dispatch 計画（検査・offset・layout の純関数モデル。イシュー
// #4513）。`im2col_model` と同じ設計判断で FFI に触れないため cfg なしで Linux でもテストが回る。
// 呼び出し元は macOS 限定の `ops.rs`。
pub mod conv_backward_model;
pub mod conv_forward_model;
// conv の統合 GEMM 経路（#5040）の切り替えと経路カウンタ。cfg なし（Linux でも既定値のテストが回る）。
#[doc(hidden)]
pub mod conv_simdgroup_runtime;
// 再生の encode の削減（#5234）の切り替えとカウンタ。cfg なし（Linux でも既定値と表のテストが回る）。
#[doc(hidden)]
pub mod replay_encode_runtime;
// `gemm_tiled_strided_batched`（バッチ軸 1 dispatch の GEMM。イシュー #4892）のホスト側の検査・分割モデル。
pub mod gemm_batch_model;
// 常駐チェーンの MaxPool2d（forward・backward）の検査・計画と backward カーネルのホスト逐語モデル（イシュー
// #4515）。`conv_forward_model` と同じ設計判断で FFI に触れないため cfg なしで Linux でもテストが回る。
pub mod max_pool_device_model;
// offset 付きバッファ結線（MT-3。`encoder_args::set_buffer_arg_at`）の検査の純関数モデル（イシュー #4516）。
// 検査を FFI の外へ出し、Linux でも境界・overflow・重なりを単体テストできるよう cfg なしで宣言する。
pub mod buffer_arg_model;
// 常駐チェーンの LayerNorm（forward・backward）の検査・計画の純関数モデル（イシュー #4516）。
// `conv_forward_model`・`max_pool_device_model` と同じ設計判断で FFI に触れないため cfg なし。
pub mod layer_norm_device_model;
// 常駐チェーンの MultiheadAttention forward の検査・dispatch 計画の純関数モデル（イシュー #4518）。
// `conv_forward_model` と同じ設計判断で FFI に触れないため cfg なしで Linux でもテストが回る。
pub mod mha_device_model;
// 常駐チェーンの MultiheadAttention forward が使う新設カーネル（scale・head 結合）の起動 API（イシュー #4518）。
#[cfg(target_os = "macos")]
pub mod mha;
// 常駐チェーンの MultiheadAttention backward が使う新設カーネル（softmax VJP・加算）の起動 API（イシュー #4519）。
#[cfg(target_os = "macos")]
pub mod mha_backward;
// Conv2d の im2col／col2im（`torch.nn.functional.unfold` の grouped 版
// 相当・その随伴）起動 API（イシュー #1768・親 #1644）。`scan.rs`・
// `constant_pad.rs` と同じ「カーネル起動は macOS 限定・ホストモデルは
// Linux 実行可能」の 2 ファイル構成（`im2col_model.rs` は下記の `cfg`
// なしブロックで宣言）。
#[cfg(target_os = "macos")]
pub mod im2col;
#[cfg(target_os = "macos")]
pub mod index_buffer;
pub mod interpolate_model;
#[cfg(target_os = "macos")]
pub mod kl_div;
#[cfg(target_os = "macos")]
pub mod layer_norm;
pub mod layout;
#[cfg(target_os = "macos")]
pub mod memory;
#[cfg(target_os = "macos")]
pub mod mse;
// CrossEntropy（mean）部品（イシュー #4365。常駐学習チェーン用）。起動は macOS 限定の
// `cross_entropy`、検査・復号規則の純関数は cfg なしの `cross_entropy_model`
// （`row_kernel` と同じ設計判断。Linux CI で単体テストが回る）。公開面は増やさない。
// 行ごとの argmax（イシュー #4376。検証の予測クラスだけを読み出す部品。公開面は増やさない）。
#[cfg(target_os = "macos")]
pub(crate) mod argmax_rows;
#[cfg(target_os = "macos")]
pub(crate) mod cross_entropy;
pub(crate) mod cross_entropy_model;
#[cfg(target_os = "macos")]
pub mod nll;
// LayerNorm／RMSNorm backward カーネルの起動 API（イシュー #1953・親
// #1947。`layer_norm.rs`／`batch_norm.rs` と同じ「カーネル起動は macOS
// 限定・ホストモデルは Linux 実行可能」の 2 ファイル構成。forward
// カーネル・tape 記録は一切変更しない recompute-in-backward 方式
// 〈CUDA 側 #1950 と同型〉）。
#[cfg(target_os = "macos")]
pub mod norm_backward;
pub mod norm_backward_model;
#[cfg(target_os = "macos")]
pub mod ops;
pub mod pad;
// MaxPool／AvgPool／AdaptiveAvgPool（1d／2d。イシュー #1730・親
// #1607）のホスト側検証・逐語モデル（メモリプール `pool.rs` とは
// 無関係）。`gather_scatter_model` 等と同じ設計判断で `objc2` 系 FFI
// に触れないため `cfg(target_os = "macos")` を付けず、
// Linux（本実装環境・CI）でも単体テストが回る。
pub mod pooling_model;
// MaxPool／AvgPool／AdaptiveAvgPool 起動 API（イシュー #1730・親
// #1607）。`im2col.rs`・`constant_pad.rs` と同じ「カーネル起動は
// macOS 限定・ホストモデルは Linux 実行可能」の 2 ファイル構成
// （`pooling_model.rs` は上記の cfg なしブロックで宣言）。
#[cfg(target_os = "macos")]
pub mod pooling;
// compute encoder への引数結線ヘルパー（`unsafe` の集約先。イシュー #3137・
// 監査記録 `docs/gpu-linalg-kernel-launch-unsafe-audit.md` §3 案 A）。
#[cfg(target_os = "macos")]
pub(crate) mod encoder_args;
#[cfg(target_os = "macos")]
pub mod rnn_cell;
// 累積和／累積積（`torch.cumsum`／`torch.cumprod` 相当。イシュー
// #1740・親イシュー #1731）の起動 API（実行時コンパイル・パイプライン
// 保持・実行）。`unique.rs` と同じ設計方針。
#[cfg(target_os = "macos")]
pub mod scan;
// `shaders/scan.metal::cumsum_f32`／`cumprod_f32` のホスト側逐語モデル
// （イシュー #1740）。`unique_model`・`gather_scatter_model` と同じ
// 設計判断で `objc2` 系 FFI に触れないため `cfg(target_os = "macos")`
// を付けず、Linux（本実装環境・CI）でも単体テストが回る。
pub mod scan_model;
// f32 `sum` reduction（全要素・単一軸）の起動 API（イシュー #1895・親
// #1894）。`scan.rs` と同じ設計方針（実行時コンパイル・パイプライン
// 保持・実行）。`MetalBackendOps::sum` から `context_cache::cached_reduce`
// 経由で到達する（イシュー #1896）。
#[cfg(target_os = "macos")]
pub mod reduce;
// `shaders/reduce.metal` のホスト側逐語モデル（イシュー #1895）。
// `scan_model`・`unique_model` と同じ設計判断で `objc2` 系 FFI に
// 触れないため `cfg(target_os = "macos")` を付けず、Linux（本実装
// 環境・CI）でも単体テストが回る。
pub mod reduce_model;
// `run_fused_then_max` の relu→broadcast 加算→軸 max 専用経路（イシュー #4896）。照合は GPU 非依存。
#[cfg(target_os = "macos")]
pub(crate) mod relu_add_max;
pub(crate) mod relu_add_max_model;
// `run_relu_masked_fill_max` の relu→masked_fill→軸 max 専用経路（イシュー #5009）。照合は GPU 非依存。
#[cfg(target_os = "macos")]
pub(crate) mod relu_masked_fill_max;
pub(crate) mod relu_masked_fill_max_model;
// 融合カーネル `ew_relu_mask_max_f32`（イシュー #5059）の照合（GPU 非依存）と起動。
#[cfg(target_os = "macos")]
pub(crate) mod relu_mask_max;
pub(crate) mod relu_mask_max_model;
// conv1d→relu→マスク加算→時間軸 max の融合順伝播カーネル（イシュー #5090）。適格判定は GPU 非依存。
#[cfg(target_os = "macos")]
pub(crate) mod conv_pool_fused;
pub(crate) mod conv_pool_fused_model;
// 同 Op の疎な逆伝播 dX・dW・db（イシュー #5091・#5092）。計画と逐語モデルは GPU 非依存。
#[cfg(target_os = "macos")]
pub(crate) mod conv_pool_fused_backward;
pub(crate) mod conv_pool_fused_backward_model;
// `log_softmax` backward（イシュー #1952・親 #1947）の起動 API。
// `reduce.rs` と同じ設計方針（実行時コンパイル・パイプライン保持・
// 実行）。`MetalBackendOps::log_softmax_backward` から `context_cache::
// cached_log_softmax_backward` 経由で到達する。
#[cfg(target_os = "macos")]
pub mod log_softmax_backward;
// `shaders/log_softmax_backward.metal` のホスト側逐語モデル（イシュー
// #1952）。`reduce_model` と同じ設計判断で `objc2` 系 FFI に触れない
// ため `cfg(target_os = "macos")` を付けず、Linux（本実装環境・CI）
// でも単体テストが回る。
pub mod exact_sum;
pub mod log_softmax_backward_model;
pub mod soft_f64;
// dtype 変換（`fandhe_ai_tensor_core::cast::CastOps`。イシュー #1751・
// 親 #1613・依存 #1750）の起動 API・`CastOps` 実装。`unique.rs` と
// 同じ構成方針（実行時コンパイル・パイプライン保持・実行）。
#[cfg(target_os = "macos")]
pub mod cast;
// `cast.rs` 専用の要素型 generic な Metal バッファ（`crate::buffer::
// MetalBuffer`〈f32 専用〉・`crate::half_buffer::MetalHalfBuffer`
// 〈f16 専用〉と同じ設計判断で objc2 FFI に触れるため macos 限定）。
#[cfg(target_os = "macos")]
pub mod cast_buffer;
#[cfg(target_os = "macos")]
pub mod unique;
// `shaders/unique.metal::bitonic_step_u32` のホスト側逐語モデル
// （イシュー #1734）。`gather_scatter_model`・`crates/backend-cuda/src/
// unique_model.rs` と同じ設計判断で `objc2` 系 FFI に触れないため
// `cfg(target_os = "macos")` を付けず、Linux（本実装環境・CI）でも
// 単体テストが回る。
#[cfg(target_os = "macos")]
pub mod sort;
pub mod unique_model;
// `shaders/sort.metal` のホスト側逐語モデル（イシュー #1741）。
// `unique_model.rs`・`crates/backend-cuda/src/sort_model.rs` と同じ
// 設計判断で `objc2` 系 FFI に触れないため `cfg(target_os = "macos")`
// を付けず、Linux（本実装環境・CI）でも単体テストが回る。
pub mod sort_model;
// `crate::buffer::MetalBuffer::alloc_zeroed_pooled`／`alloc_uninit_pooled`
// からのみ到達する `pub(crate)` 面（イシュー #1021）。`tensor-core` の
// どの公開 trait にも属さない低水準アロケータ実装のため非公開のまま。
#[cfg(target_os = "macos")]
pub mod pipeline;
#[cfg(target_os = "macos")]
pub(crate) mod pool;
#[cfg(target_os = "macos")]
pub mod rmsnorm;
// イシュー #2070: デバイス上パラメータ更新（Adam・AdamW in-place）の
// 起動 API。`sgd` と同じ構成（`objc2` 系 FFI に触れるため macOS 限定）。
#[cfg(target_os = "macos")]
pub(crate) mod adam;
// `adam`（上記）の GPU 非依存な純関数群（shape 検証・`AdamStepKind`
// 分岐フラグ導出・カーネルのホストモデル）。`unique_model`・
// `gather_scatter_model` と同じ設計判断で `cfg(target_os = "macos")` を
// 付けず、Linux（本実装環境・CI）でも単体テストが回る。`pub` は外部
// テスト（`tests/adam_device_contract.rs`）からの到達のため
// （`adam_model.rs` モジュール doc「`Device::Metal` を扱わない理由」
// 参照）。
pub mod adam_model;
// `BackendOps::relu_backward_mask_device`（イシュー #3218）の GPU 非依存な
// 検証・ホストモデル。`adam_model` と同じ設計判断で `objc2` 系 FFI に
// 触れないため cfg なし（Linux CI でも単体テストが回る）。
pub mod relu_mask_model;
// 二項要素演算の broadcast 起動計画とカーネル逐語ホストモデル。FFI に触れないため cfg なし。
pub mod broadcast_elementwise_model;
// 常駐学習チェーンの活性化部品（Sigmoid・Tanh・GELU。イシュー #4522）の検査・計画・生成ソースの純関数モデル。
// `relu_mask_model` と同じ設計判断で FFI に触れないため cfg なし（Linux CI でも単体テストが回る）。
pub mod activation_device_model;
// 同部品の Sigmoid forward・backward 3 種を Tape と bit 一致させる soft-f64 ホストモデル（イシュー #4576）。
// GPU 非依存で cfg なし（Linux CI でも G0 の単体テストが回る）。
pub mod activation_soft_model;
// 常駐学習チェーンの Embedding 部品（forward・backward。イシュー #4517）の検査・計画・カーネル逐語ホスト
// モデル。`activation_device_model` と同じ設計判断で FFI に触れないため cfg なし（Linux CI で回る）。
// `pub mod` も同じ前例による（backend-metal は内部クレートで、facade の公開面には出ない）。
pub mod embedding_device_model;
// tape の Embedding 逆伝播（`BackendOps::embedding_backward`。#4838）の検査・区間構築・逐語ホストモデル。
// FFI に触れないため cfg なし（Linux CI で単体テストが回る）。
pub mod embedding_backward_csr_model;
// 同カーネルの起動 API（`embedding_backward_csr.rs`。macOS 限定。公開面は増やさない）。
#[cfg(target_os = "macos")]
pub(crate) mod embedding_backward_csr;
// 再生用の小カーネル（transpose・dropout・fill・0 詰めコピー）の起動計画と逐語ホストモデル（cfg なし）。
pub mod replay_small_model;
// 3 枝の embedding gather 融合順伝播の起動計画と逐語ホストモデル（cfg なし）。
pub(crate) mod replay_c3_fused_model;
// 同カーネルの起動 API（`replay_c3_fused.rs`。macOS 限定。公開面は増やさない）。
#[cfg(target_os = "macos")]
pub(crate) mod replay_c3_fused;
// 同カーネルの実機確認（`#[ignore]`）。
#[cfg(all(test, target_os = "macos"))]
mod replay_c3_fused_real_device_tests_5184;
// 3 枝の疎な逆伝播と dX 合流の融合カーネルの起動計画と逐語ホストモデル（cfg なし）。
pub(crate) mod replay_c3_backward_model;
// 同カーネルの起動 API（`replay_c3_backward.rs`。macOS 限定。公開面は増やさない）。
#[cfg(target_os = "macos")]
pub(crate) mod replay_c3_backward;
// 同カーネルの実機確認（`#[ignore]`）。
#[cfg(all(test, target_os = "macos"))]
mod replay_c3_backward_real_device_tests_5185;
// 同カーネルの dX 合流（条件つきネイティブ加算）の実機確認（`#[ignore]`）。
#[cfg(all(test, target_os = "macos"))]
mod replay_c3_backward_merge_real_device_tests_5306;
// 残差加算の起動計画と逐語ホストモデル（cfg なし）。
pub mod replay_residual_add_model;
// 同カーネルの起動 API（`replay_residual_add.rs`。macOS 限定。公開面は増やさない）。
#[cfg(target_os = "macos")]
pub(crate) mod replay_residual_add;
// 同カーネルの実機確認（`#[ignore]`）。
#[cfg(all(test, target_os = "macos"))]
mod replay_residual_add_real_device_tests_5206;
// 再生の非有限検査の起動計画と逐語ホストモデル（cfg なし）。
pub mod replay_nonfinite_model;
// 同カーネルの起動 API（`replay_nonfinite.rs`。macOS 限定。公開面は増やさない）。
#[cfg(target_os = "macos")]
pub(crate) mod replay_nonfinite;
// 同カーネルの実機確認（`#[ignore]`）。
#[cfg(all(test, target_os = "macos"))]
mod replay_nonfinite_real_device_tests_5237;
// `MetalContext::synchronize_spin`（status の spin で cb の完了を待つ同期）の実機確認（`#[ignore]`）。
#[cfg(all(test, target_os = "macos"))]
mod spin_sync_real_device_tests_5265;
// `synchronize_device_spin` の後の `memory.rs` の同期が確認だけになること（`#[ignore]`）。
#[cfg(all(test, target_os = "macos"))]
mod spin_then_memory_real_device_tests_5266;
// 同カーネルと再生部品の起動 API（`replay_small.rs`。macOS 限定。公開面は増やさない）。
#[cfg(target_os = "macos")]
pub(crate) mod replay_small;
// 再生の融合カーネルが使う読み取り専用の小バッファ（dummy・params 表）の取得（macOS 限定）。
#[cfg(target_os = "macos")]
pub(crate) mod replay_shared;
// 再生部品と待たない NN GEMM の実機確認（`#[ignore]`）。`pub(crate)` 面へ到達するため兄弟モジュールとして置く。
#[cfg(all(test, target_os = "macos"))]
mod replay_small_real_device_tests_5178;
// 融合 Op（順伝播・疎な逆伝播）と embedding CSR の encode-only 部品の検査・計画（cfg なし）。
pub mod replay_fused_model;
// 同部品の起動 API（`replay_fused.rs`。macOS 限定。公開面は増やさない）。
#[cfg(target_os = "macos")]
pub(crate) mod replay_fused;
// 同部品の実機確認（`#[ignore]`）。
#[cfg(all(test, target_os = "macos"))]
mod replay_fused_real_device_tests_5179;
// 同部品の起動 API（`embedding_resident.rs`。macOS 限定。公開面は増やさない）。
#[cfg(target_os = "macos")]
pub(crate) mod embedding_resident;
// 同部品の起動 API（`activation_chain.rs`。macOS 限定）。
#[cfg(target_os = "macos")]
pub mod activation_chain;
#[cfg(target_os = "macos")]
pub(crate) mod sgd;
// デバイス常駐 KV（K-3。イシュー #3111）の起動 API（`sgd` と同じ構成。`objc2` 系 FFI に
// 触れるため macOS 限定）。dispatch サイズ・`u32` 収容検査・シェーダソース不変条件は
// 下の cfg なしの `paged_kv_model`（Linux でも単体テストが回る）。
#[cfg(target_os = "macos")]
pub(crate) mod paged_kv;
pub mod paged_kv_model;
// `pad`／`tile` と同じ設計: `objc2` 系 FFI に触れないため `cfg(target_os = "macos")` を付けず Linux でも単体テストが回る。
// ただし `row_kernel` は経路選択・occupancy 定数・起動検証エラー・canonical FusionPlan 照合などバックエンド内部実装の密度が高いため、
// `pub` ではなく `pub(crate)` にとどめる。呼び出し元（`ops.rs`／`rmsnorm.rs`／`softmax.rs`）は macOS 限定で、Linux 単体ビルドでは
// 各項目が「クレート内から到達不能」と判定され dead_code lint が誤検知する。`pub` へ広げず、`row_kernel.rs` 冒頭の
// `#![cfg_attr(not(target_os = "macos"), allow(dead_code))]`（non-macOS ビルドに限定した allow）で抑制する。
//
// 例外: `row_kernel::SOFTMAX_NEG_FLT_MAX`（テスト専用の数値特性ロック値。本番経路からは参照されない）は上記 `cfg_attr` では救えない
// （macOS ビルドでも `#[cfg(test)] mod tests` の外からは到達不能で dead_code になる）。この 1 項目のみ `#[cfg(test)]` を個別付与している。
pub(crate) mod row_kernel;
// `ScalarUnaryOp`／`ScalarBinaryOp` の MSL カーネルソース生成（イシュー
// #1707。CUDA 側 `backend-cuda::kernels_scalar_op` の Metal 対応版）。
// `generic_cache`／`row_kernel` と同じ設計判断で `objc2` 系 FFI に
// 触れないため `cfg(target_os = "macos")` を付けず、Linux（本実装環境・
// CI）でも `cargo test -p fandhe-ai-backend-metal` で生成ロジックの
// 単体テストが回るようにしてある（`scalar_op_source.rs` モジュール冒頭
// 「cfg 方針」参照）。
pub(crate) mod scalar_op_source;
// GPU `run_fused` の elementwise allowlist 融合（区分 B-1・イシュー
// #2085）。opt-in ゲート（`AtomicBool`）・allowlist 判定
// （`match_elementwise_plan`／`ElementwiseProgram`）は `objc2` 系 FFI に
// 触れないため、`row_kernel`／`scalar_op_source` と同じ設計判断で
// `cfg(target_os = "macos")` を付けず Linux（本実装環境・CI）でも単体
// テストが回るようにしてある（`fused_elementwise.rs` モジュール冒頭
// 参照）。パイプライン取得・カーネル起動自体（`objc2` 系 FFI）は
// `ops.rs`（macOS 限定）へ配置する。`pub`: 外部テスト
// （`tests/fused_elementwise_parity.rs`）からゲート操作 API へ到達する
// ため（`adam_model.rs` 等と同じ理由）。
pub mod fused_elementwise;
pub(crate) mod fused_elementwise_source;
#[cfg(target_os = "macos")]
pub mod softmax;
// `gemm_simdgroup_tiled` のソーステキスト特殊化経路（イシュー #1288。
// E2 試作。`docs/perf/metal-gemm-n4096-kernel-gap.md` §8 参照）。
// `pad`/`tile`/`layout` と同じ設計判断で `objc2` 系 FFI に触れないため、
// `cfg(any(test, target_os = "macos"))`（`tile::TileConfig::acc_rows`/
// `acc_cols` と同一条件）を付け Linux（本実装環境・CI）でも生成ロジックの
// 単体テストが回るようにしてある。`pub(crate)` に閉じる理由: 追加する
// 唯一の外部到達可能面は `gemm::MetalGemm::new_with_source_specialization`
// （既存 `new_with_swizzle` 等と同型の入口）であり、本モジュール自体の
// 内部表現（`SpecializationParams`・生成関数）は公開 API へ漏らさない
// 方針（AGENTS.md P1）。
#[cfg(any(test, target_os = "macos"))]
pub(crate) mod spec_source;
// split-K 2 パス経路（イシュー #1516・#1544）の実行時 opt-out トグル
// （イシュー #1545）。`pad`/`tile` と同じ設計判断で `objc2` 系 FFI に
// 触れないため、`cfg(target_os = "macos")` を付けず Linux（本実装
// 環境・CI）でも `AtomicBool` の単体テストが回るようにしてある。
pub mod split_k_runtime;
// 線形代数（LU 系・cholesky・QR。イシュー #2676・親 #2672）の内部 opt-in
// ゲート・サイズ検証・ホスト後処理（`linalg`）と MSL 4 カーネルの f32 ホスト逐語
// モデル（`linalg_model`）。`objc2` 系 FFI に触れないため `cfg(target_os =
// "macos")` を付けず Linux（CI）でも単体テストが回る（`split_k_runtime`／
// `scan_model` と同じ判断）。`facade` へは再公開しない（公開は別 issue）。
pub mod linalg;
pub mod linalg_model;
// MSL ソース保持とパイプライン構築（safe API のみ。`MetalContext` を使うため
// macOS 限定）。カーネル起動は `encoder_args`（案 A の共有ヘルパー）経由で
// 結線済み（イシュー #3137。Stage B）。
#[cfg(target_os = "macos")]
pub mod linalg_kernel;
pub mod tile;
// Metal train forward の encode-only 合流 opt-in（イシュー #2113）。
// `split_k_runtime` と同じ設計判断で cfg を付けず Linux でも既定値の
// ドリフト検出テストを回す。
pub(crate) mod conv_forward_resident_runtime;
pub(crate) mod train_forward_encode_runtime;
// `TypedOps<half::f16>` 実装（イシュー #1705・親 #1651・
// `docs/backend-dtype-dispatch-design.md` §14）。`ops::MetalBackendOps`
// （`cfg(target_os = "macos")` 限定）へ `impl` するため同じ cfg を付ける。
// `TypedOps<f64>` はここでは実装しない（`typed_ops_f64` accessor は
// 既定 `None` のまま。`crate::typed_f16` モジュール doc「恒久
// `Unsupported`」参照）。
#[cfg(target_os = "macos")]
pub(crate) mod typed_f16;
// `TypedOps<half::bf16>`（イシュー #1706・親 #1651）。`upcast_bf16`／
// `downcast_f32` は `pad`／`tile` と同じ設計判断で `objc2` 系 FFI に
// 触れないため `cfg(target_os = "macos")` を付けず、Linux（本実装
// 環境・CI）でも丸め契約の単体テストが回るようにしてある
// （`typed_bf16_convert.rs` モジュール冒頭「cfg を付けない理由」参照）。
pub mod typed_bf16_convert;
// `impl TypedOps<half::bf16> for MetalBackendOps` 本体（`ops.rs` と同じく
// `objc2` 系 FFI・`MetalBackendOps` 型に触れるため macOS 限定）。
#[cfg(target_os = "macos")]
mod typed_bf16;
// MSL `bfloat`／`simdgroup_bfloat8x8` の可用性コンパイルプローブ
// （イシュー #1706・調査専用。本番結線なし。`gemm_mpp_diag_tests` と
// 同じ配置理由: `crate::pipeline::compile_options` 等 `pub(crate)` 面へ
// 到達するため `lib.rs` の兄弟モジュールとして置く）。
#[cfg(all(test, target_os = "macos"))]
mod typed_bf16_probe_diag_tests;
// Mac mini の Metal GEMM タイル選択の追跡と全 `CANDIDATES` の純カーネル時間計測
// （イシュー #3181・診断専用。規則は `docs/perf/logs/metal-tile-macmini-3181/RULE.txt`）。
// `gemm_reuse_phase_diag_tests` の `pub(crate)` 面・`tile::{select*, CANDIDATES}`・
// `MetalGemm::{resolve_tile_config, dispatch_auto_with_route}`（`pub(crate)`）へ到達するため、
// `gemm_steel_candidate_diag_tests` と同じ理由でクレートルートの兄弟モジュールとして置く。
// プロダクションコード（`tile.rs`／`gemm.rs`／`shaders/`）は無変更。
#[cfg(all(test, target_os = "macos"))]
mod gemm_tile_select_macmini_diag_tests;
// M4 無印（GPU 10 コア）厳密一致表の実機検証（イシュー #3206・診断専用）。
// #3181 の診断モジュールと同じ理由（`pub(crate)` 面への到達）でクレートルートの兄弟として置く。
#[cfg(all(test, target_os = "macos"))]
mod gemm_tile_macmini_table_diag_tests;
// イシュー #3250: 常駐入力の行列積・推論チェーン層列が窓の中で入力 H2D を起こさないことの実機検証。
// `buffer::diag_h2d_buffer_count`（`pub(crate)`）へ到達するため兄弟モジュールとして置く。
#[cfg(all(test, target_os = "macos"))]
mod resident_input_diag_tests_3250;
// lib のテスト専用の GPU 排他ロック（共有カウンタ・切り替えを読むテストと他の GPU テストの分離）。
#[cfg(all(test, target_os = "macos"))]
mod test_gpu_lock;
// イシュー #3612: Mac mini の Metal で常駐チェーン（train・infer）の 1 step の時間を区間別に測る record-only 診断。
// `synchronize_with_gpu_timestamps`（既定ビルドで `pub(crate)`）と同期カウンタへ到達するため兄弟モジュールとして置く
// （`infer_fixed_cost_diag_tests` と同型。lib 本体は変えない）。
#[cfg(all(test, target_os = "macos"))]
mod resident_chain_breakdown_diag_tests_3612;
// イシュー #4871: 常駐 conv 逆伝播の読み戻し待ちを GPU 計算・固定費・段別に分ける record-only 診断。
// 3612 と同じ理由（`pub(crate)` 面への到達）で兄弟モジュールとして置く。lib 本体は変えない。
// #4921: W1／W2 を現行の常駐経路（db はホスト・バッチ GEMM）へ更新（モジュール名は据え置き）。
#[cfg(all(test, target_os = "macos"))]
mod conv_backward_wait_diag_tests_4871;
// イシュー #4892: バッチ軸 1 dispatch の GEMM と GEMM ごとの dispatch の bit 一致（実機 #[ignore]）。
#[cfg(all(test, target_os = "macos"))]
mod gemm_strided_batched_real_device_tests_4892;
// イシュー #4893: レジスタブロッキング版バッチ GEMM と旧カーネルの bit 一致（実機 #[ignore]）。
#[cfg(all(test, target_os = "macos"))]
mod gemm_regblock_real_device_tests_4893;
// イシュー #4942: bias 融合バッチ GEMM の未検証経路とホスト FMA 参照の bit 一致（実機 #[ignore]）。
#[cfg(all(test, target_os = "macos"))]
mod gemm_strided_batched_bias_real_device_tests_4942;
// イシュー #5041: im2col／col2im の 32bit 添字入口と 64bit 入口の bit 一致（実機 #[ignore]）。
#[cfg(all(test, target_os = "macos"))]
mod im2col_index32_real_device_tests_5041;
// イシュー #5047: embedding backward の行走査カーネルと旧カーネルの bit 一致 A/B・GPU 時間（実機 #[ignore]）。
#[cfg(all(test, target_os = "macos"))]
mod embedding_backward_rowscan_real_device_tests_5047;
// イシュー #5059: 融合カーネルと 3 dispatch 経路の bit 一致と、C3 の relu→マスク→時間方向 max の内訳計測（実機 #[ignore]）。
#[cfg(all(test, target_os = "macos"))]
mod relu_mask_max_diag_tests_5059;
// イシュー #5040: conv の統合 GEMM 経路の新旧 bit 一致・経路カウンタ・段別 GPU 時間（実機 #[ignore]）。
#[cfg(all(test, target_os = "macos"))]
mod conv_simdgroup_real_device_tests_5040;
// イシュー #4893: 旧カーネルとレジスタブロッキング版の GPU 時間 A/B（実機 #[ignore]・診断）。
#[cfg(all(test, target_os = "macos"))]
mod conv_bwd_gemm_regblock_diag_tests_4893;
// イシュー #4918: conv 順伝播の常駐経路の A/B 計時（実機 #[ignore]・診断）。
#[cfg(all(test, target_os = "macos"))]
mod conv_fwd_resident_ab_diag_tests_4918;

// `MTLCreateSystemDefaultDevice` は CoreGraphics framework がリンクされた
// バイナリでのみ確実にデバイスを返す（プレーンな CLI バイナリ ―― 本クレートの
// test/bench 実行ファイル等 ―― では `MTLCreateSystemDefaultDevice` が nil を
// 返しうる。Apple の Metal サンプル・Homebrew 経由の CLI ツールが軒並み
// CoreGraphics をリンクしているのはこのため）。`objc2-core-graphics` は
// 許容依存 8 区分（`.claude/rules/deps-policy.md`）に含まれず追加はユーザー
// 承認が要るため、クレート依存を増やさずリンカディレクティブのみで解決する
// （extern ブロック自体は空でよく、`#[link]` 属性がリンク時に
// `-framework CoreGraphics` を linker へ伝搬する）。
#[cfg(target_os = "macos")]
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

#[cfg(target_os = "macos")]
pub use batch_norm::MetalBatchNorm;
#[cfg(target_os = "macos")]
pub use bce::MetalBce;
#[cfg(target_os = "macos")]
pub use buffer::MetalBuffer;
#[cfg(target_os = "macos")]
pub use context::MetalContext;
#[cfg(target_os = "macos")]
pub use device::MetalDeviceProvider;
#[cfg(target_os = "macos")]
pub use device::{MetalOccupancyInfo, probe_gpu_core_count};
#[cfg(target_os = "macos")]
pub use elementwise::MetalElementwise;
#[cfg(target_os = "macos")]
pub use error::MetalError;
#[cfg(target_os = "macos")]
pub use gather_scatter::MetalGatherScatter;
#[cfg(target_os = "macos")]
pub use gemm::{GemmVariant, MetalGemm, SplitKFallbackReason, SplitKRoute};
#[cfg(target_os = "macos")]
pub use half_buffer::MetalHalfBuffer;
#[cfg(target_os = "macos")]
pub use huber::MetalHuber;
#[cfg(target_os = "macos")]
pub use kl_div::MetalKlDiv;
#[cfg(target_os = "macos")]
pub use layer_norm::MetalLayerNorm;
#[cfg(target_os = "macos")]
pub use log_softmax_backward::MetalLogSoftmaxBackward;
#[cfg(target_os = "macos")]
pub use memory::MetalMemory;
#[cfg(target_os = "macos")]
pub use mse::MetalMse;
#[cfg(target_os = "macos")]
pub use nll::{MetalNll, NllLayout};
#[cfg(target_os = "macos")]
pub use norm_backward::MetalNormBackward;
#[cfg(target_os = "macos")]
pub use ops::MetalBackendOps;
#[cfg(target_os = "macos")]
pub use pooling::MetalPooling;
#[cfg(target_os = "macos")]
pub use reduce::MetalReduce;
#[cfg(target_os = "macos")]
pub use rmsnorm::MetalRmsNorm;
#[cfg(target_os = "macos")]
pub use rnn_cell::MetalRnnCell;
#[cfg(target_os = "macos")]
pub use softmax::MetalSoftmax;
#[cfg(target_os = "macos")]
pub use sort::MetalSort;
pub use tile::TileConfig;
pub use tile::{GemmRoute, SplitKParams, SplitKPlan, select_route_for_device, should_split_k};
#[cfg(target_os = "macos")]
pub use unique::MetalUnique;

/// テスト・診断専用: プロセスワイド singleton `MetalContext`
/// （`context_cache::cached_context`。`ops::MetalBackendOps` の全演算
/// メソッドが経由する唯一のコンテキスト）のバッチング診断カウンタ
/// スナップショットを返す（イシュー #1099）。
///
/// `#[doc(hidden)]` かつ本コメントで明記するとおり `facade` が唯一の
/// サポート対象公開 API 面という方針（`docs/compat-api-scope.md` §0）
/// には含めない。`backend-metal`（`tests/command_batching_bench.rs`）・
/// `facade`（`tests/mnist_scale_train_reuse_bench.rs`）の実機テスト・
/// ベンチが、SGD バッチング（#1017）のプール再利用時同期除去（#1099）
/// 効果を「encode 呼び出し数・コマンドバッファ生成数・
/// `waitUntilCompleted` 呼び出し数」の before/after 差分として実測する
/// ためだけに存在する。
///
/// 直接 `MetalContext::new()` した別インスタンスではカウンタが常に 0 の
/// ままになる（`ops::MetalBackendOps` はこの singleton 経由でのみ dispatch
/// するため）。呼び出し元は必ず本関数を使う。
#[cfg(target_os = "macos")]
#[doc(hidden)]
pub fn __diagnostic_batch_counters_snapshot() -> Result<context::BatchCountersSnapshot, MetalError>
{
    let ctx = context_cache::cached_context()?;
    Ok(ctx.diagnostic_batch_counters())
}

/// 診断専用: プロセス共有コンテキストの spin 待ちの診断カウンタ（spin で待った cb 数・予算超過でフォールバックした cb 数）。
/// `#[doc(hidden)]` で `facade` の公開面には含めない。
#[cfg(target_os = "macos")]
#[doc(hidden)]
pub fn __diagnostic_spin_counters_snapshot() -> Result<context::SpinCountersSnapshot, MetalError> {
    let ctx = context_cache::cached_context()?;
    Ok(ctx.diagnostic_spin_counters())
}

/// テスト・A/B 診断専用: train forward の encode-only 合流（イシュー #2113。
/// 既定 OFF）を切り替える。`#[doc(hidden)]` で `facade` の公開面には含めない
/// （`docs/compat-api-scope.md` §0）。プロセスワイドのため並列テストは直列化する。
#[doc(hidden)]
pub fn __set_train_forward_encode_only_enabled(enabled: bool) {
    train_forward_encode_runtime::set_train_forward_encode_only_enabled(enabled);
}

/// [`__set_train_forward_encode_only_enabled`] の現在値 getter（テスト・診断専用）。
#[doc(hidden)]
pub fn __train_forward_encode_only_enabled() -> bool {
    train_forward_encode_runtime::train_forward_encode_only_enabled()
}

/// テスト・A/B 診断専用: conv の統合 GEMM 経路（#5040。既定 ON）を切り替える。`#[doc(hidden)]` で
/// `facade` の公開面には含めない。プロセスワイドのため並列テストは直列化する。
#[doc(hidden)]
pub fn __set_conv_simdgroup_enabled(enabled: bool) {
    conv_simdgroup_runtime::set_enabled(enabled);
}

/// [`__set_conv_simdgroup_enabled`] の現在値 getter（テスト・診断専用）。
#[doc(hidden)]
pub fn __conv_simdgroup_enabled() -> bool {
    conv_simdgroup_runtime::enabled()
}

/// テスト・A/B 診断専用: 再生の encode の削減（R1〜R4。既定 ON）を切り替える。`#[doc(hidden)]` で
/// `facade` の公開面には含めない。プロセスワイドのため並列テストは直列化する。
#[doc(hidden)]
pub fn __set_replay_encode_lean(on: bool) {
    replay_encode_runtime::set_lean(on);
}

/// [`__set_replay_encode_lean`] の現在値 getter（テスト・診断専用）。
#[doc(hidden)]
pub fn __replay_encode_lean() -> bool {
    replay_encode_runtime::lean()
}

/// 診断専用: 再生の encode が作った小さな `MTLBuffer` と AdamW の encoder 設定の呼び出しの回数。
#[doc(hidden)]
pub fn __diagnostic_replay_encode_counters() -> replay_encode_runtime::ReplayEncodeCounters {
    replay_encode_runtime::snapshot()
}

/// 診断専用: conv の fwd・dX が通った経路の回数（統合 GEMM 経路／従来の経路）。
#[doc(hidden)]
pub fn __diagnostic_conv_route_counters() -> conv_simdgroup_runtime::ConvRouteCounters {
    conv_simdgroup_runtime::snapshot()
}

/// テスト・A/B 診断専用: tape の conv 順伝播を常駐経路へ回すスイッチ（イシュー #4917。
/// 既定 ON・#4918）を切り替える。`#[doc(hidden)]` で `facade` の公開面には含めない
/// （`docs/compat-api-scope.md` §0）。プロセスワイドのため並列テストは直列化する。
#[doc(hidden)]
pub fn __set_conv_forward_resident_enabled(enabled: bool) {
    conv_forward_resident_runtime::set_conv_forward_resident_enabled(enabled);
}

/// [`__set_conv_forward_resident_enabled`] の現在値 getter（テスト・診断専用）。
#[doc(hidden)]
pub fn __conv_forward_resident_enabled() -> bool {
    conv_forward_resident_runtime::conv_forward_resident_enabled()
}
