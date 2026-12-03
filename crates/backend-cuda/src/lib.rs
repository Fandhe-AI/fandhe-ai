//! CUDA バックエンド。
//!
//! `tensor-core` の演算グラフノードを NVRTC 経由でコンパイルした CUDA カーネルへ変換して
//! 実行する。バックエンド切替は feature フラグなしの cfg ベース（REQ-2）で、`cudarc` は
//! 無条件依存かつ動的ロードのため、CUDA toolkit 非搭載環境でもビルドは成立する
//! （実行時のみ要求。`.claude/rules/deps-policy.md`。CI は `build-no-cuda-toolkit` ジョブ）。
//!
//! - **数値契約**: `backend-cpu` との一致は統一複合判定（相対誤差 1e-3 未満 または
//!   絶対誤差 1e-5 未満）で、FMA 契約は CPU 参照実装（`f32::mul_add`）と揃える
//!   （`.claude/rules/coding-rust.md`）。f16 向け許容誤差の設計・採用はユーザー承認必須で
//!   #36 のスコープ外として未着手（`tests/cpu_cuda_parity.rs` 冒頭参照）。
//! - **安全性**: 手動境界検査は省略しない（REQ-8）。FFI 境界の `unsafe` は必要最小限にして
//!   理由コメントを付す（`.claude/rules/security.md`）。
//! - **非 panic ゲート**: `libcuda`/`libnvrtc` が `dlopen` できない環境で `cudarc` を直接呼ぶと
//!   panic するため、初期化入口（`CudaDevice::new`・`CudaDevice::device_count`・`compile_ptx`）は
//!   `is_culib_present()` でゲートして `CudaError::DriverUnavailable`／`NvrtcUnavailable` を返す。
//!   [`device::CudaDeviceProvider`] も同じゲートで、非搭載時は `is_available() == false`・
//!   `enumerate() == Ok(vec![])`。実機依存テストは `#[ignore]`（`make test-ignored-cuda`）。
//! - **GEMM 経路**: naive／tiled／f16 WMMA（[`CudaWmmaGemm`]）／TF32 WMMA
//!   （[`CudaGemm::run_wmma_tf32`]）／`mma.sync`（[`CudaMmaGemm`]。cc>=8.0 ゲート）。設計は
//!   `docs/cuda-tensor-core-design.md`。WMMA の opt カーネル（`kernels_wmma_opt`）は `new` 時に
//!   コンパイル・ロードできれば優先し、失敗なら基本 WMMA カーネルへ自動フォールバックする。
//!   `mma.sync` の XOR swizzle（バンクコンフリクト低減）は未実装（`kernels_mma.rs` 冒頭参照）。
//! - **自動選択**: [`CudaGemmAuto`] は `select_gemm_kernel`（`docs/dispatch-rules-design.md`）に従い
//!   naive／tiled を呼び分け、f32 は常に Tiled。TF32 は #186 の承認まで自動経路に含めない。
//!   f16 `KernelKind::MatrixUnit` 時の実装選択は `gemm_auto::select_f16_matrix_unit_impl`。
//!   優先順位は `CudaMmaGemm → CudaWmmaGemm → Tiled`（`gemm_auto::MMA_PRIORITY_PRODUCTION_ENABLED
//!   = true`）で、cc>=8.0・整列形状で `mma` が構築済みなら優先し、満たさなければ
//!   `CudaWmmaGemm → Tiled` へ倒れる。直接指定の既存 API はテスト・証跡用途に温存する。
//! - **swizzle**: `swizzle::should_apply_swizzle` は総タイル数 >= 2048・M/N ブロック数が
//!   実測点（M=N=K=4096）相当以上・K >= 4096・正方形（`m == n`）のすべてを満たすときだけ適用し、
//!   外れは base へ倒す（`docs/perf/cuda-gemm-swizzle-ab.md`）。`CudaMmaGemm::new` へ結線済みで、
//!   明示幅指定・強制適用の `new_with_swizzle`／`new_without_swizzle` と
//!   `mma_f16_source_with_swizzle` は opt-in・`internal-diagnostics` feature 限定。
//! - **`memory`**: [`memory::CudaMemory`] は `MemoryOps` の CUDA 実装で、`CudaDevice` 経由でのみ
//!   構築できるため上記の非 panic ゲートを共有する。

//! - **`ops`**: [`ops::CudaBackendOps`] の `gemm` は tiled f32 固定。elementwise 5 演算・
//!   `gemm_bias_act`（epilogue 融合）・RMSNorm／softmax 融合を実装済みで、`run_fused` は canonical
//!   プランだけをルーティングし、一致しないプランは既定の `Unsupported` のまま。`bias` の
//!   ブロードキャスト形状が非厳密一致なら `gemm_bias_act` は非融合合成へ倒す
//!   （`ops::gemm_bias_act_route`）。reduction（`sum`／`max`）は GPU カーネル未実装で
//!   `BackendError::Unsupported`（out-of-scope-tracking.md 対象）。
//! - **コンパイルキャッシュ**: [`CudaKernelDescriptor`]・[`CudaKernelCacheKey`] が shape 特化の鍵。
//!   `module_cache`（プロセス内 LRU → ディスク → NVRTC。容量は
//!   `RUST_AI_CUDA_MODULE_CACHE_CAPACITY`、既定 32・上限 1024）を `RenderedMmaKernel::compile`・
//!   `CudaGemm::new` が使い、ディスク失敗は縮退運転する。ビルド時 PTX 埋め込みは REQ-2 と衝突する
//!   ため不採用（`docs/backend-cuda-ptx-embedding-decision.md`）。`CudaWmmaGemm::new`・
//!   elementwise／transpose 群は未結線（将来の横展開は別イシューで判断する）。
//! - **TF32 `mma.sync`**: [`CudaMmaTf32Gemm`]（`kernels_mma_tf32.rs`／`gemm_mma_tf32.rs`）は
//!   `mma.sync`(m16n8k8)/`ldmatrix`/`cp.async` の独立経路で、既存の TF32 本番経路
//!   （`CudaGemm::run_wmma_tf32`）と並存し、本番ディスパッチへは結線しない。数値一致回帰・
//!   parity 非後退契約・本番採否は #802 で扱う。
//! - **`context_cache`**: `ordinal` をキーに `CudaDevice`／`CudaGemm`／`CudaElementwise`／
//!   `CudaRmsNorm`／`CudaSoftmax` をプロセスワイドに常駐させ、`ops.rs`・`device.rs` から
//!   参照する（演算呼び出しごとの `CudaContext` 生成・NVRTC コンパイルの固定オーバーヘッドを
//!   避ける）。カーネルソース・許容誤差・境界検査には触れない。
//! - **`precision`**: `ops::CudaBackendOps::gemm` は既定で FP32 厳密（`run_tiled_f32`）。
//!   `precision::set_gemm_precision`（`facade::set_cuda_gemm_precision` から到達）で
//!   `CudaGemmPrecision::{Fp32Strict, Tf32, Tf32x3}` を opt-in する（`Tf32` は
//!   `run_wmma_tf32`、`Tf32x3` は `gemm_mma_tf32x3::CudaMmaTf32x3Gemm`）。既定 OFF・
//!   fail-closed（使用不能時に FP32 へ黙示フォールバックしない）。旧 API
//!   （`set_tf32_gemm_enabled`／`tf32_gemm_enabled`）は互換ラッパー（`precision.rs` 冒頭参照）。

mod context_cache;
pub mod device;
mod elementwise;
mod error;
mod gemm;
mod gemm_auto;
pub mod graph;
// イシュー #1035: f32 GEMM の形状別カーネル選択（simple / double-buffer /
// split-K）ヒューリスティック。GPU 資源を要さない純関数のみで構成し、
// `gemm.rs` の opt-in コンストラクタ（`internal-diagnostics` feature
// 限定）から参照される。本番既定経路（`CudaGemm::new`）へは未結線
// （実装計画 §3・§8 参照）。
// イシュー #2299: 純関数の大半はモジュール自身の unit test からも呼ばれる
// ため、feature 無効時の `cargo test`（build-no-cuda-toolkit ジョブ・
// 検証ゲート）でも網羅を保つ必要がある。`any(test, feature)` で両モジュール
// を gate し、feature が無効でも unit test 経路ではコンパイル対象にする
// （`internal-diagnostics` 無効時に unit test からも到達しない個別項目
// 〈`GemmVariantKind::SplitK` 等〉は、モジュール内で項目単位に feature の
// みの cfg を重ねて絞り込む）。
#[cfg(any(test, feature = "internal-diagnostics"))]
mod gemm_variant;
#[cfg(any(test, feature = "internal-diagnostics"))]
mod kernels_gemm_variants;
// イシュー #1035: 上記 2 モジュールを実際に NVRTC コンパイル・起動する
// opt-in 実行経路。`internal-diagnostics` feature（既定 off）限定
// （`gemm_variant_selection.rs` 冒頭ドキュメントコメント参照）。
#[cfg(feature = "internal-diagnostics")]
pub mod gemm_variant_selection;
// イシュー #926: CUDA GEMM の固定初期化コスト（tape_for 初期化コスト。
// フレームワーク横並びベンチ・PR #915 実測 440〜460 ms 帯）のフェーズ分解
// 診断テスト。`kernels`／`kernels_wmma_opt`（非公開 `mod`）へ到達するため
// integration test ではなくクレートルートの兄弟モジュールとして配置する
// （`init_cost_diag_tests.rs` 冒頭ドキュメンテーションコメント参照。
// `jit_cache_bench_tests.rs`〈#534・`nvrtc.rs` 子モジュール〉と同型の判断）。
// プロダクションコード（`ops.rs`・`gemm.rs`・`device.rs` 等）は本イシューで
// 変更しない（改善実装は Phase 2 のスコープ）。
mod gemm_mma;
mod gemm_mma_tf32;
mod gemm_mma_tf32x3;
mod gemm_wmma;
// イシュー #956: #946（`context_cache` プロセス内キャッシュ）反映後の
// fresh モード GEMM で N=2048 のみに現れる約 166 ms の再現性ある固定
// コストのフェーズ分解診断テスト。`init_cost_diag_tests`（#926）と同じ
// 理由（`kernels` 系非公開 `mod`・`context_cache` 非公開 `mod` への到達）
// でクレートルートの兄弟モジュールとして配置する
// （`fresh_overhead_diag_tests.rs` 冒頭ドキュメンテーションコメント
// 参照）。プロダクションコード（`gemm.rs`・`memory.rs`・
// `context_cache.rs` 等）は本イシューで変更しない。
#[cfg(test)]
mod fresh_overhead_diag_tests;
// イシュー #1182: `gemm --mode reuse --phases`（framework-compare）の
// `matmul` 区間内訳（H2D／カーネル専有時間／D2H／同期）を実測分解する
// 診断テスト。`launch_tiled_f32_pooled`（`pub(crate)`）・
// `context_cache::{cached_device, cached_gemm, cached_allocator}` へ
// 到達する必要があるため、`fresh_overhead_diag_tests` と同じ理由で
// クレートルートの兄弟モジュールとして配置する。
#[cfg(test)]
mod gemm_reuse_phase_diag_tests;
// イシュー #2109: CUDA N=256 GEMM の起動固定費（launch 回数・同期・
// device idle）を多層分解する診断テスト。`gemm_reuse_phase_diag_tests`
// と同じ理由（`pub(crate)` の `context_cache`・`gemm` 診断項目へ到達）
// でクレートルートの兄弟モジュールとして配置する。プロダクション
// コードは診断カウンタ（`gemm.rs`。cfg 限定）以外変更しない。
#[cfg(test)]
mod gemm_small_launch_cost_diag_tests;
#[cfg(test)]
mod init_cost_diag_tests;
// イシュー #3223: デバイス入力 GEMM 入口が H2D・同期・D2H を出さないことの
// 診断カウンタ検証（`gemm_small_launch_cost_diag_tests` と同じ理由で兄弟配置）。
#[cfg(test)]
mod gemm_device_input_diag_tests_3223;
// イシュー #3224: 常駐化 3 部品（ReLU マスク・MSE・dW／d_input）の MLP 形状での
// 同期・D2H（GEMM は H2D も）0 の検証と tracked 連結区間の確認（兄弟配置の理由は同上）。
#[cfg(test)]
mod train_step_parts_sync_diag_tests_3224;
// イシュー #4376: `download_many` が待ちを 1 回にまとめることの実機検証（兄弟配置の理由は同上）。
#[cfg(test)]
mod download_many_sync_diag_tests_4376;
// イシュー #4393: `fit_on` 1 回ぶんの転送・待ち回数を、呼び出し列の再現で記録する実機診断（兄弟配置の理由は同上）。
#[cfg(test)]
mod fit_on_transfer_diag_tests_4393;
// イシュー #4601: CNN・Transformer 構成の fit_on の転送・待ち回数の記録（#4393 と同じ再現方式。記録専用）。
#[cfg(test)]
mod fit_on_transfer_diag_tests_4601;
// イシュー #4579: 常駐 MHA backward 部品の転送・待ちが step 内で 0 であることの実機診断（兄弟配置の理由は同上）。
#[cfg(test)]
mod mha_backward_transfer_diag_tests_4579;
// イシュー #3250: 常駐入力の行列積・推論チェーン層列が窓の中で入力 H2D を起こさないことの
// 検証（兄弟配置の理由は同上）。
#[cfg(test)]
mod resident_input_diag_tests_3250;
// イシュー #3252: 学習ステップ全体のチェーンが窓の中で同期・D2H・H2D・確保を起こさず、loss を読む
// 1 回だけが同期になることの実機診断（兄弟配置の理由は同上）。
#[cfg(test)]
mod train_step_chain_diag_tests_3252;
// イシュー #3260: 学習 step 全体の Graph capture（opt-in・既定 OFF）の bit 一致・fail-safe・
// 再 capture・別スレッド衝突・replay 窓のカウンタの実機テスト（兄弟配置の理由は同上）。
#[cfg(test)]
mod train_step_graph_diag_tests_3260;
// イシュー #3596: graph の replay と非 capture チェーンが ordinal 共有の永続ワークスペース
// （MSE partial）を取り合う経路の GB10 診断テスト（`train_step_graph_diag_tests_3260` の
// ヘルパーを使う兄弟配置）。
#[cfg(test)]
mod train_graph_shared_workspace_tests_3596;
// イシュー #2116: CUDA train reuse の `forward_resident` 区間（層ごとの
// `gemm_resident_rhs` 往復・未融合 relu・mse の H2D／確保／起動／同期 D2H）を
// 層の種類別・batch 別に分解する診断テスト。`context_cache`・
// `CudaBufferHandle`・`launch_tiled_bias_act_f32_resident`（いずれも非公開）へ
// 到達する必要があるため `gemm_reuse_phase_diag_tests` と同じ理由で
// クレートルートの兄弟モジュールとして配置する。本番コードは変更しない。
#[cfg(test)]
mod train_forward_resident_diag_tests;
// イシュー #1436: 借用ビュー readout（#1335／#1336／#1337。#1438 で
// bench-fandhe の既定経路化・旧計測専用 cargo feature は撤去済み）
// 有効時の CUDA reuse N=1024/2048 後退（15.04 倍・1.20 倍）を、D2H
// 読み出し方式別（`clone_dtoh`＋`to_vec` 複製 / `clone_dtoh` 借用
// keep-alive / 借用＋ダミー確保-解放 / 事前タッチ済み再利用宛先）に
// 分解する診断テスト。`context_cache`・`launch_tiled_f32_pooled` へ
// 到達する必要があるため `gemm_reuse_phase_diag_tests` と同じ理由で
// クレートルートの兄弟モジュールとして配置する。
// イシュー #2069: `CudaBackendOps::adam_step_device` の in-place Adam・
// AdamW 常駐 step カーネル起動 API（`sgd.rs`／`kernels_sgd.rs` と同じ
// 「起動 API／NVRTC カーネル文字列」の 2 ファイル構成）。
mod adam;
pub mod fused_elementwise;
#[doc(hidden)]
pub mod fused_elementwise_model;
mod huber;
mod kernels;
mod kernels_adam;
mod kernels_batch_norm;
mod kernels_bce;
mod kernels_elementwise;
mod kernels_fused_elementwise;
mod kernels_huber;
mod kernels_kl_div;
mod kernels_layer_norm;
mod kernels_linalg;
mod kernels_paged_kv;
// softmax VJP（#4578）。呼び出し元は `elementwise::softmax_vjp`（MHA backward 部品。#4579 で結線）。
mod kernels_softmax_vjp;
// 分解系 3 カーネル（cholesky・QR・eigh。イシュー #2675・docs/backend-gpu-linalg-decision.md）
mod kernels_cross_entropy;
mod kernels_embedding;
mod kernels_linalg_factor;
mod kernels_log_softmax_backward;
mod kernels_mma;
mod kernels_mma_tf32;
mod kernels_mma_tf32x3;
mod kernels_mse;
mod kernels_nll;
mod kernels_norm_backward;
mod kernels_rmsnorm;
mod kernels_rnn_cell;
// イシュー #2674: LU 系線形代数の内部 opt-in ゲート（既定 OFF・facade は 1 行委譲で公開〈#3405〉）。
// 設計判断は docs/backend-gpu-linalg-decision.md。
pub mod linalg;
// イシュー #1700: `ScalarUnaryOp`／`ScalarBinaryOp`（`tensor-core::
// scalar_op`）の式テンプレート基盤（NVRTC ソース生成）。固定カーネル
// 集合の `kernels_elementwise` とは異なり、kind ごとにソースを実行時
// 生成する。
mod kernels_scalar_op;
mod kernels_sgd;
mod kernels_softmax;
mod kernels_tiled_pipeline;
mod kernels_tiled_pipeline_128x64;
mod kernels_transpose;
mod kernels_wmma;
mod kernels_wmma_opt;
#[cfg(test)]
mod readout_regression_diag_tests_1436;
// イシュー #2125・#2126: warp 幅依存カーネル定数の導出元（NVRTC ソースへの
// `WARP_SIZE` 等の数値 `#define` 注入。`kernels_{rmsnorm,softmax,mse}.rs` が使う）。
mod warp_geometry;
// イシュー #2107: readback 区間（D2H 宛先確保・事前タッチ・D2H 発行・同期）を
// サブフェーズ分解し、`docs/perf/cuda-gemm-reuse-phase-breakdown.md` §12.5 の
// 未説明分への帰属を検証する診断テスト（Layer B 計装）。`pub(crate)` 項目
// （`context_cache`・`launch_tiled_f32_pooled`・`memory::readback`）へ到達する
// ためクレートルートの兄弟モジュールとして配置する。本番経路は変更しない。
#[cfg(test)]
mod readback_attribution_diag_tests_2107;
// イシュー #3186: reuse が fresh の 2 倍以上遅い原因（窓の構成〈tape 蓄積〉
// × readback 宛先方式）の切り分け計装。#2107 の入力生成・統計ヘルパーを共用する
// ため 2107 の兄弟モジュールとして配置する。本番経路は変更しない。
#[cfg(test)]
mod fresh_reuse_window_diag_tests_3186;
// イシュー #1336: `MemoryOps::with_host_view` の CUDA 実装
// （`memory.rs`）が使う、形状ごとに再利用するホストステージング
// バッファのキャッシュ（D2H 側）。イシュー #1585 で H2D 側（`memory.rs`
// の `upload_inner`／`upload_into`・`gemm.rs`・`ops.rs` の H2D 発行）
// 向けの対称な opt-in staging を同モジュールへ追加した。crate 内部限定
// （`memory.rs`／`gemm.rs`／`ops.rs` のみが参照。opt-in トグルのみ
// `pub use` 経由で crate 外部へ公開）。
mod batch_norm;
mod bce;
mod host_staging;
mod kl_div;
mod layer_norm;
mod log_softmax_backward;
pub mod memory;
mod mha;
mod module_cache;
mod mse;
mod nll;
mod norm_backward;
mod paged_kv;
mod readback_policy;
mod readback_prefetch;
mod rnn_cell;
mod scratch;
// イシュー #1584: 汎用 reduction（`sum`／`max`）起動 API・カーネル
// ソース。`mse.rs`／`kernels_mse.rs` と同じ 2 ファイル構成
// （起動 API／NVRTC カーネル文字列の責務分離）。
mod kernels_reduce;
mod reduce;
// イシュー #1948: argmax／argmin（`torch.argmax`／`torch.argmin`
// 相当）起動 API・カーネルソース。`reduce.rs` とは別ハンドル
// （`CudaArgReduce`）に分離する（`reduce.rs`／`arg_reduce.rs` モジュール
// doc 参照）。
mod arg_reduce;
mod kernels_arg_reduce;
// イシュー #1777: gather／scatter（`torch.gather`／`torch.scatter`／
// `torch.scatter_add` 相当）起動 API・カーネルソース。`reduce.rs`／
// `kernels_reduce.rs` と同じ 2 ファイル構成（起動 API／NVRTC カーネル
// 文字列の責務分離）。
mod gather_scatter;
mod interpolate;
mod kernels_gather_scatter;
mod kernels_interpolate;
mod kernels_sort;
// イシュー #1756: pad（`torch.nn.functional.pad(mode='constant')`
// 相当）起動 API・カーネルソース。`gather_scatter.rs`／
// `kernels_gather_scatter.rs` と同じ 2 ファイル構成。
mod cast;
mod constant_pad;
mod kernels_cast;
mod kernels_constant_pad;
// イシュー #1766: Conv2d の im2col／col2im（`torch.nn.functional.
// unfold` の grouped 版相当・その随伴）起動 API・カーネルソース。
// `gather_scatter.rs`／`kernels_gather_scatter.rs` と同じ 2 ファイル
// 構成。
mod im2col;
mod kernels_im2col;
mod kernels_unique;
// イシュー #1729: MaxPool／AvgPool／AdaptiveAvgPool（2d。設計
// `docs/pooling-ops-design.md`）の forward カーネル起動 API・
// カーネルソース。共有基盤（`Pool2dParams`・`BackendOps` 3 メソッド）
// を導入する兄弟イシュー #1728 が本実装時点でまだ `main` に無いため、
// `ops.rs::CudaBackendOps` への override 配線を持たない（`pooling.rs`
// モジュール doc 参照）。
mod kernels_pooling;
mod pooling;
// `kernels_pooling.rs::MAX_POOL2D_F32` 等の逐語ホストモデル
// （`sort_model.rs`／`unique_model.rs` と同型）。ファイル全体が
// `#![cfg(test)]`（`pooling_model.rs` 冒頭参照）のため非 test ビルドでは
// 存在しない。
mod pooling_model;
// イシュー #3221: `BackendOps::relu_backward_mask_device` の GPU 非依存な
// 検証・ホストモデル。integration test（`tests/relu_mask_cpu_reference.rs`）が
// 使うため `pub`（内部用・安定性保証なし）。
pub mod gemm_device_model;
pub mod relu_mask_model;
mod sort;
mod sort_model;
mod unique;
mod unique_model;
// イシュー #1740: 累積和／累積積（`torch.cumsum`／`torch.cumprod`
// 相当）起動 API・カーネルソース。`gather_scatter.rs`／
// `kernels_gather_scatter.rs` と同じ 2 ファイル構成（起動 API／NVRTC
// カーネル文字列の責務分離）。
mod kernels_scan;
mod scan;
// イシュー #1024: `module_cache`／NVRTC ディスクキャッシュへの結線
// （`gemm.rs::CudaGemm::new`）を実機で検証する `#[ignore]` テスト。
// `context_cache`（非公開 `mod`）へ到達する必要があるため
// `init_cost_diag_tests` と同じ理由でクレートルートの兄弟モジュールとして
// 配置する。
#[cfg(test)]
mod module_cache_wiring_tests;
// イシュー #1700: `context_cache::cached_scalar_unary_kernel`／
// `cached_scalar_binary_kernel`（非公開 `context_cache` へ到達する必要が
// あるため `module_cache_wiring_tests` と同じ理由でクレートルートの
// 兄弟モジュールとして配置する）への結線を実機で検証する `#[ignore]`
// テスト。
mod nvrtc;
mod ops;
pub mod placement;
mod pool;
pub mod precision;
mod rmsnorm;
#[cfg(test)]
mod scalar_op_cache_wiring_tests;
mod sgd;
mod softmax;
mod swizzle;
mod transpose;
// イシュー #1704: `TypedOps<half::bf16>` の CUDA 実装（ホスト側 bf16⇔f32
// 変換＋既存 f32 `BackendOps` カーネルへの委譲。cudarc 0.19.8 の
// `DeviceRepr for half::bf16` 可用性調査結果は `typed_bf16.rs` 冒頭
// コメント・`docs/backend-dtype-dispatch-design.md` §5／§12 参照）。
mod typed_bf16;
mod typed_f16;
// イシュー #2060: `TypedOps<f64>` の CUDA ネイティブカーネル実装
// （`gemm`／`add`／`mul`／`relu`／`exp`／`tanh`／`sum`／`max`）。
// `kernels.rs`／`kernels_elementwise.rs`／`kernels_reduce.rs` と同じ
// 「起動 API（`typed_f64.rs`）／NVRTC カーネル文字列
// （`kernels_typed_f64.rs`）」の責務分離。
mod kernels_typed_f64;
mod typed_f64;

pub use device::{CudaDevice, CudaDeviceProvider};
pub use elementwise::CudaElementwise;
pub use error::CudaError;
pub use gemm::CudaGemm;
// `TiledF32Kernel`（`Classic`/`Pipeline`）は `CudaGemm::run_tiled_f32` 系 3 入口が実際に
// どちらのカーネルへ分岐したかを表す観測用の型（`gemm.rs::TiledF32Kernel` 冒頭参照）。
// 内部カーネルディスパッチの実装詳細そのものを型として公開することになるため、
// `SpecializedMmaKernelHandle` 等と同じ `internal-diagnostics` feature（既定 off）限定で
// 公開する（`CudaGemm::tiled_f32_kernel_for` が本型を返す唯一の公開経路で、同メソッドも
// 同 feature でゲートする。`tests/cpu_cuda_tiled_pipeline_parity.rs` は既に
// `required-features` を指定済み）。
pub use bce::CudaBce;
#[cfg(feature = "internal-diagnostics")]
pub use gemm::TiledF32Kernel;
pub use huber::CudaHuber;
pub use kl_div::CudaKlDiv;
pub use mse::CudaMse;
pub use nll::{CudaNll, NllLayout};
pub use rnn_cell::CudaRnnCell;
// イシュー #1584: 汎用 reduction（`sum`／`max`）の実機 `#[ignore]`
// テスト（`tests/reduce_parity.rs`）が crate 外から `CudaReduce` を
// 直接構築するために公開する（`CudaMse` と同じ理由）。
pub use reduce::CudaReduce;
// `TiledPipelineFunction`／`CudaGemm::compile_tiled_pipeline_variant`／
// `CudaGemm::launch_tiled_pipeline_f32` はベンチ専用の常駐 API。本番既定経路
// （`CudaGemm::new`）は `run_tiled_f32` 系 3 入口へ形状条件付きに結線済みで、整列形状
// （`n % 4 == 0 && k % 4 == 0`）かつ `new` 時のコンパイル成功時だけ pipeline へ分岐し、
// それ以外は classic へ fail-closed にフォールバックする
// （`gemm.rs::CudaGemm::select_tiled_f32_kernel`）。feature ゲートするのは
// `TiledPipelineFunction` 型・`compile_tiled_pipeline_variant`・`launch_tiled_pipeline_f32`
// （常駐ハンドルを外部から扱う診断・ベンチ専用 API）で、本番結線はこれらに依存しない。
// 通常ビルドの公開 API 面へ漏出させないよう `SpecializedMmaKernelHandle` と同じ
// `internal-diagnostics` feature（既定 off）でゲートし、
// `examples/gemm_tiled_pipeline_bench.rs`・`tests/cpu_cuda_tiled_pipeline_parity.rs` は
// `Cargo.toml` の `required-features = ["internal-diagnostics"]` で到達する
// （`cargo test --all-features` でのみビルド・実行される）。この型を公開面へ露出する
// 経路は feature ゲート済みの 2 関数（`gemm.rs`）以外にない。
#[cfg(feature = "internal-diagnostics")]
pub use gemm::TiledPipelineFunction;
// `TiledPipelineTile`（イシュー #1343。`TiledPipelineFunction` が保持する
// タイル構成タグ）は `CudaGemm::tiled_pipeline_tile` の戻り値としてのみ
// 公開面へ現れる。同メソッドが `internal-diagnostics` feature 限定
// （`gemm.rs::CudaGemm::tiled_pipeline_tile` ドキュメンテーションコメント
// 参照）のため、本 re-export も同じ feature でゲートする
// （`TiledPipelineFunction` re-export と同じ判断パターン）。
#[cfg(feature = "internal-diagnostics")]
pub use gemm::TiledPipelineTile;
// `PersistentTiledPipelineFunction`／`CudaGemm::compile_tiled_pipeline_
// persistent_variant`／`CudaGemm::launch_tiled_pipeline_persistent_f32`
// はベンチ・実機自己検証専用の常駐 API（イシュー #1346。persistent タイル
// キュー版 f32 pipeline カーネルの opt-in ハンドル）。`TiledPipelineFunction`
// と同じ判断パターン（テスト・ベンチ専用の意図に反して通常ビルドの安定
// した公開 API 面へ漏出させない）で `internal-diagnostics` feature
// （既定 off）でゲートする。`examples/gemm_tiled_pipeline_persistent_bench.rs`・
// `tests/cpu_cuda_tiled_pipeline_persistent_parity.rs` の常駐 API 使用
// 箇所は `Cargo.toml` の `[[example]]`/`[[test]]` セクションで
// `required-features = ["internal-diagnostics"]` を指定して到達する。
// **本番既定経路（`CudaGemm::new`）は本型を一切生成しない**（`gemm.rs::
// PersistentTiledPipelineFunction` ドキュメンテーションコメント参照）。
#[cfg(feature = "internal-diagnostics")]
pub use gemm::PersistentTiledPipelineFunction;
// `StreamKTiledPipelineFunction`／`StreamKPlan`／`CudaGemm::
// compile_tiled_pipeline_streamk_variant`／`CudaGemm::
// launch_tiled_pipeline_streamk_f32`／`CudaGemm::run_tiled_pipeline_
// streamk_f32` は最終 wave 限定 Stream-K（固定順序 fixup）版のベンチ・
// 実機自己検証専用の常駐 API（イシュー #1358）。`PersistentTiledPipelineFunction`
// と同じ判断パターン（テスト・ベンチ専用の意図に反して通常ビルドの安定
// した公開 API 面へ漏出させない）で `internal-diagnostics` feature
// （既定 off）でゲートする。`examples/gemm_tiled_pipeline_persistent_bench.rs`・
// `tests/cpu_cuda_tiled_pipeline_streamk_parity.rs` の常駐 API 使用箇所は
// `Cargo.toml` の `[[example]]`/`[[test]]` セクションで
// `required-features = ["internal-diagnostics"]` を指定して到達する。
// **本番既定経路（`CudaGemm::new`）は本型を一切生成しない**（`gemm.rs::
// StreamKTiledPipelineFunction` ドキュメンテーションコメント参照）。
#[cfg(feature = "internal-diagnostics")]
pub use gemm::{StreamKPlan, StreamKTiledPipelineFunction};
// `TmaTiledPipelineFunction`／`CudaGemm::compile_tiled_pipeline_tma_variant`／
// `CudaGemm::launch_tiled_pipeline_tma_f32`／`CudaGemm::
// run_tiled_pipeline_tma_f32` は TMA（cp.async.bulk.tensor）ロード経路
// Stage 1（イシュー #1975・設計 docs/backend-cuda-tma-gemm-load-design.md）
// のベンチ・実機自己検証専用の常駐 API。`PersistentTiledPipelineFunction`・
// `StreamKTiledPipelineFunction` と同じ判断パターンで `internal-diagnostics`
// feature（既定 off）でゲートする。`TmaSwizzleA`（A タイルの swizzle
// モード選択パラメータ）も同じゲートで公開する。**本番既定経路
// （`CudaGemm::new`）は本節の型を一切生成しない**
// （`gemm.rs::tma_tiled_pipeline` モジュールコメント参照）。
// `TmaTiledPipelineMaps`／`CudaGemm::prepare_tiled_pipeline_tma_maps`／
// `CudaGemm::launch_tiled_pipeline_tma_f32_prepared`（イシュー #1976）は
// テンソルマップの事前 encode と起動を分離する API で、ゲート C（純
// カーネル時間）の計測区間統一が目的（`encode_tensor_map_2d_f32` の
// driver 接触コストを計測ループの外へ出す）。同じゲートで公開する。
#[cfg(feature = "internal-diagnostics")]
pub use gemm::{TmaTiledPipelineFunction, TmaTiledPipelineMaps};
pub use gemm_auto::{
    CostModelParams, CudaGemmAuto, MeasuredBandwidth, SM121_MEASURED_BANDWIDTH, TileCandidate,
    TileSelection, TileSelectionBasis, derive_stages_for_device, enumerate_tile_candidates,
    enumerate_tile_candidates_for_device, select_tile_config, select_tile_config_for_device,
};
// `TmaRowMap`（イシュー #3214。128×64 TMA 版のスレッド→行割り当て腕）も同じゲート。
#[cfg(feature = "internal-diagnostics")]
pub use kernels_tiled_pipeline::{TmaRowMap, TmaSwizzleA};
// イシュー #2122（PR-B）: TMA swizzle 意味論プローブが候補モデルとして再利用する
// ホスト側モデル（`TmaSwizzleA::B64` 仮説の逐語）。`TmaSwizzleA` と同じゲート
// （`internal-diagnostics`。既定 off）で公開し、通常ビルドの公開面は増やさない。
#[cfg(feature = "internal-diagnostics")]
pub use kernels_tiled_pipeline::tma_swizzled_chunk_a;
// `F16MatrixUnitImpl`（`CudaGemmAuto::run_f16` の内部ディスパッチ実装選択を表す列挙型）・
// `CudaGemmAuto::f16_matrix_unit_impl`（その診断アクセサ）は診断・テスト用の内部表現で、
// 利用者向け切替 API ではない。`SpecializedMmaKernelHandle`・`diagnostics` モジュールと
// 同じく `internal-diagnostics` feature（既定 off）でゲートする。将来の内部カーネル選択の
// 変更を破壊的変更にしないため、実装選択は `run_f16` の戻り値だけで観測させる。
// `tests/gemm_auto.rs` は診断アクセサを使うテスト関数だけを同 feature で `#[cfg]` ゲートし、
// 非依存のテストは feature 無指定でも実行される。
#[cfg(feature = "internal-diagnostics")]
pub use gemm_auto::F16MatrixUnitImpl;
// `SpecializedMmaKernelHandle`／`run_specialized_mma_f16` はテスト・ベンチ専用の検証用
// ハンドル（`gemm_auto.rs` 冒頭参照。本番ディスパッチ `CudaGemmAuto::run_f16` からは
// 呼ばれない）。通常ビルドの安定した公開 API 面へ出さないよう、`diagnostics` モジュールと
// 同じ `internal-diagnostics` feature（既定 off）でゲートする。`tests/
// specialized_mma_parity.rs` は `Cargo.toml` の `[[test]]` の
// `required-features = ["internal-diagnostics"]` で到達する（`cargo test --all-features`
// でのみビルド・実行される）。
#[cfg(feature = "internal-diagnostics")]
pub use gemm_auto::{SpecializedMmaKernelHandle, run_specialized_mma_f16};
pub use gemm_mma::CudaMmaGemm;
pub use gemm_mma_tf32::CudaMmaTf32Gemm;
pub use gemm_mma_tf32x3::{CudaMmaTf32x3Gemm, ValidatedTf32x3Inputs};
pub use gemm_wmma::CudaWmmaGemm;
pub use memory::CudaMemory;
// `HostStagingStats`（`CudaMemory::host_staging_stats` の戻り値。イシュー
// #1336）は `with_host_view` の D2H ステージングキャッシュ挙動を覗く
// 実機診断専用の補助型のため、`gemm_profile_target` 等と同じ
// `internal-diagnostics` feature（既定 off）でゲートし通常ビルドの公開
// API 面から除外する（`memory.rs::CudaMemory::host_staging_stats` の
// 同一ゲートと対）。`mod host_staging;`（非公開）は本 re-export のみを
// 通じて到達可能になる。
#[cfg(feature = "internal-diagnostics")]
pub use host_staging::HostStagingStats;
// `HostStagingKind`（`Pinned`／`Pageable`）は `CudaMemory::with_host_view_using_kind`
// （同じく `internal-diagnostics` feature 限定。`Pinned` 経路の実機検証・A/B 比較入口）の
// 引数型として crate 外部（実機 `#[ignore]` テスト）へ公開する。`HostStagingStats`
// re-export と同一ゲート・同一理由。
#[cfg(feature = "internal-diagnostics")]
pub use host_staging::HostStagingKind;
pub use layer_norm::CudaLayerNorm;
pub use log_softmax_backward::CudaLogSoftmaxBackward;
// イシュー #1735: BatchNorm1d／2d 順伝播カーネル起動 API（`layer_norm.rs`
// と同型）。`crates/backend-cuda/tests/batch_norm_parity.rs` から
// クレート外部として参照する。
pub use batch_norm::CudaBatchNorm;
// H2D pinned staging の opt-in スイッチ（イシュー #1585。`crate::
// placement::{set_managed_placement_enabled, managed_placement_enabled}`
// と同型のプロセスワイド `AtomicBool` トグル）。`internal-diagnostics`
// feature でゲートしない: managed placement 同様、facade の公開 API
// （`fandhe_ai::set_cuda_pinned_h2d_enabled`）が薄く委譲する通常の
// 公開スイッチであり、統計・種別を覗く診断専用型（上記 2 つ）とは
// 性質が異なる。
pub use host_staging::{pinned_h2d_enabled, set_pinned_h2d_enabled};
pub use norm_backward::{CudaNormBackward, LayerNormBackwardHostOutput, NormBackwardShape};
pub use nvrtc::{
    CompiledDims, CudaKernelCacheKey, CudaKernelDescriptor, MAX_PIPELINE_STAGES, compile_ptx,
    derive_pipeline_stages, nvrtc_version,
};
pub use ops::CudaBackendOps;
pub use rmsnorm::{CudaRmsNorm, RmsNormShape};
pub use softmax::CudaSoftmax;
pub use transpose::CudaTranspose;

/// `kernels_mma`／`kernels_wmma_opt`（非公開 `mod`）が持つブロックタイル定数を、診断専用の
/// 安定関数として公開する境界。`examples/gemm_profile_target.rs` の occupancy 概算がこの値を
/// 必要とするが、値を手元転記すると出典側の変更を検知できないため、`kernels_mma::MMA_BM`／
/// `_BN`・`kernels_wmma_opt::WMMA_TF32_OPT_BLOCK_M`／`_N` を crate 内部でのみ `use` し、
/// 値を返す関数だけを公開する。
///
/// **`internal-diagnostics` feature（既定 off）でのみコンパイルされる**（`Cargo.toml` の
/// `[features]` 参照）。この関数群自体が非公開カーネルのタイル形状を crate 外へ伝える契約に
/// なるため、`pub mod` として常時公開せず feature ゲートで既定ビルドの公開 API 面から除外する。
/// `examples/gemm_profile_target.rs` は `required-features` で本 feature を要求する
/// （`cargo build --example gemm_profile_target --features internal-diagnostics`）。
/// 通常の利用者は [`CudaGemm`]／[`CudaMmaGemm`]／[`ops::CudaBackendOps`] 等の安定 API を使い、
/// 本 feature を有効化する必要はない。
#[cfg(feature = "internal-diagnostics")]
pub mod diagnostics {
    use crate::{kernels_mma, kernels_mma_tf32, kernels_wmma_opt, swizzle};

    // イシュー #742: TF32 opt-staged 段数スイープ example
    // （`examples/gemm_wmma_tf32_staged_stages_bench.rs`）専用の再公開。
    // `kernels_wmma_opt` は非公開 `mod` のため、本モジュール（
    // `internal-diagnostics` feature 配下）を経由しないと crate 外部から
    // 到達できない（上記関数群と同じ「非公開モジュールへの薄い診断用
    // ラッパー」方針）。本番経路（`gemm.rs` の 3 段フォールバック選択・
    // `CudaGemm::run_wmma_tf32`）はこの再公開に一切依存しない。
    //
    // `render_wmma_tf32_staged`／`RenderedWmmaTf32StagedKernel`／`CompiledWmmaTf32StagedKernel`
    // （**static** 共有メモリ変種。本番経路と同一の `__shared__` 宣言・同一 occupancy）も
    // 再公開する。`examples/gemm_profile_target.rs` の `--b-pad` 計測が dyn 変種
    // （約 29KiB・3 blocks/SM）だけだと、`b_pad` の効果と本番の static 変種
    // （44.8〜45.6KiB・2 blocks/SM）との occupancy 差が交絡するため、本番と同一レイアウトの
    // まま `b_pad` のみを変数化できるようにする。
    pub use kernels_wmma_opt::{
        CompiledWmmaTf32StagedDynKernel, CompiledWmmaTf32StagedKernel,
        RenderedWmmaTf32StagedDynKernel, RenderedWmmaTf32StagedKernel, WmmaTf32StagedKernelConfig,
        render_wmma_tf32_staged, render_wmma_tf32_staged_dyn, wmma_tf32_staged_dyn_smem_bytes,
    };

    // `examples/mma_ptx_dump.rs`（NVRTC で PTX を生成してダンプし、DGX 実機の
    // `ptxas -arch=sm_121 -v` へオフラインで掛けてレジスタ使用量・スピルを観測する診断
    // バイナリ）がカーネルソース文字列を必要とする。`kernels_mma` は非公開 `mod` のため、
    // `mma_f16_source`／`mma_f16_source_with_swizzle` を本モジュール経由でのみ crate 外部へ
    // 公開する（上記関数群と同じ「非公開モジュールへの薄い診断用ラッパー」方針）。本番経路
    // （`gemm_mma.rs::CudaMmaGemm::new`・`new_with_swizzle`・`new_without_swizzle`）は
    // この再公開に依存せず `kernels_mma` を直接 `use` する。
    pub use kernels_mma::{mma_f16_source, mma_f16_source_with_swizzle};

    // イシュー #803: warp タイル拡大候補（`docs/perf/
    // cuda-gemm-mma-warp-tile-register-budget.md` §3.1 候補表）のレジスタ
    // 収支を `examples/mma_ptx_dump.rs` から実機 `ptxas -v` で観測するための
    // 再公開。`mma_f16_source`／`mma_f16_source_with_swizzle` と同じ「非公開
    // モジュールへの薄い診断用ラッパー」方針（本モジュール冒頭コメント
    // 参照）。本番経路（`gemm_mma.rs`）はこの再公開に依存しない（#804 の
    // 本番結線まで `MMA_WARP_TILES_M`/`_N` 定数自体は無変更）。
    pub use kernels_mma::mma_f16_source_with_warp_tiles;

    // イシュー #804: ブロックタイル拡大・ステージ数増候補（実装計画
    // Step 1 の候補表。`docs/perf/cuda-gemm-mma-block-tile-stages.md`）を
    // `examples/mma_ptx_dump.rs` から観測するための再公開。
    // `mma_f16_source_with_warp_tiles`（#803・#822）と同じ「非公開
    // モジュールへの薄い診断用ラッパー」方針。本番経路（`gemm_mma.rs`）は
    // この再公開に依存しない（`MMA_BM`/`MMA_BN`/`MMA_STAGES` 等の本番定数は
    // 本イシュー時点で実機到達不能のため無変更のまま。計画 Step F 参照）。
    pub use kernels_mma::mma_f16_source_with_block_tile;

    // イシュー #840: #804 が整備したブロックタイル拡大・ステージ数増
    // 候補ソース生成（上記 `mma_f16_source_with_block_tile`）を実際に
    // NVRTC コンパイル・起動して実機 A/B 計測するためのランナー型・
    // レイアウト導出ヘルパーの再公開。`examples/
    // gemm_mma_block_tile_bench.rs`（診断専用 A/B ランナー）専用。
    // `mma_f16_source_with_block_tile` と同じ「非公開モジュールへの薄い
    // 診断用ラッパー」方針。本番経路（`gemm_mma.rs`）はこの再公開・型に
    // 一切依存しない（本番定数〈`MMA_BM`/`MMA_BN`/`MMA_STAGES`〉・
    // `gemm_mma.rs` 本番コンストラクタは本イシューで無変更。採否判断・
    // 本番結線は後続イシュー #842 のスコープ）。
    pub use kernels_mma::{
        CompiledMmaF16BlockTileKernel, MmaBlockTileLayout, RenderedMmaF16BlockTileKernel,
        render_mma_f16_block_tile,
    };

    // イシュー #855: `render_mma_f16_block_tile` と同じ候補パラメータで、
    // 静的予算以下でも `extern __shared__` 動的 SMEM 変換を強制適用する
    // 対照実験用ランナー（`kernels_mma.rs::mma_f16_source_with_block_tile_
    // forced_dynamic_smem` ドキュメンテーションコメント「目的」節参照）。
    // 実機観測で「変換そのものの欠陥」か「候補定数側の潜在バグ」かを
    // 切り分けるための唯一の呼び出し元は
    // `examples/gemm_mma_block_tile_bench.rs`。本番経路はこの再公開に
    // 一切依存しない。
    pub use kernels_mma::render_mma_f16_block_tile_forced_dynamic_smem;

    // derive_mma_block_tile_layout は非公開関数（`kernels_mma.rs` 内部の
    // レイアウト導出ロジックの単一の真実源）だが、`examples/
    // gemm_mma_block_tile_bench.rs` は候補表定義・opt-in 予算比較・
    // 除外ログ出力に導出結果（`MmaBlockTileLayout`）を必要とするため、
    // 薄いラッパー関数として再公開する（`mma_swizzle_group_width` 等の
    // 「非公開ロジックへの薄い診断用関数ラッパー」方針と同型）。
    pub fn mma_f16_block_tile_layout(
        bm: u32,
        bn: u32,
        bk: u32,
        stages: u32,
        warp_tiles_m: u32,
        warp_tiles_n: u32,
    ) -> Result<MmaBlockTileLayout, crate::error::CudaError> {
        kernels_mma::derive_mma_block_tile_layout(bm, bn, bk, stages, warp_tiles_m, warp_tiles_n)
    }

    // `examples/gemm_mma_block_tile_bench.rs` の比較基準行（現行本番構成）が、候補行と同じ
    // 「単一の真実源」（`derive_mma_block_tile_layout`）経由で `threads`/`smem_bytes`/
    // `needs_dynamic_smem` を取得するための薄いラッパー。`MMA_STAGES`・パディング定数
    // （`MMA_A_PAD`/`_B_PAD`）の変更にベンチ CSV・`docs/perf/*.md` §4.1 転記値が追従する。
    pub fn mma_f16_block_tile_layout_production()
    -> Result<MmaBlockTileLayout, crate::error::CudaError> {
        kernels_mma::derive_mma_block_tile_layout(
            kernels_mma::MMA_BM,
            kernels_mma::MMA_BN,
            kernels_mma::MMA_BK,
            kernels_mma::MMA_STAGES,
            kernels_mma::MMA_WARP_TILES_M,
            kernels_mma::MMA_WARP_TILES_N,
        )
    }

    // イシュー #806: TF32 生 mma.sync 経路（`kernels_mma_tf32.rs`）の
    // ベースソース・ブロックタイル拡大候補を `examples/
    // mma_tf32_ptx_dump.rs` から観測するための再公開。
    // `mma_f16_source`/`mma_f16_source_with_block_tile`（#782・#804）と
    // 同じ「非公開モジュールへの薄い診断用ラッパー」方針。本番経路
    // （`gemm_mma_tf32.rs::CudaMmaTf32Gemm`）はこの再公開に依存しない
    // （`MMA_TF32_BM`/`MMA_TF32_BN`/`MMA_TF32_STAGES` 等の本番定数は
    // 本イシュー時点で実機到達不能のため無変更のまま）。
    pub use kernels_mma_tf32::{mma_tf32_source, mma_tf32_source_with_block_tile};

    // イシュー #841: #806（PR #832）が整備した TF32 生 `mma.sync` ブロック
    // タイル拡大・ステージ数増候補ソース生成（上記
    // `mma_tf32_source_with_block_tile`）を実際に NVRTC コンパイル・起動
    // して実機 A/B 計測するためのランナー型・レイアウト導出ヘルパーの
    // 再公開。`examples/gemm_mma_tf32_block_tile_bench.rs`（診断専用 A/B
    // ランナー）専用。`CompiledMmaF16BlockTileKernel`/
    // `RenderedMmaF16BlockTileKernel`/`render_mma_f16_block_tile`（#840）と
    // 同じ「非公開モジュールへの薄い診断用ラッパー」方針。本番経路
    // （`gemm_mma_tf32.rs::CudaMmaTf32Gemm`）はこの再公開・型に一切依存
    // しない（`MMA_TF32_BM`/`MMA_TF32_BN`/`MMA_TF32_STAGES` 等の本番定数は
    // 本イシューで無変更。`CudaMmaTf32Gemm` 自体が #839 で不採用〈凍結〉
    // 判断済み）。
    pub use kernels_mma_tf32::{
        CompiledMmaTf32BlockTileKernel, MmaTf32BlockTileLayout, RenderedMmaTf32BlockTileKernel,
        render_mma_tf32_block_tile,
    };

    // derive_mma_tf32_block_tile_layout は非公開関数（`kernels_mma_tf32.rs`
    // 内部のレイアウト導出ロジックの単一の真実源）だが、`examples/
    // gemm_mma_tf32_block_tile_bench.rs` は候補表定義・opt-in 予算比較・
    // 除外ログ出力に導出結果（`MmaTf32BlockTileLayout`）を必要とするため、
    // 薄いラッパー関数として再公開する（`mma_f16_block_tile_layout`
    // （#840）と同型）。
    pub fn mma_tf32_block_tile_layout(
        bm: u32,
        bn: u32,
        bk: u32,
        stages: u32,
        warp_tiles_m: u32,
        warp_tiles_n: u32,
    ) -> Result<MmaTf32BlockTileLayout, crate::error::CudaError> {
        kernels_mma_tf32::derive_mma_tf32_block_tile_layout(
            bm,
            bn,
            bk,
            stages,
            warp_tiles_m,
            warp_tiles_n,
        )
    }

    // イシュー #841: `examples/gemm_mma_tf32_block_tile_bench.rs` の比較
    // 基準行（現行本番構成）が `threads`/`smem_bytes`/`needs_dynamic_smem`
    // をハードコードしたリテラルではなく、候補行と同じ「単一の真実源」
    // （`derive_mma_tf32_block_tile_layout`）経由で取得できるようにする
    // ための薄いラッパー（`mma_f16_block_tile_layout_production`（#840）と
    // 同型）。`MMA_TF32_STAGES`・パディング定数（`MMA_TF32_A_PAD`/`_B_PAD`）
    // が将来変更された際にベンチ CSV・`docs/perf/*.md` 転記値が自動追従
    // するようにする。
    pub fn mma_tf32_block_tile_layout_production()
    -> Result<MmaTf32BlockTileLayout, crate::error::CudaError> {
        kernels_mma_tf32::derive_mma_tf32_block_tile_layout(
            kernels_mma_tf32::MMA_TF32_BM,
            kernels_mma_tf32::MMA_TF32_BN,
            kernels_mma_tf32::MMA_TF32_BK,
            kernels_mma_tf32::MMA_TF32_STAGES,
            kernels_mma_tf32::MMA_TF32_WARP_TILES_M,
            kernels_mma_tf32::MMA_TF32_WARP_TILES_N,
        )
    }

    /// `mma_tf32`（TF32 `mma.sync` 経路）カーネルのブロックタイル形状
    /// `(block_m, block_n)`。`examples/mma_tf32_ptx_dump.rs` の occupancy
    /// 概算専用（`mma_f16_block_tile` と同じ「非公開モジュールへの薄い
    /// 診断用ラッパー」方針）。
    pub fn mma_tf32_block_tile() -> (u32, u32) {
        (kernels_mma_tf32::MMA_TF32_BM, kernels_mma_tf32::MMA_TF32_BN)
    }

    /// `wmma_tf32`（WMMA(TF32) opt）カーネルのブロックタイル形状
    /// `(block_m, block_n)`。`examples/gemm_profile_target.rs` の
    /// occupancy 概算専用。
    pub fn wmma_tf32_opt_block_tile() -> (u32, u32) {
        (
            kernels_wmma_opt::WMMA_TF32_OPT_BLOCK_M,
            kernels_wmma_opt::WMMA_TF32_OPT_BLOCK_N,
        )
    }

    /// `mma_f16`（`mma.sync` f16 パイプライン）カーネルのブロックタイル
    /// 形状 `(block_m, block_n)`。`examples/gemm_profile_target.rs` の
    /// occupancy 概算専用。
    pub fn mma_f16_block_tile() -> (u32, u32) {
        (kernels_mma::MMA_BM, kernels_mma::MMA_BN)
    }

    /// tiled f32（本番既定 f32 経路 `TILED_F32`。イシュー #1030／#1034 の
    /// occupancy 診断対象）カーネルのブロックタイル形状
    /// `(block_m, block_n)`。`examples/gemm_profile_target.rs` の
    /// `Path::TiledF32`／`Path::TiledF32Swizzle` occupancy 概算専用
    /// （`wmma_tf32_opt_block_tile`・`mma_f16_block_tile` と同じ理由）。
    ///
    /// 実際に起動する `launch_tiled_f32` のブロックタイル一辺
    /// `crate::kernels::TILED_F32_BM`／`TILED_F32_BN`（64。`gemm.rs` の
    /// `tiled_f32_launch_config` 参照）を返す。`crate::kernels::TILE`（32）を使うと
    /// `actual_blocks`／`blocks_per_sm` の occupancy 見積りが実カーネルの 4 倍過大になり、
    /// ncu 実測との突合が成立しない。
    pub fn tiled_f32_block_tile() -> (u32, u32) {
        (crate::kernels::TILED_F32_BM, crate::kernels::TILED_F32_BN)
    }

    /// イシュー #499: L2 再利用のためのタイル→SM 割り当てスウィズルの
    /// グルーピング幅動的選択（`swizzle::select_swizzle_group_width`）を
    /// `mma_f16` のブロックタイル（`MMA_BM`/`MMA_BN`）に対して適用した
    /// 結果を返す。`swizzle` は非公開 `mod`（`lib.rs` の `mod swizzle;`）
    /// のため、crate 外部（`examples/gemm_mma_swizzle_bench.rs`）から
    /// 到達するにはこの diagnostics 経由の薄いラッパーが必要
    /// （`mma_f16_block_tile`・`wmma_tf32_opt_block_tile` と同じ理由・
    /// 同じ feature ゲート方針）。`gemm_mma::CudaMmaGemm::new`（本番既定
    /// コンストラクタ。イシュー #782 でサイズ条件付き適用機構を結線済み）
    /// がこの式を直接呼ぶ（`gemm_mma.rs::CudaMmaGemm::new` ドキュメンテー
    /// ションコメント参照。サイズ条件付き適用は `swizzle::
    /// should_apply_swizzle` が別途判定する）。本関数自体は A/B 計測
    /// （`examples/gemm_mma_swizzle_bench.rs`）専用の診断用ラッパーで
    /// あり続ける（本番経路とは独立に固定候補 `{8,16}` を個別計測する
    /// 用途のため）。
    pub fn mma_swizzle_group_width(num_sms: u32) -> u32 {
        swizzle::select_swizzle_group_width(num_sms, kernels_mma::MMA_BM, kernels_mma::MMA_BN)
    }

    /// イシュー #741: [`mma_swizzle_group_width`] の TF32 opt-staged 版。
    /// `swizzle::select_swizzle_group_width` を TF32 opt-staged の
    /// ブロックタイル（`WMMA_TF32_STAGED_BLOCK_M`/`_N`。64×64）に対して
    /// 適用する。`mma_f16` のブロックタイル（64×128）と異なるため専用
    /// ラッパーが必要（`swizzle.rs` 本体は無変更。#740 とのコンフリクト
    /// 回避）。`examples/gemm_wmma_tf32_swizzle_bench.rs` から到達する。
    pub fn wmma_tf32_staged_swizzle_group_width(num_sms: u32) -> u32 {
        swizzle::select_swizzle_group_width(
            num_sms,
            kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_M,
            kernels_wmma_opt::WMMA_TF32_STAGED_BLOCK_N,
        )
    }

    /// イシュー #1034: [`mma_swizzle_group_width`] の tiled f32（本番既定
    /// f32 経路 `TILED_F32`）版。`swizzle::select_swizzle_group_width` を
    /// tiled f32 のブロックタイル（`kernels::TILED_F32_BM` x
    /// `kernels::TILED_F32_BN`。64×64）に対して適用する（`mma_f16`・
    /// TF32 opt-staged と異なるブロックタイルのため専用ラッパーが必要。
    /// `swizzle.rs` 本体は無変更）。`examples/
    /// gemm_tiled_f32_swizzle_bench.rs`・
    /// `gemm.rs::CudaGemm::new_with_tiled_f32_swizzle`（`internal-
    /// diagnostics` feature 限定・診断用 opt-in 入口。本番既定コンスト
    /// ラクタ `CudaGemm::new` はこの経路を呼ばない）を呼ぶ側から到達する。
    ///
    /// 単位是正（イシュー #1139）: #1032（PR #1072）のレジスタブロッキ
    /// ング導入で `TILED_F32` のブロックタイルは `TILE`（32。旧素朴カー
    /// ネル基準）から `TILED_F32_BM`/`BN`（64）へ変わった。本関数は旧
    /// `TILE` を渡しており [`tiled_f32_block_tile`] と単位が食い違って
    /// いた（GB10・SM 数 48 では `select_swizzle_group_width` の最小候補
    /// が 32 幅・64 幅いずれでも g8 で一致するため実測結果自体への影響
    /// はないが、単一真実源を揃える是正）。
    pub fn tiled_f32_swizzle_group_width(num_sms: u32) -> u32 {
        swizzle::select_swizzle_group_width(
            num_sms,
            crate::kernels::TILED_F32_BM,
            crate::kernels::TILED_F32_BN,
        )
    }

    /// `kernels::tiled_f32_source_with_swizzle`（非公開 `mod kernels` 配下）の crate 外部
    /// （`examples/gemm_tiled_f32_swizzle_bench.rs` 等の診断用バイナリ）からの到達用再公開。
    /// `kernels` は本番カーネルソースの内部表現のため非公開のままとし、本モジュール経由を
    /// 唯一の公開境界とする（`wmma_tf32_f32_staged_source_with_swizzle` の再公開と同じ方針）。
    pub use crate::kernels::tiled_f32_source_with_swizzle;

    // イシュー #856: `examples/wmma_tf32_staged_ptx_dump.rs`
    // （TF32 opt-staged base／swizzle 変種のレジスタ・スピル差分を
    // 実機 `ptxas -v` で観測する診断バイナリ。`mma_ptx_dump.rs` と同型）
    // からの到達用再公開。`kernels_wmma_opt` は非公開 `mod` のため、本
    // モジュール経由でないと crate 外部（example）へ到達できない
    // （`mma_f16_source`/`mma_f16_source_with_swizzle` と同じ「非公開
    // モジュールへの薄い診断用ラッパー」方針）。本番経路（`gemm.rs::
    // CudaGemm::new`）はこの再公開に依存せず `kernels_wmma_opt` を直接
    // `use` し続ける。
    pub use kernels_wmma_opt::{
        wmma_tf32_f32_staged_source, wmma_tf32_f32_staged_source_with_swizzle,
    };

    /// プロセス内 LRU カーネルモジュールキャッシュ（イシュー #511・C-4。
    /// `crate::module_cache`。非公開 `mod` のため crate 外部から直接
    /// 到達できない）のヒット件数。`crate::module_cache::
    /// KernelModuleCache::global` の初期化自体が失敗した場合（不正な
    /// `RUST_AI_CUDA_MODULE_CACHE_CAPACITY`）は `None` を返す。
    ///
    /// `tests/specialized_mma_parity.rs`（`#[ignore]` 実機テスト）が
    /// 「同一形状・同一 `CompiledDims` での 2 回目以降の
    /// `SpecializedMmaKernelHandle::compile` が NVRTC 再コンパイルを
    /// 回避してプロセス内 LRU をヒットする」ことを検証するための観測点
    /// （`wmma_tf32_opt_block_tile` 等と同じ「非公開モジュールへの薄い
    /// 診断用ラッパー」方針。`internal-diagnostics` feature〈既定 off〉
    /// でのみコンパイルされる）。
    pub fn module_cache_hit_count() -> Option<u64> {
        crate::module_cache::KernelModuleCache::global()
            .ok()
            .map(|cache| cache.hit_count())
    }

    /// プロセス内 LRU カーネルモジュールキャッシュのミス件数。
    /// [`module_cache_hit_count`] と同じ理由・同じ feature ゲート方針。
    pub fn module_cache_miss_count() -> Option<u64> {
        crate::module_cache::KernelModuleCache::global()
            .ok()
            .map(|cache| cache.miss_count())
    }

    /// 現スレッドの GEMM 起動診断カウンタ（イシュー #2109。`gemm.rs` の
    /// `GemmLaunchDiagCounters`）を `[driver_call_scopes, h2d_calls,
    /// h2d_bytes, pool_allocs, kernel_launches, d2h_calls, d2h_bytes,
    /// stream_syncs]` の順で返す。crate 外の実機ハーネスが「1 回の
    /// `run_tiled_f32` が踏む driver 境界の回数」を読むための入口で、
    /// 内部型を公開面へ出さないため配列で返す。`kernel_launches` は常駐 A 経路
    /// （`launch_tiled_f32_resident`／`_nt`）の起動も含む（#4621）。`internal-diagnostics`
    /// 限定（既定ビルドの公開 API 面は変わらない）。
    pub fn gemm_launch_counters_snapshot() -> [u64; 8] {
        let c = crate::gemm::gemm_launch_diag_snapshot();
        [
            c.driver_call_scopes,
            c.h2d_calls,
            c.h2d_bytes,
            c.pool_allocs,
            c.kernel_launches,
            c.d2h_calls,
            c.d2h_bytes,
            c.stream_syncs,
        ]
    }

    /// [`gemm_launch_counters_snapshot`] の対象カウンタを 0 へ戻す。
    pub fn reset_gemm_launch_counters() {
        crate::gemm::gemm_launch_diag_reset();
    }
}
