//! Metal バックエンド。
//!
//! Metal バインディング経路は `wgpu` ではなく `objc2-metal` 直接呼び出しを採用する
//! （TASK-1.8d、#41）。PoC-v2-4 実測（Apple M4 Max）で、同一アルゴリズム（tiled GEMM）
//! 比較において `objc2-metal` 直接実装が `wgpu`（境界検査無効化後）より約 2.3 倍高速
//! （size=4096: 2.123 TFLOPS 対 0.920 TFLOPS）であり、かつ `simdgroup_matrix`（8×8
//! ハードウェア行列演算命令）は WGSL に相当命令が存在せず `wgpu` 経由では原理的に
//! 到達不可能なことを確認済み（Metal 直接はさらに約 1.5 倍、3.134 TFLOPS）。
//! `wgpu` は 124 パッケージロックの大規模依存 + `pollster` を要するのに対し、
//! `objc2` 系は許容依存 3 crate（`.claude/rules/deps-policy.md`）で `unsafe` を
//! FFI 境界に局所化できる。判断根拠・実測値の全体は
//! `docs/spec/03-poc/poc-v2-4-metal-gemm/README.md`「経路選定の比較判断」節（正本）と
//! `docs/backend-metal-wgpu-decision.md`（実装リポ側の要約。REQ-8 境界検査規約との
//! 関係も記載）を参照。「約 2.3 倍」は naga の自動境界検査を無効化した後の wgpu 値との
//! 比較であり、WGSL 側の手動境界チェック自体は維持された状態での計測である
//! （境界検査省略の正当化に用いない。REQ-8）。
//!
//! `tensor-core` の演算グラフノードを MSL カーネル（simdgroup 系命令を含む）へ変換して実行する。
//! バックエンド切替は feature フラグなしの cfg ベース（PoC-v2-5 実証構成。REQ-2）とし、
//! `objc2` / `objc2-foundation` / `objc2-metal` は `cfg(target_os = "macos")` で分離する
//! （非 macOS 環境のビルドに影響を与えない。`.claude/rules/deps-policy.md`）。
//!
//! `backend-cpu` との数値一致は統一複合判定「相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満」で
//! 検証する。丸め方針（FMA 契約）は Metal `simdgroup_multiply_accumulate` の既定 FMA 契約を
//! CPU 参照実装（`f32::mul_add`）と揃える（PoC-v2-5 の K=4096 ストレスケースで実測確認済み。
//! `.claude/rules/coding-rust.md`）。カーネルの手動境界検査は最適化を理由に省略しない（REQ-8）。
//! FFI 境界の `unsafe`（objc2 系）は必要最小限に留め理由コメントを付す
//! （`.claude/rules/security.md`）。
//!
//! TASK-1.8a（#38）でデバイス・コマンドキュー・バッファ管理の基盤（`context::MetalContext`・
//! `buffer::MetalBuffer`・`error::MetalError`）を実装済み。TASK-1.8b（#39）で MSL 実行時
//! コンパイル・パイプライン構築（`pipeline`）・naive GEMM ディスパッチ経路（`gemm::MetalGemm`）
//! を追加した。TASK-1.8c（#40）で tiled・simdgroup カーネル（`gemm::GemmVariant`・
//! `gemm::MetalGemm::dispatch_variant`）と 8 の倍数パディングユーティリティ（[`pad`]）を
//! 追加し、`shaders/gemm.metal` の naive/tiled/simdgroup 3 段すべてを実装済みにした
//! （spec 根拠: `docs/spec/05-tasks.md` TASK-1.1・TASK-1.8）。
//!
//! 非 macOS 環境ではモジュールごとコンパイル対象外になる（feature フラグなしの cfg ベース。
//! PoC-v2-5 実証構成・REQ-2）。[`pad`] のみ `objc2` 系 FFI に触れない純粋関数群のため
//! `cfg(target_os = "macos")` を付けず、Linux（CI・本実装環境）でも単体テストが回る。
//!
//! TASK-1.9a（#44）で `device` モジュール（`device::MetalDeviceProvider`）を追加した。
//! `fandhe_ai_tensor_core::device::DeviceProvider` の Metal 実装であり、CPU／CUDA 実装
//! （`backend-cpu::CpuDeviceProvider`／`backend-cuda::device::CudaDeviceProvider`）と
//! 同一 trait で列挙・選択できることを macOS 実機上のテストで検証する。`Device::Metal`
//! 自体が `cfg(target_os = "macos")` 限定のため、本モジュールもクレート全体でこの cfg を
//! 付す（非 macOS 環境のビルドに影響を与えない）。
//!
//! TASK-1.8f（#188）で動的タイル選択（[`tile`]）を追加した。`gemm_simdgroup`（1 threadgroup =
//! 1 simdgroup = C の 8×8 タイル 1 つ）はタイルサイズの自由度がなく、MLX steel カーネル方式
//! （BM/BN/BK/WM/WN のパラメータ化＋行列サイズ別動的選択）の性能差の核心に対応できないため、
//! `shaders/gemm.metal` に MSL function constant でパラメータ化した `gemm_simdgroup_tiled` を追加し、
//! `gemm::GemmVariant::SimdgroupTiled`／`gemm::MetalGemm::dispatch_auto` から利用する。
//! [`tile`] 自体は `objc2` 系 FFI に触れない純粋関数群のため他モジュールと異なり
//! `cfg(target_os = "macos")` を付けない（[`pad`] と同じ設計判断。Linux でも単体テストが回る）。
//!
//! TASK-1.9b（#45）で `memory` モジュール（`memory::MetalMemory`）を追加した。
//! `fandhe_ai_tensor_core::buffer::MemoryOps` の Metal 実装であり、新規 `unsafe` を追加せず
//! 既存の `buffer::MetalBuffer`（`new_with_data`／`new_zeroed`／`read_to_vec`）を
//! そのまま再利用する。`StorageModeShared`（UMA）のため CUDA のような明示同期は
//! 不要（`memory.rs` モジュールコメント参照）。
//!
//! TASK-11.2b（#68）で GEMM 自動経路選択入口
//! （`gemm::MetalGemm::dispatch_backend_auto`）を追加した。
//! `fandhe_ai_tensor_core::dispatch::select_gemm_kernel`（#67 が設計した決定的規則。
//! `docs/dispatch-rules-design.md`）が返す経路に従い、`simdgroup_matrix`
//! （`gemm::MetalGemm::dispatch_auto` 経由）／tiled／naive を呼び分ける。
//! 判定材料となる `MTLDevice::supportsFamily(MTLGPUFamily::Apple7)` は
//! `context::MetalContext::new` 時に 1 回評価しキャッシュする
//! （`context::MetalContext::caps`）。既存の `gemm::MetalGemm::dispatch`
//! （naive）／`gemm::MetalGemm::dispatch_variant`（経路直接指定）は
//! テスト・証跡用途（#70）にそのまま温存する（`docs/dispatch-rules-design.md`
//! §5.4）。
//!
//! TASK-1.9c（#46）で `ops` モジュール（`ops::MetalBackendOps`）を追加した。
//! `fandhe_ai_tensor_core::backend_ops::BackendOps` の Metal 実装であり、`gemm` は
//! `gemm::MetalGemm::dispatch_auto`（実装済みの動的タイル選択）へ委譲する。
//! elementwise・reduction は GPU カーネル未実装のため
//! `fandhe_ai_tensor_core::device::BackendError::Unsupported` を返す
//! （out-of-scope-tracking.md 対象）。`device` モジュールと同じく
//! `cfg(target_os = "macos")` 限定。
//!
//! TASK-8.3b（#156）で REQ-8「Metal f16 対 PyTorch MPS f16」の実測対象と
//! なる f16 GEMM カーネル（`shaders/gemm.metal` の `gemm_simdgroup_f16`。
//! A/B は `simdgroup_half8x8`、アキュムレータは `simdgroup_float8x8`
//! （f32 累算。イシュー #380 の実機検証で half 統一から変更）。カーネル
//! 冒頭コメントに精度契約の判断根拠を記載）と、その明示ディスパッチ入口
//! （`gemm::MetalGemm::dispatch_f16_unverified`）を追加した。既存の
//! `gemm::MetalGemm::dispatch_auto`／`dispatch_backend_auto`（f32 専用の
//! 自動経路選択）はそのまま変更していない（f16 の自動ディスパッチ統合は
//! 本 TASK のスコープ外。イシュー #798 で `gemm::MetalGemm::dispatch_f16_auto_unverified`
//! として実現した。`docs/dispatch-rules-design.md` 参照）。f16 専用の
//! Metal バッファ型 `half_buffer::MetalHalfBuffer` を新設し、既存
//! `buffer::MetalBuffer`（f32 専用）のシグネチャには一切手を入れていない。
//!
//! イシュー #541（D-7a）で occupancy 目標算出の基盤を追加した:
//! `device::probe_gpu_core_count`（IOKit `AGXAccelerator` 実測。
//! `device` モジュールと同じく `cfg(target_os = "macos")` 限定）・
//! `device::MetalOccupancyInfo`・[`tile::OccupancyParams`]
//! （`tile::actual_groups`／`tile::is_underoccupied` と合わせ `objc2` 系
//! FFI に触れない純粋関数群）。
//!
//! イシュー #542（D-7b）で [`tile::select_with_occupancy`] を実装した。
//! `context::MetalContext::new` が `MetalOccupancyInfo::probe` を 1 回
//! だけ実行して `Option<tile::OccupancyParams>` へ写像・キャッシュする
//! （`context::MetalContext::occupancy_params`）。**ただし
//! `gemm::MetalGemm::dispatch_auto`（本番ディスパッチ経路）は現時点では
//! `tile::select`（形状のみ）を呼ぶ**: `ideal_groups` の係数（MFA 経験式
//! 由来の暫定値）は M4 Max 実機での `select()` 比・性能非劣化確認
//! （`docs/perf/metal-gemm-occupancy-select.md` §5）が未完了のため、
//! `select_with_occupancy` への切替は当該実測完了後に別 PR で行う
//! （codex-review P1・PR #684）。GPU コア数取得不能時のフォールバック
//! 挙動（`occupancy_params` が `None` になり `select_with_occupancy` が
//! 形状のみの判定へ fail-safe する）自体は実装・テスト済み。
//!
//! `dispatch_f16_unverified`／`dispatch_f16_prepared_unverified` は関数名に
//! `_unverified` を付け `#[doc(hidden)]` としている（PR #346 codex-review
//! P1-2 指摘）。REQ-2 複合判定を満たすことはイシュー #380 で Metal 実機
//! （M4 Max・macOS 26.6）実測により確認済みだが、非タイル `gemm_simdgroup_f16`
//! 自体は production 自動経路（`dispatch_auto`／`dispatch_backend_auto`）へ
//! 統合しない方針（イシュー #798 の後方互換方針）のため `_unverified`
//! suffix・`#[doc(hidden)]` は当面維持する。タイル化 f16 カーネル
//! （`gemm_simdgroup_tiled_f16`）は #798 で `gemm::MetalGemm::dispatch_f16_auto_unverified`
//! から動的タイル選択付きで自動経路へ統合済み（明示 `cfg` 指定用の
//! `dispatch_f16_tiled_unverified`／`dispatch_f16_tiled_prepared_unverified`
//! 自体は引き続き `_unverified` suffix・`#[doc(hidden)]` を維持）。詳細は
//! `gemm::MetalGemm::dispatch_f16_unverified`・
//! `gemm::MetalGemm::dispatch_f16_auto_unverified` のドキュメントコメントを
//! 参照）。
//!
//! イシュー #604 で融合 RMSNorm 順伝播カーネル（`rmsnorm::MetalRmsNorm`）と
//! online softmax カーネル（`softmax::MetalSoftmax`）を MSL で追加した。
//! CUDA 側 G-6（#592）と同一アルゴリズム契約（1 パス／2 パス経路・
//! persistent threadgroup・FMA 契約統一）を採るが、`MetalContext::
//! dispatch_sync` が動的 threadgroup memory 設定 API を経由しないため
//! 1 パス経路はコンパイル時固定長の `threadgroup` 配列を使う（`row_kernel`
//! モジュール冒頭コメント参照）。両カーネル・`row_kernel` の経路選択・
//! canonical 融合プラン照合の cfg 非依存部分は `row_kernel` に集約し、
//! `ops::MetalBackendOps::run_fused` からルーティングする。softmax の
//! CUDA 直接 parity 相手（#594・G-7）は本イシュー時点で未実装のため、
//! 両バックエンドとも CPU 参照実装（REQ-2 統一複合判定）に対する数値一致を
//! 経由した推移的な担保に留まる（`softmax.rs`／`tests/softmax_parity.rs`
//! ドキュメンテーションコメント参照）。
//!
//! イシュー #605（Phase G・G-14）で elementwise 5 演算
//! （`elementwise::MetalElementwise`。CUDA 側 #599 の対応版）を追加し、
//! `ops::MetalBackendOps::gemm_bias_act` を GEMM epilogue 実融合カーネル
//! （`gemm::MetalGemm::run_tiled_bias_act_f32`・`shaders/gemm.metal::
//! gemm_tiled_bias_act`）でオーバーライドした。既存 `gemm_naive`／
//! `gemm_tiled`／`gemm_simdgroup`／`gemm_simdgroup_tiled`／
//! `gemm_simdgroup_f16` カーネルには一切触れておらず、GEMM 単体の性能・
//! 数値契約は構造的に非後退（新規カーネルの追加のみ）。
//!
//! イシュー #796 で f16 タイル化カーネル本体（`shaders/gemm.metal::
//! gemm_simdgroup_tiled_f16`。BM/BN/BK/WM/WN・協調ロード・direct-load
//! 分岐・f32 アキュムレータ・2 段エピローグ）を追加し、イシュー #797 で
//! 協調ロードの 8 要素（128bit）ベクトル化・エピローグの barrier 粒度統合
//! （8x8 タイル毎 → サブタイル全体単位へ集約）を行った。
//! 既存 `gemm_simdgroup_f16`（1 threadgroup = 1 simdgroup = C の 8x8
//! タイル 1 つの非タイル化構造）が対 PyTorch MPS f16 で大きく劣後する
//! 主因（親イシュー #787）への対応で、f32 版 `gemm_simdgroup_tiled`
//! （TASK-1.8f・#188）の構造を half 入力対応で移植した。明示 `TileConfig`
//! 指定の単体ディスパッチ入口（`gemm::MetalGemm::dispatch_f16_tiled_unverified`・
//! `gemm::MetalGemm::dispatch_f16_tiled_prepared_unverified`）を追加した
//! （`_unverified` suffix・`#[doc(hidden)]` の判断根拠は
//! `gemm::MetalGemm::dispatch_f16_unverified` と同一）。協調ロードの
//! float4 ベクトル化・エピローグの barrier 粒度最適化は #797、実機
//! 再計測・ベースライン更新は #799 のスコープとする。
//!
//! イシュー #798 で動的タイル選択の自動入口
//! （`gemm::MetalGemm::dispatch_f16_auto_unverified`）を追加し、`gemm_simdgroup_tiled_f16`
//! を `tile::select(m, n, k)` による f32 版 `dispatch_auto` と同型のタイル
//! 構成選択で使う経路を用意した。`GemmVariant` enum へは
//! f16 を統合しない（`dispatch_variant` が `&[f32]` に閉じる既存設計判断を
//! 維持。`gemm::MetalGemm::pipeline_simdgroup_f16` フィールドコメント参照）。
//! 非タイル `gemm_simdgroup_f16`・`dispatch_f16_unverified` 系入口は
//! 削除・置換せず、計測・回帰基線として存置する後方互換方針を採った
//! （`gemm::MetalGemm::dispatch_f16_auto_unverified` ドキュメンテーションコメント
//! 参照）。数値一致回帰は `tests/gemm_f16_auto_parity.rs`（Metal 実機依存・
//! `#[ignore]`）で REQ-2 統一複合判定を検証する契約だが、本 PR 時点で実機
//! 実行は未完了（#799 のスコープ）。**PR #819 codex-review P1 指摘対応**として、
//! 精度未検証カーネルを検証済み production 入口へ結線しない既存の安全境界
//! に従い、`gemm::MetalGemm::dispatch_f16_auto_unverified` 自体も
//! `_unverified` suffix・`#[doc(hidden)]` とし、`ops::MetalBackendOps` や
//! `dispatch_backend_auto`（真の production 自動経路）へは統合していない
//! （#799 の実機検証完了後、別イシューで統合可否を判断する）。`tensor-core`
//! 決定表（`select_gemm_kernel`）・`dispatch_backend_auto` の f16 拡張は
//! 本イシューのスコープ外のまま残す。**#1705 で `crate::typed_f16`
//! （`TypedOps<f16>::gemm`）から `dispatch_f16_auto_unverified` への
//! 内部結線のみ追加した——`Tensor<f16>` という型でのみ到達する経路であり、
//! `ops::MetalBackendOps`（f32 `BackendOps::gemm`）・
//! `dispatch_backend_auto`（真の production 自動経路）からは引き続き
//! 不到達のまま。`_unverified` suffix・`#[doc(hidden)]` は #1651 の
//! 承認事項（§7-4）が未承認のため維持する。**
//!
//! イシュー #930 で `context_cache` モジュールを追加し、`ops::MetalBackendOps`
//! が演算メソッド呼び出しごとに都度構築していた `MetalContext`／
//! `MetalGemm`／`MetalElementwise`／`MetalRmsNorm`／`MetalSoftmax` を
//! プロセス内キャッシュへ常駐化した（診断 #927 が特定した約 5 ms・N 非依存の
//! 固定オーバーヘッドの解消。CUDA 側 #929 と同型設計）。`gemm::MetalGemm`
//! の tile パイプラインキャッシュ（`tiled_cache`／`tiled_f16_cache`）は
//! `Arc` 経由の複数スレッド共有に対応するため `RefCell` から `Mutex` へ
//! 変更した。カーネルソース・ディスパッチロジック・許容誤差・境界検査は
//! 一切変更していない。
//!
//! イシュー #1040（親 #1029。兄弟 #1037: タイル構成のテーブル駆動選択が
//! 本イシューの公開型をキーとして利用する）で [`layout`] モジュールを
//! 追加した。学習ループの VJP（`crates/autodiff/src/grad.rs` の
//! `Op::LinearResident` 分岐）が `transpose2d` で作る転置 view を、
//! 従来の `Tensor::contiguous()`（ホスト側転置コピー）を経由せず
//! `gemm::MetalGemm::dispatch_strided_bias_act_prepared` へそのまま渡す
//! ための分類・collapse ヘルパ（`layout::classify_2d`／
//! `layout::collapse_leading_dims`）を提供する。`pad`／`tile` と同じ
//! 設計判断で `objc2` 系 FFI に触れないため `cfg(target_os = "macos")`
//! を付けず、Linux（本実装環境・CI）でも単体テストが回る。
//! `gemm_tiled_bias_act`（イシュー #605）を `GemmStrides`（lda/ldb/
//! trans_a/trans_b）で拡張し、既存 `dispatch_bias_act_prepared` は
//! NN（`lda=k`・`ldb=n`）で新関数へ委譲する後方互換構成を採った
//! （既存カーネル・許容誤差・境界検査は変更しない）。`ops::
//! MetalBackendOps::gemm_resident_lhs`／`gemm_resident_rhs` は
//! `layout::classify_2d` が `Some` を返す入力（転置 view を含む）を
//! ホスト側コピーなしで GPU へ渡し、`None`（stride 0 ブロードキャスト等の
//! 非対応形状）の場合のみ従来の `contiguous()` へフォールバックする。
//! `gemm_simdgroup_tiled` 系への転置ロード導入（MSL コンパイル確認が
//! Mac 必須）は本イシューでは行わず #1037 へ引き継ぐ（詳細は
//! `docs/backend-metal-transpose-collapse-design.md`）。
//!
//! イシュー #1017（親 #1015・設計 #1016・`docs/backend-metal-command-
//! batching-design.md`）で `MetalContext` にコマンドバッファ共有バッチ
//! （`context::MetalContext::encode`／`context::MetalContext::synchronize`）を
//! 追加した。既存の
//! `context::MetalContext::dispatch_sync`（`encode` + 即時
//! `synchronize` の薄いラッパーへ変更。シグネチャ・戻り値の意味は不変）
//! を経由する既存呼び出し元（`gemm.rs`／`elementwise.rs`／`rmsnorm.rs`／
//! `softmax.rs`）は無変更のまま後方互換を保つ。`sgd.rs::MetalSgd::run`
//! のみ `encode` へ直接切り替え、`ops::MetalBackendOps::
//! sgd_step_device_tracked`（`tensor-core::BackendOps` の非破壊拡張）
//! から [`fandhe_ai_tensor_core::DispatchFailureCell`] を encode と
//! 同一ロック区間で登録することで、`DeviceParamStore::step` の毎ステップ
//! 呼び出しが個別のコマンドバッファ生成・`waitUntilCompleted` を支払わず
//! 済むようにした（診断: `docs/perf/device-resident-update-bench.md`。
//! ホスト実体化（`memory.rs::download_inner`／`zero_fill`）が唯一の
//! 同期点となる）。`batch_state` モジュールが cfg 非依存の純粋ロジック
//! （ラベル記録・自動 flush 上限・失敗伝播）を担う。イシュー #2070:
//! `adam.rs::MetalAdam::run` も `sgd.rs::MetalSgd::run` と同じく
//! `encode` 直結・`ops::MetalBackendOps::adam_step_device_tracked` で
//! `DispatchFailureCell` を同一ロック区間で登録する。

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
// `context_cache` のコア判定ロジック（ヒット判定・ビルド・poison 変換）の
// 切り出し（イシュー #930 codex-review 対応）。`pad`／`tile`／`row_kernel`
// と同じ設計判断で `objc2` 系 FFI に触れないため `cfg(target_os = "macos")`
// を付けず、Linux CI でも汎用キャッシュ契約（ヒットの clone・ビルド失敗の
// 非キャッシュ・poison 時 fail-closed）を検証できるようにしてある。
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
// E6 タイルクラス分割（`tile::TileClassMode`。イシュー #1327・PR #1388で
// opt-in 機構を追加・bit 一致を自己検証済み）の N=1024/2048/4096 純カー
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
// `tile::CANDIDATES[9]`（64×64・`bk=32`。イシュー #1329・PR #1391 で
// 追加。K ループ 1 反復あたりの `threadgroup_barrier` 往復を半減させる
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
// #1331・PR #1393 で追加。threadgroup タイル拡張によるタイル再利用率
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
// `pad`／`tile` と同じ設計判断: `objc2` 系 FFI に触れないため
// `cfg(target_os = "macos")` を付けず Linux でも単体テストが回る。
// ただし `pad`／`tile` と異なり `row_kernel` は経路選択・occupancy 定数・
// 起動検証エラー・canonical FusionPlan 照合などバックエンド内部実装の
// 密度が高いため、`pub`（クレート外部から `fandhe_ai_backend_metal::row_kernel::*`
// として到達可能）にはせず `pub(crate)` を維持する（codex-review P1
// 指摘・PR #714）。実際の呼び出し元（`ops.rs`／`rmsnorm.rs`／
// `softmax.rs`）は macOS 限定のため、Linux 単体ビルド（`cargo build`／
// `cargo clippy` の非テストパス）では `row_kernel` の各項目が
// 「クレート内から到達不能」と判定され dead_code lint が誤検知する。
// これは `pub` へ広げず、`row_kernel.rs` モジュール冒頭の
// `#![cfg_attr(not(target_os = "macos"), allow(dead_code))]`
// （対象を non-macOS ビルドに限定した allow）で個別に抑制する。
//
// 例外: `row_kernel::SOFTMAX_NEG_FLT_MAX`（テスト専用の数値特性ロック値。
// 本番経路〈`ops.rs`／`softmax.rs`〉からは参照されない）は上記の
// `cfg_attr` では救えない（macOS ビルドでも `#[cfg(test)] mod tests` の
// 外からは到達不能なため dead_code になる）。この 1 項目のみ
// `#[cfg(test)]` を個別付与している（macOS/aarch64 ローカル clippy 実測。
// PR「fix(backend): macOS/aarch64 ローカル clippy エラーを解消」）。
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
// イシュー #3612: Mac mini の Metal で常駐チェーン（train・infer）の 1 step の時間を区間別に測る record-only 診断。
// `synchronize_with_gpu_timestamps`（既定ビルドで `pub(crate)`）と同期カウンタへ到達するため兄弟モジュールとして置く
// （`infer_fixed_cost_diag_tests` と同型。lib 本体は変えない）。
#[cfg(all(test, target_os = "macos"))]
mod resident_chain_breakdown_diag_tests_3612;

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
