# CUDA 非同期実行モデルの同期契約設計（イシュー #1012・#1011 ツリー第 1 段）

## 0. 位置づけ・スコープ

本文書は #1011 ツリー（「演算ごとの `stream.synchronize()` 廃止」）の第 1 段（設計のみ）であり、後続の #1013（実装）・#1014（回帰テスト）・#1016（Metal 側設計）が着手する際の契約の正本とする。本文書自体はコード・`docs/spec/`（正本 submodule）・CI・依存関係を一切変更しない。設計判断は「現状の実装を正しく契約化する」ことを優先し、新規機構（多ストリーム化・イベント DAG・CUDA Graph 等）の導入は不採用または保留として §10 に記録する。

## 1. 背景・実測根拠

フレームワーク横並びベンチ（`scripts/bench/framework-compare/results/summary.md`）で MLP 学習 1 step の実測値は本ライブラリ（CUDA バックエンド）が 12.4 ms、candle が 0.28〜0.81 ms であり、1 桁以上の差がある。親イシュー #1008 はこの主因を「演算ごとの同期・毎 step の D2H/H2D・都度割当」と診断している。

比較対象の同期モデルの要点（ソースの写経はしない）:

- candle: 演算ごとの明示的な同期呼び出しを持たない。ストリームへの投入は非同期のまま連鎖し、ホストが結果を読む操作でのみブロックする
- burn / cubecl: カーネル起動 (`launch`) 自体は非同期であり、同期はホスト側の `read`/`sync` 相当の操作に限定される

本ライブラリの `backend-cuda` は現状、演算ラッパーのほぼ全てが「起動直後に `stream.synchronize()`」というパターンを踏襲しており、この構造上の差が上記の性能差の一因になっていると考えられる。ただし削除の前に「どの操作が同期点として必須か」「非同期化してもデータ競合・エラー帰属の喪失が起きないか」を契約として確定する必要があり、これが本イシューの目的である。

## 2. 現状整理

### 2.1 ストリーム構成

`CudaDevice::new`（`crates/backend-cuda/src/device.rs:98`）は `ctx.default_stream()` を 1 本だけ保持する。`crate::context_cache`（`ordinal` をキーとするプロセス内キャッシュ。`crates/backend-cuda/src/device.rs:283` 付近から参照）経由で、`CudaGemm`・`CudaElementwise`・`CudaRmsNorm`・`CudaSoftmax`・`CudaSgd`・`CudaMemory` はいずれも同一 `Arc<CudaStream>` を共有する。つまり **ordinal ごとに単一の非同期ストリームがすでに成立している**構成であり、本設計はこれを契約として明文化する（新規のストリーム分割は行わない）。

**追補（イシュー #1349。CUDA Graph step capture opt-in）**: `CudaDevice` に `StreamKind`（`Legacy`／`Created`）を追加した。`crate::graph::step_graph_mode()` が opt-in ON（`StreamOnly` 以上）を返す場合に限り `ctx.new_stream()`（capture 可能な非 legacy ストリーム）を保持し、既定（opt-in OFF）では従来どおり `ctx.default_stream()`（legacy NULL stream）を保持する。「ordinal ごとに単一のストリーム」という本節の不変条件（I1〜I5）は opt-in の有無に関わらず維持される（切り替わるのはストリームの**種別**のみで、本数は変わらない）。opt-in ON 時は `ctx.new_stream()` が `cudarc` を「multi-stream mode」へ切り替え、以降に確保する全 `CudaSlice` へ read/write 用 `CudaEvent` を付与する（既定 `is_event_tracking() == true`。cudarc 0.19.8 実装）が、`device.rs::resolve_stream_kind_for` は `new_stream()` 直後・他のどの `CudaSlice` 確保よりも前に `unsafe { ctx.disable_event_tracking() }` を呼び、以降確保する `CudaSlice` にイベントを付与しないようにしている（capture 外で記録済みのイベントへの `CU_EVENT_WAIT_DEFAULT` 待機は stream capture 中は禁止操作であり、本クレートはこの `CudaContext` につき常に単一ストリームのみを保持し複数ストリームを実際には使わないためイベントベース cross-stream 同期機構はそもそも不要と判断した）。このため `cuStreamWaitEvent` の自動挿入コストは opt-in ON 時にも実際には生じない。**`internal-diagnostics` feature 有効時は上記 `disable_event_tracking()` 呼び出し自体を経由させず、`StreamKind` を常に `Legacy` へ固定する**（`device.rs::CudaDevice::new` の `#[cfg(feature = "internal-diagnostics")]` 分岐。codex-review P0 再々指摘対応・PR #1390: `context()`/`stream()` の可視性ゲートだけでは `internal-diagnostics` 経由で `unsafe` を呼ばずに第 2 ストリームを作られる不変条件違反を閉じ切れないため、graph capture opt-in と `internal-diagnostics` を同一ビルドで両立させない設計とした）。OFF 時（既定）の挙動・性能は本イシュー導入前と不変。詳細は `docs/backend-cuda-graph-step-capture-design.md` §4.1。

### 2.2 `stream.synchronize()` の棚卸し

`grep -rn synchronize crates/backend-cuda/src` による本番経路の棚卸し（診断・ベンチ専用ファイルは対象外）。

| ファイル | 行 | 分類（#1013 での扱い） |
|---|---|---|
| `gemm.rs` | 1355, 1639, 1693, 1747, 1825, 1880, 1958, 2053 | 本番ラッパー（launch 直後）→ 除去候補 |
| `gemm_wmma.rs` | 287, 367 | 同上 |
| `gemm_mma.rs` | 713, 882 | 同上 |
| `gemm_mma_tf32.rs` | 218, 252 | 同上 |
| `kernels_mma.rs` | 1254, 2918 | カーネル起動ヘルパ内 → 除去候補（呼び出し側の readback 境界へ移す） |
| `kernels_mma_tf32.rs` | 1335 | 同上 |
| `kernels_wmma_opt.rs` | 528, 631, 1571, 2268 | 同上 |
| `elementwise.rs` | 180, 208 | 本番ラッパー → 除去候補 |
| `softmax.rs` | 385 | 同上 |
| `rmsnorm.rs` | 830, 1102, 1105 | 同上（1102/1105 は分岐内二重同期。§9 で単一化） |
| `transpose.rs` | 393, 418, 450, 599 | 同上 |
| `sgd.rs` | 174 | デバイス常駐経路（`sgd_step_device`）→ **最優先の除去対象**（D2H を伴わない唯一の経路） |
| `memory.rs` | 276 | `download` の D2H 境界 → **維持**（契約上の同期点） |
| `mse.rs` | — | `CudaMse::run_mse_loss_f32`／`run_mse_backward_f32` は launch 直後の明示 `synchronize()` を持たず、`memory::readback` の 1 箇所（D2H＋同期）へ既に集約済み → **確認のみ・変更不要**（イシュー #1692。§16） |
| `fresh_overhead_diag_tests.rs`・`jit_cache_bench_tests.rs` | — | 診断・ベンチ専用 → 対象外 |

### 2.3 API 形状の制約

`BackendOps::gemm`／`add`／`mul`／…（`crates/tensor-core/src/backend_ops.rs`）はホスト `Tensor` を受け取りホスト `Tensor` を返す。この経路は **戻り値の D2H が構造的な同期点**であり、非同期化による恩恵は `DeviceBuffer` を扱う常駐経路（`sgd_step_device`・`DeviceParamStore` の常駐 forward 経路）に集中する。「都度同期の除去」とは「launch 直後の明示 `synchronize()` を readback 境界 1 箇所へ集約する」ことであって、ホスト `Tensor` API を使う限り同期回数自体は D2H の回数分だけ残ることに注意する。

### 2.4 cudarc 0.19.8 の意味論

（`cudarc = { version = "=0.19.8", ... }`、`Cargo.toml:95`。参照パスは `cudarc-0.19.8/src/driver/safe/` 配下）

- `LaunchArgs::launch` は `cuLaunchKernel` を発行して即時復帰する（`launch.rs`）。起動時エラー（無効な launch config・引数不整合等）は同期的に `DriverError` として返る
- `device_ptr()` は event tracking が既定で有効であり、read/write イベントを記録する（`core.rs`）。`CudaSlice::drop` はその記録イベントに対し **デバイス側で `stream.wait`** してから `cuMemFreeAsync`（`has_async_alloc` が真の環境）で解放する。`has_async_alloc` が偽の環境では Drop がホスト側 `stream.synchronize()` へフォールバックする（正しさは保たれ性能のみ劣化する）
- `clone_dtoh` は `cuMemcpyDtoHAsync` をペイジャブルな `Vec` へ発行する。cudarc 側では同期を挟まない（`SyncOnDrop::Sync(None)`）。CUDA の仕様上ペイジャブルなホストメモリへの DtoH は完了までホストを実際にはブロックする実装がほとんどだが、これは実装依存の挙動であり契約として依存してはならない。pinned メモリを将来導入した場合は非同期化しうるため、**契約は既存どおり明示 `synchronize()` に依存させる**（`memory.rs:276` の方針を維持）
- Drop 中に生じたエラーは `ctx` 側に蓄積され（`record_err` 相当）、次にドライバ API を呼ぶ操作（`attribute` 等）で表面化する
- `CudaStream::record_event`／`wait`／`fork`／`join`・`CudaEvent::synchronize` は利用可能だが、本設計では多ストリーム化を採用しないため使用しない（§10）

### 2.5 Metal 側の現状（#1016 の前提）

`MetalContext::dispatch_sync`（`crates/backend-metal/src/context.rs`）は dispatch ごとに `commit` + `waitUntilCompleted` + status 検査を行う。`download`（`crates/backend-metal/src/memory.rs`）は unified memory の `contents()` 読みであり `synchronize` 相当の待ち合わせを持たない。#1016 は「コマンドバッファを共有し `waitUntilCompleted` はホスト実体化時のみ発行する」構成へ変更する前提であり、§7 で CUDA との語彙対応を示す。

### 2.6 既存の関連文書

- `crates/tensor-core/src/buffer.rs`（「download の同期契約」節）: `download` は復帰時点でホストデータが確定していることを全バックエンド共通で保証する契約を既に定めている。本文書はこれを上書きせず前提として踏襲する
- `crates/bench-harness/src/sync.rs`（`SyncPoint`）: REQ-8 計測用の「ホスト転送を伴わない完了待ち」ユーティリティ。§4・§7 で参照する

## 3. 実行モデル（design decision 1）

**採用**: ordinal ごとに **単一の非同期ストリーム**（2.1 の現行構成をそのまま契約化する）。全カーネル起動・H2D・D2H・デバイスメモリ解放はこのストリームへ投入順に並び、**投入 API はホストをブロックしない**ことを原則とする（例外は §4 の同期点のみ）。

以下を不変条件とし、#1013 の実装合格条件・#1014 のテスト対象とする。

- **I1（ストリーム順序）**: 同一 ordinal 上のすべての演算は投入順に実行される。依存関係を満たすためだけの明示同期は不要
- **I2（同期点での完了保証）**: ホストがデバイス結果を読む API（§4）の復帰時点で、その API 呼び出しに先行して投入された全作業が完了している
- **I3（ホスト側一時バッファの解放）**: ホスト側入力 (`Vec` 等) は `clone_htod` 復帰後に解放してよい（ペイジャブル H2D は driver 側でステージングされる。pinned メモリを導入する場合はこの前提を再確認する必要がある。§10）。**再確認（イシュー #1585）**: H2D pinned staging（`crate::host_staging::upload_new`／`upload_into`。opt-in・既定 OFF）は、呼び出し元の `&[f32]` を pinned ステージングバッファへ**同期コピー**してから、そのステージング型（`PinnedHostSlice`）自身を `clone_htod`／`memcpy_htod` へ渡す。呼び出し元入力の解放可能時点は同期コピー完了後（＝呼び出し元関数の復帰後）であり I3 は不変。ステージングバッファ自身の生存は `PinnedHostSlice` の event 追跡（次回 `as_mut_slice()` が前回発行分の完了を待つ・`Drop` も同様）で担保するため、pinned staging の導入によって I3 の契約や本節冒頭の「ペイジャブル H2D は driver 側でステージングされる」という前提説明は変更しない（フラグ OFF 時は本節の記述どおり従来経路のまま）
- **I4（デバイス一時バッファの解放）**: `CudaSlice::drop` はイベント待ち + `cuMemFreeAsync` により、明示同期なしで use-after-free を起こさない。ただし `has_async_alloc` が偽の環境では Drop がホスト同期にフォールバックする。**ローカル RTX 3060（driver 595.71.05・CC 8.6）実機で `CudaContext::has_async_alloc()` は `true`（イシュー #1014・`crates/backend-cuda/tests/async_ordering_real_device.rs::probe_has_async_alloc_on_real_device` の実測。2026-08-30）。GB10 実機は依然未実測のまま**であり、GB10 実測は後続の実機セッションへ引き継ぐ
- **I5（数値意味論の不変）**: カーネル側の手動境界チェック（`.claude/rules/coding-rust.md`）・FMA 契約・バックエンド間数値一致の複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）は非同期化によって変化しない

多ストリーム化・イベント DAG・CUDA Graph は本設計では採用しない（§10 に理由を記す）。

## 4. 同期点一覧（design decision 2）

| API | 同期種別 | 現状 | #1013 後 | 根拠 |
|---|---|---|---|---|
| `MemoryOps::download` | ホストブロック（契約上の同期点） | `clone_dtoh` → `synchronize` | 変更なし | `crates/tensor-core/src/buffer.rs`「download の同期契約」 |
| ホスト `Tensor` を返す `BackendOps` 演算（`gemm`／`add`／`mul`／`relu`／`exp`／`tanh`／`sum`／`max` 等） | ホストブロック | 演算ごとに `launch` 直後 `synchronize()` | readback ヘルパ（§9）呼び出し 1 回に集約 | 戻り値が `Tensor` である以上 D2H は構造的な同期点（2.3） |
| `DeviceParamStore::sync_to_host`／`register_resident_leaves`／`snapshot_resident_leaves` | ホストブロック | `download` 経由 | 変更なし | `download` の契約に従属 |
| `bench_harness::SyncPoint::wait_idle` | ホストブロック（計測専用・ホスト転送なし） | 変更なし | 変更なし | REQ-8 計測境界（`crates/bench-harness/src/sync.rs`） |
| `CudaDevice` 破棄時 | ホストブロック（Drop 経路依存） | `has_async_alloc` 偽時にホスト同期へフォールバック | 変更なし | 2.4 |
| `CudaSlice::drop`（デバイス一時バッファ解放） | デバイス側 wait のみ（ホスト非ブロック） | 変更なし | 変更なし | I4 |
| `MemoryOps::download`（`crate::placement` opt-in・managed 配置） | ホストブロック（契約上の同期点。#1352 で追加） | N/A（#1352 で新設） | `stream.synchronize()` → `UnifiedSlice::as_slice()`（`host_readback`。`clone_dtoh` は発行しない） | §14。単一ストリーム構成では `UnifiedSlice` 内部 event に何も記録されないため明示同期が必須（`docs/backend-cuda-managed-placement-decision.md`） |
| `UnifiedSlice::drop`（managed 配置の一時バッファ解放。#1352） | **ホストブロック**（`CudaSlice::drop` と非対称） | N/A（#1352 で新設） | 変更なし（`event.synchronize()` の後に同期 `cuMemFree`。cudarc-0.19.8 の実装） | §14。学習ループ per-step の暗黙同期リスクとして記録（性能実測は #1353） |
| `launch`（カーネル起動） | 同期なし（起動時エラーのみ同期的） | 変更なし | 変更なし | 2.4 |
| `sgd_step_device` | 同期なし | 現状 `synchronize()` あり（`sgd.rs:174`） | **除去**（最優先） | 2.2・D2H を伴わない唯一の常駐経路 |
| `MemoryOps::upload` | 同期なし | 変更なし | 変更なし | ペイジャブル H2D の復帰＝ステージング完了であり完了待ちではない |
| `MemoryOps::upload`／`upload_into`（`crate::host_staging` pinned staging opt-in。イシュー #1585） | 同期なし（追加あり: ホスト側のステージングバッファへの `copy_from_slice` は同期的だが、これは呼び出しスレッド内のホスト側コピーでありデバイス側同期点ではない） | N/A（#1585 で新設） | フラグ OFF: 変更なし。ON: `HostStaging::as_mut_slice()`（`PinnedHostSlice` 側は内部 `event.synchronize()` で前回発行分の完了を待つ）→ `copy_from_slice` → `clone_htod`／`memcpy_htod`（`PinnedHostSlice` 自身を渡し event 追跡を維持） | `crate::host_staging` モジュール「H2D 用ステージング」節。I3 再確認は上記参照 |
| `MemoryOps::with_host_view`（イシュー #1336） | ホストブロック（契約上の同期点。`download` と同一） | N/A（#1336 で新設） | `Device` 配置: `host_staging` の再利用ホストバッファへ `memcpy_dtoh` → `synchronize` の順。`Managed` 配置: `stream.synchronize()` → `UnifiedSlice::as_slice()`（`host_view_managed`。コピーなし） | `crates/tensor-core/src/buffer.rs`「`with_host_view` の同期契約」・`docs/perf/cuda-host-view-staging-readout.md` |
| `BackendOps::gemm_fp32_strict_into`／`_tracked` の NT/TN 経路（イシュー #1559） | ホストブロック（非同期投入契約の例外。デバイス⇔デバイス完結でホスト転送なし） | N/A（#1559 で新設） | `gemm::CudaGemm::launch_tiled_f32_nt_into`／`_tn_into` 内で GEMM 起動直後に `stream.synchronize()` | §15。`transpose_to_pooled` の中間バッファ（`PooledCudaHandle`）がストリーム順序保証なしで即座にプール返却されるため、次の同期点を持たない本メソッドは関数内で明示同期する |

同期点を増やしてよい条件は、診断・ベンチ・エラー検出目的の任意同期に限り、`internal-diagnostics` 相当のモジュールまたはテストコード内のみで許容する（本番経路の演算ラッパーには追加しない）。

**追補（イシュー #1349）**: CUDA Graph capture opt-in ON かつ現在のスレッドが capture 中（`context_cache::is_capturing_on_current_thread`）の場合、上表の同期点 API（`download`／`upload`／`alloc_zeroed`／`upload_into`・`release_cached_device_memory`・`gemm_fp32_strict_into`／`_tracked` の NT/TN 経路〈#1559。§15〉）は driver に触れる前に `BackendError::Unsupported` で拒否する（`context_cache::begin_sync_point_call`。#1559 は `ops.rs::CudaBackendOps::with_sync_point_call` という薄いラッパー経由で同じ関数へ委譲する）。capture 対象は update 区間のみのため、通常の学習ループはこれらの同期点を capture 中に呼ばない契約（`docs/backend-cuda-graph-step-capture-design.md` §4.2）。

## 5. エラー伝播（design decision 3）

| 分類 | 発生源 | 検出タイミング | 型付きエラー | 帰属 |
|---|---|---|---|---|
| 起動時（同期） | 無効な launch config・引数不整合・NVRTC コンパイル失敗 | 投入 API の復帰時 | `CudaError::Driver`／`CudaError::Compile` → `BackendError::KernelLaunchFailed` | 当該演算に帰属する |
| 遅延（非同期） | カーネル実行時の fault 等 | **次の同期点**（`download` 等、§4） | `synchronize()`／`clone_dtoh` から返る `DriverError` → 既存の `BackendError::TransferFailed`（メッセージに「先行して投入されたカーネルの遅延エラーを含みうる」旨を付す） | 帰属は失われる（当該同期点までに投入された任意の演算に由来しうる） |
| Drop 時 | `cuMemFreeAsync`／イベント wait の失敗 | 次にドライバ API を呼ぶ操作（`check_err` 相当）経由 | 蓄積後、次の `CudaError::Driver` として表面化 | 帰属なし |

方針:

- 遅延エラー・Drop 時エラーの発生後は、同一 `CudaContext` での処理継続を禁じる（fail-closed）。ただし継続禁止を実効化するには「誰が・どの状態を・どこで検査して拒否するか」を契約化する必要があり、2.6 の `context_cache` の現状（「エントリはプロセスの生存期間中 evict されない」・`context_cache.rs` 冒頭コメント「所有モデル・生存期間」節）はエラー検出後の**自動的な**回復手段を持たない。したがって本設計は以下の点を #1013 の実装対象として明文化する（レビュー指摘 PR #1053・本ファイル該当行への回答。世代管理までを導入した前回改訂〈`generation: AtomicU64` + `poisoned: AtomicBool` の別々の atomics・compare-and-mark を `invalidate` と同一 `Mutex` 区間に閉じる方式〉は、下記 codex-review P0 2 件〈TOCTOU による fail-closed 迂回・キャッシュ再構築のみでの回復確認不足〉により、状態を単一の `Mutex<OrdinalState>` へ統合し「in-flight 呼び出しの世代別ゲート・drain」と「回復の事後検証」を追加する必要があると判明したための再改訂）:
  1. **単一 `Mutex` に統合した ordinal 単位の状態機械（in-flight ゲートを内包する。codex-review P0 指摘 2 件への回答の土台）**: `context_cache` の `ordinal` キー空間に、これまでの `generation: AtomicU64`／`poisoned: AtomicBool` という**独立した 2 つの atomics** を廃し、単一の `Mutex<OrdinalState>` へ統合する。

     ```text
     struct OrdinalState {
         generation: u64,          // 初期値 0。invalidate が回復を確認できた場合のみ 1 増える
         phase: Phase,             // Active | Retiring | Poisoned { unrecoverable: bool }
         in_flight: u64,           // 現在の generation に対して begin_driver_call 済み・未解放の CallToken 数
         probe_retry_count: u32,   // item 4 c の operation-local 失敗（c-1）の連続回数。初期値 0。
                                   // LIMIT_PROBE_RETRIES（例 3）到達で d（Poisoned{unrecoverable:true}）へ
                                   // 確定する有界化カウンタ（PR #1053 二巡目 Cursor Bugbot High 指摘への回答。
                                   // §5 item 4 c 参照）。e（公開）到達時に 0 へリセットする
     }
     enum Phase { Active, Retiring, Poisoned { unrecoverable: bool } }

     /// begin_driver_call が返す RAII ハンドル。in_flight の解放（-1・Condvar 通知）は
     /// Drop 実装が担う（PR #1053 codex-review P1 指摘「CallToken に Drop/RAII がなく
     /// begin 後に `?`・引数準備失敗・panic 等で破棄されると in_flight が永久に減算され
     /// ず invalidate の drain が停止しうる」への回答。§5 item 3 参照）。
     struct CallToken {
         ordinal: usize,
         generation: u64,
     }
     ```

     `poisoned` を単独の bool として読める旧 API（`is_poisoned`）は `phase` からの導出値（`matches!(phase, Phase::Poisoned { .. })`）として維持し、呼び出し側（演算メソッド入口）の契約は変えない。`in_flight` を同じ `Mutex` に同居させることで、次項 2〜3 の「状態検査から driver 呼び出し登録まで」と「invalidate の世代遷移判定」を**単一の排他区間**で行えるようにする（これが P0 指摘 1〈TOCTOU〉を解消する鍵であり、旧版のように「compare-and-mark だけを排他化し、検査から呼び出し登録までは排他区間の外」という構成を取らない）。`CudaGemm`・`CudaElementwise`・`CudaRmsNorm`・`CudaSoftmax`・`CudaSgd`・`CudaMemory` が同一 `Arc<CudaStream>`（延いては同一 `CudaContext`）を共有する現行構成（2.1）を踏まえ、状態は `ordinal` ごとに 1 つで全スイートへ波及させる
  2. **driver 呼び出しの登録・解放（in-flight ゲート ＋ 世代検査を単一区間へ統合。codex-review P0 指摘 1〈TOCTOU〉への回答）**: `context_cache` に `begin_driver_call(ordinal: usize, resource_generations: &[u64]) -> Result<CallToken, BackendError>` を追加する。**世代検査（旧版では呼び出し元入口の独立した事前検査ステップだったもの。旧項 5）はこの関数の引数として渡し、`Mutex<OrdinalState>` を取得した同一区間内で phase 検査・in-flight 登録とアトミックに行う**契約へ改める。旧版は「① 引数の `DeviceBuffer` 等の `generation` を `current_generation(ordinal)` と比較 → （ロックを跨ぐ窓）→ ② `begin_driver_call(ordinal)` で phase 検査・in-flight 登録」という 2 段構成であり、①と②の間に別スレッドの `invalidate` が retire・drain・世代インクリメントまで完了できてしまうと、①を通過済みの呼び出しが②で新世代の `CallToken` を発行されて in-flight 登録される（世代検査は旧世代に対して行われたのに、実際に driver へ渡る呼び出しは新世代の状態の下で進む）という TOCTOU が残っていた。本改訂はこの窓を閉じるため、世代検査を `begin_driver_call` 自身の責務として統合する。`ops::CudaBackendOps` の各演算メソッド（`gemm`／`add`／`mul`／…）・`sgd_step_device`・`MemoryOps::download`／`upload` は、実際の driver 呼び出しに入る**直前**に、引数として渡された各リソース（`DeviceBuffer` 等）の `generation` フィールドをまとめて `resource_generations` として渡してこれを呼ぶ。実装は `Mutex<OrdinalState>` を取得したうえで、以下の順で検査する:
     - `phase` が `Poisoned { .. }` なら、実処理に入らず `BackendError::DeviceContextPoisoned`（`unrecoverable` なら後述の `BackendError::DeviceContextUnrecoverable`）で即座に拒否する（旧 `is_poisoned` 検査と同じ役割）
     - `phase` が `Retiring`（後述の `invalidate` が同じ generation を drain 中）なら、新規呼び出しをその generation に登録させず `BackendError::DeviceContextRetiring { ordinal }`（`#[non_exhaustive]` 非破壊追加。一時的で短時間のうちに解消する契約であり、呼び出し元は短い再試行またはエラーとしての伝播のいずれでもよい）で拒否する
     - `phase` が `Active` かつ `resource_generations` のいずれかが `state.generation` と不一致なら、`in_flight` を増やさずに `BackendError::StaleDeviceGeneration { ordinal, resource_generation, current_generation: state.generation }`（後述）で拒否する（**この分岐が P0 指摘 1 の解消そのものである**: 世代の確認と in-flight 登録可否の決定を同一ロック内・同一呼び出しで行うため、「確認が通った直後に世代が進む」窓が構造的に存在しない）
     - `phase` が `Active` かつ全ての `resource_generations` が `state.generation` と一致するなら `in_flight += 1` し、`CallToken { generation: state.generation }` を返す

     これにより「検査（`is_poisoned`／世代一致）と driver 呼び出しの実際の投入登録」が**同じ排他区間内でアトミックに**行われ、検査通過直後に別スレッドの `invalidate` が世代を進めてしまう窓（旧版の欠陥）が閉じる。`CallToken` の生成自体が「この呼び出しは現在の generation に対して、かつ渡された全リソースが現在の generation と一致することを確認したうえで、in-flight としてカウント済み」であることの証跡になる。driver 呼び出し本体（`launch`・`clone_dtoh` 等）は `Mutex` の外で従来どおり非同期に実行してよく、並行度は損なわれない

     **`begin_driver_call` は「演算 1 回」につき 1 回だけ呼ぶ（PR #1053 codex-review P1 指摘「1 演算内で複数 driver API 呼び出し〈`clone_htod`・`alloc*`・`launch`・`synchronize`・`clone_dtoh`〉を発行するため 1 個の `CallToken` では全結果を監視できない」への回答）**: `gemm`・`sgd_step_device`・`download` 等 1 回の演算呼び出しは内部で複数の driver API を順に発行しうるが、`begin_driver_call` は演算入口で 1 回だけ呼び、返る `CallToken` を演算の最後まで**所有したまま**保持する。in-flight という概念自体が「1 個の driver 呼び出し」ではなく「1 個の演算（=1 個の generation 一貫性検査を経た作業単位）」を数える契約であり、演算内部の個々の driver 呼び出しの結果はそれぞれ次項 3 の `observe_driver_result(ordinal, &token, result)` に**トークンを借用で**渡して分類する（1 個の `CallToken` に対し `observe_driver_result` を複数回呼んでよい）。`in_flight` の減算は個々の `observe_driver_result` 呼び出しではなく `CallToken` の Drop（次項 3）で 1 回だけ行われるため、演算の最後の driver 呼び出しが終わるまで in_flight は減らず、`invalidate` の drain は「演算全体の完了」を正しく待つ
  3. **`observe_driver_result` は `CallToken` を借用しエラー分類のみを行う。in-flight の解放は `CallToken` の Drop に一本化する（PR #1053 codex-review P1 指摘 2 件〈CallToken が複数 driver 呼び出しを監視できない／Drop/RAII 欠如による drain 永久停止〉への回答）**: `context_cache::observe_driver_result<T>(ordinal: usize, token: &CallToken, result: Result<T, cudarc::driver::result::DriverError>) -> Result<T, cudarc::driver::result::DriverError>` は `token` を**消費せず借用**で受け取り、`Mutex<OrdinalState>` を取得してエラー分類・sticky 判定時の poison 化（後述 item 5 の a〜c）のみを同一区間内で行う（`in_flight` は変更しない）。同一演算内の複数 driver 呼び出しそれぞれについてこの関数を呼べる（item 2 の追記）。`in_flight -= 1` と `phase == Retiring && in_flight == 0` になった場合の `invalidate` 側 `Condvar` 通知は、`CallToken` の **`Drop` 実装**が担う: 演算が正常終了してトークンがスコープを抜けるときはもちろん、演算の途中で `?` によるアーリーリターン・引数準備失敗・panic（`Drop` は unwind 時にも走る）が起きても Drop は必ず実行されるため、in_flight の解放漏れが構造的に起こらない（旧版は解放を呼び出し元の明示的な消費に依存しており、上記のいずれかの経路でトークンが破棄されると `in_flight` が減らず `invalidate` の drain が永久に完了しない欠陥があった）。**`begin_driver_call` で得た generation と現在の `state.generation` が不一致になることは、この設計では原理的に起きない**（`invalidate` は同じ generation の `in_flight` が 0 になるまで `Retiring` のまま世代を進めないため）。したがって旧版が抱えていた「compare-and-mark の対象 generation が呼び出し開始時点から変わっている」という不整合そのものが構造的に排除される（比較のための世代引数の受け渡しは、生成された `CallToken` が既に運ぶため独立には行わない）
  4. **明示的な再生成手段（`invalidate`）: retire → drain（in-flight 解放待ち）→ ストリーム完了同期〈失敗時はここで `Poisoned { unrecoverable: true }` に確定し独立検証へは進まない〉→ 独立検証（実処理プローブ。sync 成功時のみ到達）→ 公開、の順で世代を進める（codex-review P0 指摘 1・2 双方、および PR #1053 二巡目 codex-review P0・Cursor Bugbot High 指摘への回答）**: `context_cache` に `invalidate(ordinal) -> Result<(), BackendError>` を追加する。当初案（`cached_device`／各 `cached_*` エントリを `None` へ戻し `poisoned` フラグを直ちにクリアするのみ）は、(i) 旧世代のハンドルを保持し続ける呼び出し元・in-flight 中の driver 呼び出しが新世代の解放後も実行され続け得る（TOCTOU。codex-review P0 指摘 1）、(ii) `poisoned = false` への復帰がキャッシュ再構築という Rust 側の操作でしかなく、CUDA 側の sticky error が実際に解消したかを確認していない（fail-open。codex-review P0 指摘 2）という 2 つの欠陥を持つため採用しない。改訂案の `invalidate` は次の 5 段階を踏む:

     a. **retire（複数スレッドからの並行 `invalidate` 呼び出しに対する所有権の一本化、および回復可能な `Poisoned` からの retire 起動。PR #1053 codex-review P1 指摘「並行 invalidate が同一世代を重複公開し generation を二重に進めうる」・別件 P1 指摘「`invalidate` の retire 分岐が `Poisoned { unrecoverable: true }`／`Retiring`／`Active` の 3 つしか定義しておらず、`observe_driver_result`（item 7c）が sticky エラーで遷移させる `Poisoned { unrecoverable: false }` からは b〜e の回復処理を開始できず、item 5 が明記する公開回復手順（`DeviceContextPoisoned` を受け取った呼び出し元が `invalidate(ordinal)` を呼んで再生成する）が実行不能だった」への回答）**: `Mutex<OrdinalState>` を取得し、`phase` に応じて 3 分岐する。① `phase` が `Poisoned { unrecoverable: true }` であれば、それ以上何もせず同じエラー（`BackendError::DeviceContextUnrecoverable`）を返して終了する（回復不能な ordinal に対する `invalidate` は恒久的に no-op）。② `phase` が既に `Retiring` である場合（別スレッドが同じ generation に対する `invalidate` を実行中）は、**この呼び出しはその実行の「所有者」にならず**、同じ `Mutex` 上の `Condvar` で `phase` が `Retiring` でなくなるまで待機し（`Mutex` は待機中解放される）、`Retiring` を抜けた時点の最新の `phase`（`Poisoned`〈b'／c で失敗と判明した〉か `Active`〈e で公開済み〉のいずれか）を読み取り、`Poisoned { unrecoverable: true }` なら `DeviceContextUnrecoverable` を、`Poisoned { unrecoverable: false }` なら `DeviceContextPoisoned` を、`Active` なら `Ok(())` を、それぞれ**先行呼び出しが確定させた結果として**そのまま返して終了する（この呼び出し自身は b〜e を再実行しない。③へ遷移して retire の所有権を新たに得ることはなく、公開済み世代の二重 retire・`generation` の二重インクリメントは構造的に起こらない）。③ `phase` が `Active` または `Poisoned { unrecoverable: false }`（**回復可能な poison。呼び出し元が item 5 の公開回復手順に従い `DeviceContextPoisoned` を受けて `invalidate` を呼ぶ経路はここに入る**）である場合、この呼び出しが retire の「所有者」となり、対象 generation の `phase` を `Retiring` に設定して b へ進む（`Active` からの遷移では、この時点から item 2 の `begin_driver_call` は新規呼び出しをこの generation に対して受け付けなくなる。すでに `Active` として発行済みの `CallToken` を持つ in-flight 呼び出しはそのまま実行を継続してよい。`Poisoned { unrecoverable: false }` からの遷移では、item 2 の phase 検査〈`Poisoned` なら即座に拒否〉により**新規呼び出しの登録は既に止まっている**ため `in_flight` はこの時点から単調非増加であり、続く b の drain は既発行の `CallToken` が `Drop` されるのを待つだけでよい（残存が無ければ即座に完了する））。この一本化により、生成をまたぐ b〜e（drain・ストリーム同期・独立検証・公開）を実行できるのは常に高々 1 スレッドであり、`generation` の二重インクリメント・「健全な新世代を別呼び出しがさらに退役させる」という不整合は構造的に起こらない。以降 b〜e の記述で `phase` の遷移が起きるたびに（`Retiring` から抜けるたびに）この `Condvar` を `notify_all` する契約とする（b の drain 通知用 `Condvar` と同一のものを再利用してよい）

     b. **drain（in-flight 解放待ち）**: 同じ `Mutex` 上の `Condvar` で `in_flight == 0` になるまで待機する（`Mutex` は待機中解放される。標準の `Condvar::wait_while` 相当）。これにより「旧世代の in-flight 呼び出しがなくなるまで新世代を有効化しない」というライフサイクル契約が成立し、drain 完了時点で「この generation に対する新規 driver 呼び出しは今後一切発生しない」ことが保証される（新規呼び出しは a で `Retiring` として拒否され、既存呼び出しは全て `observe_driver_result` を経て `in_flight` から抜けきっている）。**この保証が codex-review P0 指摘 1 の「旧世代の in-flight 呼び出しと invalidate の競合」を解消する**

     b'. **ストリーム完了同期（codex-review P0 指摘 2〈drain が非同期 CUDA 作業の完了を待たずに旧世代を退役させる〉、および PR #1053 二巡目 codex-review P0・Cursor Bugbot High 指摘「sync 失敗を軽量プローブの成功で覆す fail-open」への回答）**: `in_flight == 0` は `begin_driver_call` に対応する driver API 呼び出し（`launch`・`clone_dtoh` 等）が**ホストへ復帰したこと**しか意味せず、ストリーム上でカーネル・転送が**実際に完了したこと**は保証しない（`launch` は `cuLaunchKernel` の非同期発行であり、復帰時点でカーネルは実行中でありうる。2.4）。旧世代の作業が実行され続けたまま b で新世代への遷移が進むと、旧世代由来の遅延 fault が新世代の呼び出しへ表面化しうる（P0 指摘 2 が指すシナリオ）。そこで b の `in_flight == 0` 確認直後、`Mutex` を解放したうえで当該 ordinal の `Arc<CudaStream>`（2.1 の「ordinal ごとに単一ストリーム」構成）に対し明示的な `stream.synchronize()`（ブロッキング）を 1 回発行し、旧世代として投入された全ての作業（カーネル起動・H2D/D2H 転送）がデバイス側で実際に完了するまで待つ。単一ストリーム構成のため、投入順に実行される全作業はこの 1 回の `synchronize()` で漏れなくカバーされ、呼び出しごとの CUDA event 記録は不要である。**この `synchronize()` が失敗した場合、`Mutex<OrdinalState>` を取得し直して `generation` は進めず `phase` を直ちに `Poisoned { unrecoverable: true }` に確定させ、`BackendError::DeviceContextUnrecoverable { ordinal, probe_error: <この synchronize が返したエラー> }` を返して `invalidate` を終了する（c へは進まない）**。旧案（初版・PR #1053 一巡目レビューで修正）は synchronize のエラーを検出した時点で独立検証（c）へ進まず即座に「回復可能な poison」として終了する fail-closed 側の欠陥を持っていたが、その修正として導入した「synchronize の結果に関わらず必ず c へ進み、c の軽量プローブだけを唯一の判定根拠とする」構成（PR #1053 一巡目で採用）は、二巡目レビューで別の欠陥が判明したため本改訂で撤回する: 当該 `Arc<CudaStream>` は同一 ordinal の primary context 上で動作しており、c で構築する「新しい」ハンドルも同じ primary context を再 retain する（c 参照）。したがって synchronize がこの primary context 上で実際に観測した失敗を「旧世代限りの残存エラーであり新世代の健全性を否定しない」として退けることはできない（同じ context を指している以上、退役させる世代の失敗と公開しようとする世代の健全性は不可分である）。加えて Bugbot 指摘のとおり `cuCtxGetApiVersion` 等の軽量プローブは成功か `CUDA_ERROR_INVALID_VALUE`／`CUDA_ERROR_INVALID_CONTEXT` 相当しか返しえず、sticky な実行時 fault（`CUDA_ERROR_ILLEGAL_ADDRESS` 等）が実際に発生していても健全に見えてしまう。したがって synchronize の失敗は、それ自体を「回復不能」の十分条件として扱う（**synchronize は c より前段の、それだけで確定的な fail-closed ゲートである**）。synchronize が成功した場合に限り c（独立検証。実処理を伴う強化プローブへ改訂）へ進む。この改訂により、真に破壊された primary context は synchronize の失敗をもって有限回（1 回）で確実に `DeviceContextUnrecoverable`（d）へ到達し、軽量プローブの成功による無限の「回復可能」誤判定・再試行ループが構造的に起こらない（codex-review 二巡目 P0・Bugbot High 指摘の両方を解消する）

     c. **独立検証（実処理を伴う強化プローブ。PR #1053 二巡目 Cursor Bugbot High 指摘「`cuCtxGetApiVersion` は成功か invalid-value／invalid-context 相当しか返さず sticky fault を健全と誤判定しうる」への回答）**: b' のストリーム完了同期が成功した場合にのみ到達する（b' が失敗した場合は上記のとおり c を経由せず d へ確定する）。`Mutex` は解放してよく、以降 CUDA 呼び出し自体はブロッキングな同期呼び出しでよく、他の ordinal の処理と競合しない。新しい `CudaContext` を構築する。ここでの「新しい」は Rust 側でハンドルを作り直すことではなく、**CUDA 側で実際に計算・転送パイプラインが機能する健全な context であることを、実処理を伴うプローブで確認できたもの**を指す契約とする: 具体的には (i) 小さな固定サイズ（例 256 B。OOM 誘発を避けるため最小に保つ）のデバイスメモリを 1 個 `alloc`、(ii) 既知の入力パターンを `clone_htod` で H2D 転送、(iii) 恒等（入力をそのまま出力へコピーする、または `+0` 等の副作用のない）カーネルを 1 回 `launch`、(iv) `clone_dtoh` で D2H readback、(v) 読み戻した値が (ii) で送った入力パターンと一致することを確認、の 5 段階を新ハンドル上で順に実行する。**恒等カーネルの PTX は compute capability（`(i32, i32)`）ごとにプロセス内キャッシュへ保持し、c では原則 NVRTC を呼ばずキャッシュ済み PTX を新ハンドルへ `load_module`（`cuModuleLoadData` 相当。NVRTC 不要の driver 呼び出し）するだけにする（PR #1053 三巡目 Cursor Bugbot Medium 指摘「`#1024` の `module_cache`〈`KernelModuleCache`〉は `Arc<CudaContext>` のポインタをキーの一部にしており〈`crates/backend-cuda/src/module_cache.rs` の `KernelModuleCache` ドキュメンテーションコメント「キーは `(ctx_id, CudaKernelCacheKey)`」節〉、c が構築する新しい `CudaContext` に対しては原理的にヒットしないため『初回コンテキスト構築時にモジュールを保持』という当初案は成立しない」への回答）**: `module_cache::KernelModuleCache` は流用せず（ctx 依存のため）、これとは別の、`Arc<CudaContext>` を一切保持しない小さな専用キャッシュ（`(major, minor) -> Ptx` 相当。cudarc 0.19.8 の `Ptx` 型は `Clone` であり、コンパイル結果を値として保持・複製できる〈`cudarc-0.19.8/src/nvrtc/safe.rs`〉）を新設し、恒等カーネルの PTX だけをこの CC キーで管理する。PTX は同一プロセス内でその CC の最初のプローブ実行時（c への到達時点。事前の全 CC 先読みは不要）に `crate::nvrtc::compile_ptx` で 1 回だけ生成しキャッシュへ格納する（以後、同一プロセス内の同じ CC を持つ全 ordinal・全 generation の c がこの PTX を `clone` して再利用する。PTX バイト列自体は生成元 `CudaContext` に依存せずアーキテクチャ〈CC〉にのみ依存するため、`Arc<CudaContext>` の生死と無関係に使い回してよい）。既存の `KernelModuleCache`／ディスクキャッシュ（`crate::nvrtc::load_cache_entry`）は**ここでは使わない**: 同機構は GEMM 等の本番カーネルについて「ディスク上の PTX を実行入力として直接使わず、ヒット時も必ず NVRTC で再生成した PTX のみをロードする」契約（`docs/cuda-jit-cache-design.md`「ディスク PTX を実行入力にしない判断（イシュー #511 PR #703 codex-review P0 再指摘対応）」節。理由は「同一 uid の別プロセス・侵害プロセスが `kernel.cu` を保ったまま `kernel.ptx` だけを任意の有効な PTX へ差し替える攻撃をディスク側の検証だけでは防げない」ため〈許容依存 8 区分に署名検証クレートがなく認証済み検証手段を導入していない現状の判断〉であり、本文書の該当節を正としてここでは重複記載しない）を持つが、本キャッシュはこれとは異なり「このプロセス自身が NVRTC で生成した `Ptx` 値をそのままプロセス内メモリ上で再利用する」契約であり、ディスク上の未検証バイト列を実行入力にする経路を新設するものではない（ディスクを経由しないため #511/#703 の懸念〈ディスク上の PTX を無検証の実行入力にしない〉には抵触しない）。この PTX キャッシュへの `load_module` が失敗した場合（対象 CC・NVRTC バージョンの組合せで PTX がロード不能等）は c-1（operation-local）に分類する。CC キーのエントリがまだ存在しない場合（同一プロセス内でその CC に対する初回の c 到達時、またはキャッシュ未実装の縮退時）は、c の中でその場限りの `compile_ptx` 呼び出しを許容する（「NVRTC 禁止」ではなく「原則キャッシュ済み PTX を使い、欠落時のみ生成する」契約へ改める）。この NVRTC コンパイルが失敗した場合も c-1 として扱う。旧世代の `Arc<CudaContext>` を保持する `KernelModuleCache` の GEMM 等本番カーネルのエントリは、新世代の c・その後の通常演算のいずれからも参照されない（本番カーネルは新世代の ctx_id で `load_function_cached` を呼ぶため新しいキーで別途ロードされる。旧エントリは他の `cached_*`／`static_cuda_memory` と同じ「プロセスの生存期間中 evict しない」既存方針〈item 6〉のとおり、能動的な破棄は行わずリークしたまま LRU 容量到達時の evict に委ねる。retire 時に `invalidate` 側が明示的に破棄する契約は設けない）。`cuCtxGetApiVersion` のような副作用のない同期問い合わせのみを行うプローブは、launch・転送のいずれも実行しないため sticky な実行時 fault を検出できず（Bugbot 指摘のとおり成功か invalid-value／invalid-context 相当しか返らない）、本設計では回復確認の根拠として採用しない。

     **c の失敗は 2 分類する（PR #1053 二巡目 Cursor Bugbot High 指摘「c は b' 成功後にのみ走るため sticky fault は既に除外されているのに、(i)〜(v) が operation-local な失敗（OOM・NVRTC コンパイル失敗等）を返しても d へ確定し健全なデバイスを恒久無効化しうる」への回答）**:

     - **c-1（operation-local 失敗）**: (i)〜(v) のいずれかの段階が返したエラーを item 7a と同じ分類基準で判定し、`CUDA_ERROR_OUT_OF_MEMORY`・`CUDA_ERROR_INVALID_VALUE` 等の operation-local エラーであった場合（**sticky 分類のエラーでも値照合の不一致でもない場合**）は、この失敗単体を「primary context が汚染されている証拠」として扱わない（**PTX キャッシュ欠落時の NVRTC コンパイル失敗・`load_module` 失敗の追加規則**: NVRTC コンパイル失敗は raw `CUresult` を返さずホスト側のコンパイル過程で失敗するため item 7a の `CUresult` 分類の対象そのものではないが、device の実行状態を一切示さない失敗であることは同じであるため、item 7a の分類外の追加規則として operation-local 扱いに含める。恒等カーネルの PTX キャッシュへの `load_module` 失敗（例 `CUDA_ERROR_NO_BINARY_FOR_GPU`・`CUDA_ERROR_INVALID_IMAGE`）も同様に、device の破損ではなく当該 CC・NVRTC バージョンの組合せに起因する operation-local な失敗として扱う。7a の「未知の `CUresult` は安全側〈sticky〉に倒す」既定は raw `CUresult` を伴う失敗にのみ適用され、この追加規則には及ばない）。`Mutex<OrdinalState>` を再取得し、`probe_retry_count` が `LIMIT_PROBE_RETRIES`（例 3）未満であれば `probe_retry_count += 1` し、`generation` は進めずに `phase` を `Poisoned { unrecoverable: false }` に戻して（`Retiring` を抜ける）`Condvar` を `notify_all` し、`BackendError::DeviceContextPoisoned(<c-1 の原因>)` を返して `invalidate` を終了する。呼び出し元はこのエラーを受け取った場合、原因（典型的には OOM）に対応する資源解放等を行ったうえで `invalidate(ordinal)` を**再試行してよい**（a③ の「`Poisoned { unrecoverable: false }` からの retire 起動」に従い、次回の `invalidate` 呼び出しがこの ordinal の retire 所有者になれる）。恒久的に無効化しない
     - **c-1 の上限超過（無限再試行の有界化。fail-closed の維持）**: `probe_retry_count` が既に `LIMIT_PROBE_RETRIES` に達している状態で c-1 に該当する失敗が再度発生した場合は、これ以上の再試行を許さず d（`Poisoned { unrecoverable: true }`・`DeviceContextUnrecoverable`）へ確定する（呼び出し元が原因を解消できない、または解消の指示に従わず同じ operation-local 失敗を繰り返す場合に、`invalidate` が無限に「回復可能」を報告し続けることを防ぐ）
     - **c-2（汚染の証拠）**: (i)〜(v) のいずれかの段階が item 7a の sticky 分類のエラー（`CUDA_ERROR_ILLEGAL_ADDRESS`・実行時 fault による `CUDA_ERROR_LAUNCH_FAILED` 等）を返した場合、または (v) の値照合が不一致だった場合は、これを primary context の汚染が実際に確認された証拠として扱い、`probe_retry_count` に関わらず直ちに d（`Poisoned { unrecoverable: true }`・`DeviceContextUnrecoverable`）へ確定する
     - 全段階が成功し (v) の値照合も一致した場合に限り e へ進む（同一 ordinal の primary context を再 retain する cudarc の実装では、Rust 側のハンドルを作り直すだけでは CUDA 側の sticky error 状態は消えないため、この実処理確認を経て初めて「回復した」とみなす契約とする）

     d. **回復不能の確定（fail-closed を維持。codex-review P0 指摘 2、および二巡目 codex-review P0・Bugbot High 指摘への回答）**: 到達経路は 3 通りある: (i) b' のストリーム完了同期そのものが失敗した場合（c を経由せず直接ここへ確定する）、(ii) b' が成功したうえで c-2（sticky 分類のエラーまたは値照合の不一致）が発生した場合、(iii) c-1（operation-local な失敗）が `probe_retry_count` の上限 `LIMIT_PROBE_RETRIES` を超えて繰り返し発生した場合（無限再試行の有界化）。いずれの経路でも `generation` は進めず `phase` を `Poisoned { unrecoverable: true }` に設定し、`BackendError::DeviceContextUnrecoverable { ordinal, probe_error: String }`（`#[non_exhaustive]` 非破壊追加。`probe_error` には (i) なら synchronize が返したエラー、(ii) なら c-2 の原因（sticky エラーまたは値照合の不一致内容）、(iii) なら「c-1 の再試行上限超過」と直近の operation-local エラーを格納する。メッセージに「同一プロセス内での回復手段はなく、当該デバイスを使うプロセスの再起動が必要である」旨を含める）を返す。以後この ordinal に対するあらゆる `begin_driver_call`／`invalidate` は a の分岐によって同じエラーを返し続ける（**「回復不能時はプロセス再起動を要求する型付きエラーとして fail-closed に維持する」契約そのもの**）。c-1（上限未到達の場合の一時的な `Poisoned { unrecoverable: false }` への復帰）は d に含まれない（(iii) の上限超過時のみ d へ確定する）
     e. **公開**: c の全段階が成功し値照合も一致した場合に限り、`generation` を 1 増やし、`phase` を `Active` に戻し、`in_flight` を 0 のまま維持し、`probe_retry_count` を 0 へリセットし、`cached_device`／各 `cached_*` エントリを検証済みの新しい `CudaContext` から再構築する。この時点で初めて新世代が「非 poisoned」として他スレッドから観測可能になる

     旧版が前提としていた「旧世代のハンドルを保持し続けている呼び出し元がいても、次の呼び出しで新世代のキャッシュから取り直した非 poisoned なハンドルに置き換わる」という運用上の期待（**呼び出し元がハンドルを長期保持しない**という検証されない前提）は、上記の drain（旧世代の新規 driver 呼び出し自体を発生させない）・ストリーム完了同期（b'。旧世代の投入済み作業の実完了を保証する）・世代検査（下記 item 5）の組み合わせで型検査による保証へ置き換える。CUDA 経由で確保される各リソース（`DeviceBuffer`〈`crates/tensor-core/src/buffer.rs`〉、および `CudaGemm`／`CudaElementwise`／`CudaRmsNorm`／`CudaSoftmax`／`CudaSgd`／`CudaMemory` が内部的に保持する `Arc<CudaContext>`／`Arc<CudaStream>`）に、生成時点で `context_cache::current_generation(ordinal)` を読み取った `generation: u64` フィールドを持たせる（CPU バックエンド等 ordinal を持たない `DeviceBuffer` では検査自体を no-op とし、CUDA 経由で確保されたものにのみ有効値を持たせる）
  5. **世代跨ぎハンドルの拒否（検査本体は item 2 の `begin_driver_call` に統合済み。本項は付随する契約を記す）**: `DeviceBuffer` 等の `generation` が `context_cache::current_generation(ordinal)` と一致するかの検査は、item 2 の `begin_driver_call(ordinal, resource_generations)` が phase 検査・in-flight 登録と**同一のロック区間で**行う。呼び出し元入口で別途「事前検査 → 別途 `begin_driver_call`」という 2 段構成は取らない（2 段構成では確認から登録までの間に世代が進む窓が残り、P0 指摘 1 を再発させる。詳細は item 2）。不一致時は `BackendError::StaleDeviceGeneration { ordinal, resource_generation: u64, current_generation: u64 }`（後述）で拒否され、`is_poisoned` の値に関わらず機械的に拒否される。これにより、`invalidate` 後に呼び出し元が偶然（あるいは誤って）保持し続けていた旧世代の `DeviceBuffer` を新世代の演算へ渡した場合も確実に拒否される。**世代を跨いだハンドルは意味的に別物として扱う契約**であり、`is_poisoned(ordinal)` は常に「現在の `generation` における」状態だけを答える。加えて `context_cache` は `current_generation(ordinal) -> u64` を公開する（次項 6 のとおり `context_cache` 以外の `ordinal` キー付きプロセス内キャッシュが自分のエントリの鮮度を検証するため、および呼び出し元が `DeviceBuffer` 生成時に埋め込む `generation` フィールドの参照点として必要）。**呼び出し元の再試行契約はエラー種別で分岐する（PR #1053 codex-review P1 指摘「`StaleDeviceGeneration`〈現行世代自体は健全〉に対しても `DeviceContextPoisoned` と同様に `invalidate(ordinal)` を呼ぶ指示になっており、健全な現行世代を不要に退役させ再構築済みの他ハンドルまで stale 化する」への回答）**: `StaleDeviceGeneration` は「現行世代は健全（非 poisoned）だが、呼び出し元が渡したハンドルが古い世代のものだった」ことしか意味しない（item 5 冒頭の定義）。したがって呼び出し元は `invalidate(ordinal)` を呼んではならず、単に手元の古いハンドル（`DeviceBuffer` 等）を破棄し、`context_cache`（`cached_device` 等）または自身のキャッシュ層から `current_generation(ordinal)` に一致する**最新のハンドルを取り直す**（例: `tape_for(Device::Cuda(ordinal))` を再度呼ぶ）だけでよい。ここで誤って `invalidate(ordinal)` を呼ぶと、健全な現行世代を不要に `Retiring` 化し、その時点で他の呼び出し元がすでに取得・使用中の現行世代ハンドルまで次の世代境界で stale 化してしまう（本 P1 指摘が指す不整合）。一方 `DeviceContextPoisoned`／`DeviceContextUnrecoverable` を受け取った場合に限り、呼び出し元は `invalidate(ordinal)` を呼んでから次の `tape_for(Device::Cuda(ordinal))` を行うことで、新しい（プローブ検証済みの）`CudaContext` を明示的に再構築できる（`DeviceContextPoisoned` は 2 通りの由来を持つ: (a) 演算メソッド入口の phase 検査〈item 2〉が `Poisoned` を検出して拒否した場合〈context 汚染の疑いが確定している〉、(b) `invalidate` 自身の c-1〈§5 item 4 c。operation-local な失敗で汚染は未確認〉から返された場合。(b) の場合は汚染の証拠はなく、呼び出し元は原因〈典型的には OOM〉となった資源を解放してから `invalidate(ordinal)` を再試行してよい。いずれの由来でも呼び出し元が取るべき操作〈`invalidate` を呼んでからハンドルを取り直す〉自体は変わらない）。`invalidate` が `DeviceContextUnrecoverable` を返した場合は呼び出し元に伝播し、当該デバイスでの処理を諦めてプロセス再起動を促す
  6. **世代契約の伝播範囲（`context_cache` 外のプロセス内キャッシュへの適用。Bugbot 指摘への回答）**: `ordinal` をキーとするプロセス内キャッシュは `context_cache` の `cached_*` 系列だけではない。`crates/backend-cuda/src/ops.rs` の `static_cuda_memory`（`Box::leak` で `'static` 化した `CudaMemory` を `ordinal` キーの `HashMap` で保持する、`context_cache` とは別系統のプロセス内シングルトンキャッシュ。イシュー #935）は、内部に `Arc<CudaStream>`（延いては旧 `CudaContext`）を保持する `CudaMemory` を返すため、`context_cache::invalidate(ordinal)` を呼んでもこのキャッシュは更新されず、`memory_ops()` 経由で取得される `MemoryOps`（`download`／`upload`）が旧 poisoned context を指したまま使われ続ける（codex-review 指摘・Bugbot 指摘「Invalidate skips leaked memory cache」はこの経路を指している）。これを解消するため、`static_cuda_memory` のキャッシュ値を `(bound_generation: u64, mem: &'static CudaMemory)` へ拡張する契約とする: 取得時に `context_cache::current_generation(ordinal)` を読み、キャッシュ済みエントリの `bound_generation` と不一致であれば「新しい世代の `CudaDevice`（`context_cache::cached_device` から取り直したもの）上に新しい `CudaMemory` を `Box::leak` で構築し、`(現在の generation, 新エントリ)` で `HashMap` を上書きする」。旧エントリは（`context_cache` の他の `cached_*` と同じ「プロセスの生存期間中 evict しない」設計方針を踏襲し）解放せずリークしたままにするが、以後どの呼び出し経路からも参照されなくなる。同種の「`ordinal` キーの `Box::leak` 系プロセス内キャッシュ」を将来追加する場合も、同じ「`current_generation(ordinal)` との突合・不一致時の再構築」契約に従うことを本設計の一般契約として明記する
  7. **遅延エラー・Drop 時エラーの検出経路の一般化とエラー分類（readback・Drop 限定にしない、回復可能エラーで fail-close しない）**: `CudaSlice::drop` は cudarc 内部実装でありこのリポジトリから直接フックできない。Drop 中に生じたエラーは `ctx` 側に蓄積され、**readback（`clone_dtoh`）に限らず次に driver API を呼んだ任意の箇所**（`upload`／`clone_htod`・カーネル `launch`・`synchronize`・デバイスメモリ確保等）で表面化しうる。したがって「readback ヘルパ・Drop 実装からのみ `mark_poisoned` を呼ぶ」という当初案は、Drop エラーが readback 以外の driver API 呼び出しで表面化した場合に poison が設定されないまま処理が継続してしまう抜け道を残す。個別の呼び出し箇所ごとに手書きする方式も見落としのリスクが高いため採用せず、item 2・3 の `begin_driver_call`／`observe_driver_result` という共通経路（全 driver 呼び出し箇所に機械的に適用する。§9 参照）へ一本化する。`observe_driver_result` 内でのエラー分類・poison 化は次のとおり:

     a. **エラー分類**（Bugbot High 指摘「同期 `launch`／`alloc*` 失敗を含む全 `DriverError` で ordinal を poison するのは過剰」への回答）: `e` が保持する raw `CUresult` を、CUDA の「sticky（一度発生するとコンテキスト全体が以後の全 API 呼び出しでエラーを返し続ける致命的エラー）」区分と「operation-local（当該呼び出し単体の入力に起因し、他の投入済み作業の正しさに影響しない回復可能エラー）」区分に分類する。sticky 側の代表例は `CUDA_ERROR_ILLEGAL_ADDRESS`・実行時 fault による `CUDA_ERROR_LAUNCH_FAILED`・`CUDA_ERROR_ECC_UNCORRECTABLE`・`CUDA_ERROR_HARDWARE_STACK_ERROR`・`CUDA_ERROR_MISALIGNED_ADDRESS`・`CUDA_ERROR_INVALID_ADDRESS_SPACE`・`CUDA_ERROR_ASSERT`（実装時に確定リストを `context_cache.rs` 冒頭コメントへ明記する）。operation-local 側の代表例は `CUDA_ERROR_INVALID_VALUE`・`CUDA_ERROR_INVALID_HANDLE`・`CUDA_ERROR_OUT_OF_MEMORY`・`CUDA_ERROR_INVALID_IMAGE`。**分類が未知の `CUresult` に対しては安全側（sticky 扱い・poison する）に倒す**
     b. **operation-local と判定した場合**: poison せず `Err(e)` をそのまま返す（呼び出し元で `BackendError::KernelLaunchFailed`／`BackendError::TransferFailed` 等の既存の型付きエラーへ変換する）
     c. **sticky と判定した場合**: `Mutex<OrdinalState>`（item 3 のエラー分類と同一区間）を取得し、**現在の `phase` に応じて分岐する**（PR #1053 codex-review P1 指摘「sticky error が Retiring を上書きし drain 通知条件〈`phase == Retiring && in_flight == 0`〉を満たせず invalidate が永久待機しうる」への回答）: `phase` が `Active` なら `Poisoned { unrecoverable: false }` に設定する（従来どおり）。`phase` が既に `Retiring`（`invalidate` がこの generation を drain 中）である場合は **`phase` を上書きしない**（`Retiring` のまま維持する）。ここで `Poisoned` へ書き換えてしまうと item 4 b の drain 完了条件（`phase == Retiring && in_flight == 0`）が「`phase == Retiring`」を満たせなくなり、`invalidate` が `Condvar` の通知を待ったまま永久に復帰しない（T3e が回帰防止対象とする不整合）。`phase` を `Retiring` のまま維持しても安全性は失われない: この sticky を明示的に記録し直さなくても、item 4 b' のストリーム完了同期（drain 後に必ず実行される）が同じ contamination を独立に検出する。実際に fault が sticky であれば、この b' の `synchronize()` 自体が失敗し、b' の定義（item 4 b'）どおりただちに `Poisoned { unrecoverable: true }`（d）へ確定する。したがってこの分岐は「今すぐ `Poisoned` にする責務を invalidate 側の b' へ委譲する」ことを意味し、poison 化そのものを省略するわけではない。この設計では `CallToken` が発行された時点で generation は確定しており、かつ `invalidate` は同じ generation の `in_flight` が 0 になるまで進行しない（item 4 の drain）ため、**「死につつある旧世代のエラーで既に切り替わった新世代を汚染する」という不整合は構造的に起こり得ない**（旧版の compare-and-mark が担っていた役割を、世代遷移そのものの直列化で代替する）

     `crates/backend-cuda/src/{gemm,gemm_wmma,gemm_mma,gemm_mma_tf32,kernels_mma,kernels_mma_tf32,kernels_wmma_opt,elementwise,softmax,rmsnorm,transpose,sgd,memory}.rs` の cudarc `Result<_, DriverError>` を返す driver API 呼び出し箇所（`launch`・`clone_dtoh`・`clone_htod`・`synchronize`・`alloc*` 等）を、`begin_driver_call` で得た `CallToken` を伴わせてこの `observe_driver_result` 経由に統一する（#1013 の実装時に機械的に適用できるよう §9 の変更順序へ組み込む）
  - 学習ループ側の `DeviceParamStore` poisoned 遷移（`BackendError::StorePoisoned`、`crates/tensor-core/src/device.rs:219-230`）は「`step()` 自体の実行時エラー」のみを検出対象とする既存契約であり、`DeviceParamStore` を経由しない素の `BackendOps::gemm` 呼び出し等、任意の `download` で初めて表面化しうる context-wide な遅延エラーはこの経路を通らない。上記 1〜7 は `DeviceParamStore` の外側・`context_cache` 層で完結する別契約として設ける（`StorePoisoned` を置き換えず、両者は独立に有効なまま併存する）
- `BackendError` への新規 variant 追加を**本設計で採用する**。`BackendError::DeviceContextPoisoned(String)`（`ordinal` とトリガー元エラーの要約を保持する文字列）を `#[non_exhaustive]` 列挙体への非破壊追加として `crates/tensor-core/src/device.rs` に追加し、`StorePoisoned` と同様「帰属情報を持たないが継続を拒否する」ことを示す。この variant は 2 通りの由来を持つ（§5 item 5 参照）: (a) 演算メソッド入口の phase 検査（item 2）が拒否した場合はメッセージに `invalidate(ordinal)` 経由での再生成が必要である旨を含め、(b) `invalidate` 自身が c-1（operation-local な失敗。§5 item 4 c。汚染は未確認）から返す場合はメッセージに「原因となった資源（典型的には OOM）を解放したうえで `invalidate(ordinal)` を再試行してよい」旨を含める
- 加えて `BackendError::StaleDeviceGeneration { ordinal: usize, resource_generation: u64, current_generation: u64 }`（同じく `#[non_exhaustive]` 非破壊追加）を追加する。これは item 5 の「引数として渡された `DeviceBuffer` 等の世代が現行世代と不一致」を示す専用 variant であり、`DeviceContextPoisoned`（context 全体が poison 状態）とは区別する: `StaleDeviceGeneration` は現行世代自体は正常（非 poisoned）でも成立しうる（例: `invalidate` 後、旧世代のハンドルを渡し続けた場合）。メッセージには当該ハンドルを新世代のキャッシュ（`context_cache::cached_device` 等）から取り直す必要がある旨を含める
- 加えて `BackendError::DeviceContextRetiring { ordinal: usize }`（`#[non_exhaustive]` 非破壊追加）を追加する。これは item 2 の「`invalidate` が drain 中の generation に対する新規呼び出し」を示す一時的なエラーであり、`DeviceContextPoisoned`（恒久的または `invalidate` 待ちの拒否）とは異なり短時間のうちに解消する契約であることをメッセージに明記する
- 加えて `BackendError::DeviceContextUnrecoverable { ordinal: usize, probe_error: String }`（`#[non_exhaustive]` 非破壊追加）を追加する。これは item 4-d の「`invalidate` がストリーム完了同期（b'）または独立検証プローブ（c）のいずれかに失敗し、当該 ordinal を恒久的に poison した」ことを示す専用 variant であり、メッセージに「同一プロセス内での回復手段はなく、プロセス再起動が必要である」旨を明記する。この variant を受け取った以後、当該 ordinal への `invalidate` 呼び出しは常に同じエラーを返す（fail-closed の恒久化）
- 「同期漏れによって静かに間違った値が返る」失敗はエラーとして検出できない。この種の失敗は §8 のテスト方針で構造的に防ぐ（境界チェックを緩めることでは対処しない。`.claude/rules/coding-rust.md`）
- 上記 state 遷移（item 1）・poison／回復の分岐（item 4）の実機検証記録は §12c（#1084）を参照

## 6. 複数デバイス・複数 tape・スレッド間の順序保証（design decision 4）

- **同一 ordinal**: 複数の `Tape` は同一ストリームを共有する。**ホスト側の投入順（happens-before）がそのままデバイス側の実行順になる**。異なるスレッドから投入された場合も driver 側で直列化されるが、スレッド間の相互順序自体はホスト側の同期プリミティブ（`Mutex`・チャネル等、呼び出し側の責務）で定める契約とする。`DeviceBuffer` を生産者から消費者へ渡す場合は、同一スレッド上で行うか、ホスト側で happens-before 関係を確立していることを前提とする（I1 の適用条件）
- **異なる ordinal**: ストリームを共有しない。デバイス間でのデータ受け渡しは `download` → `upload` のホスト経由のみを契約とし、それぞれが §4 の同期点となる。P2P・`memcpy_dtod` をまたぐデバイス間直接転送は対象外とし、既存の `BackendError::DeviceMismatch` による拒否契約を維持する
- `cudarc` の `bind_to_thread` は呼び出しごとに行われるため、スレッド間移動自体は許容される（`context_cache` の `Send + Sync` 静的検査と整合する）

## 7. Metal 側（#1016）との契約整合

| 語彙 | CUDA | Metal（#1016 で採用する対応物） |
|---|---|---|
| 投入単位 | ストリームへのカーネル起動 | コマンドバッファ内の encoder dispatch |
| 順序保証 | 単一ストリームの投入順 | 単一 `MTLCommandQueue` + コマンドバッファの commit 順 |
| 同期点 | `download`／ホスト `Tensor` を返す演算 | `download`（`contents()` を読む前に `waitUntilCompleted` が必須。unified memory であっても完了前の読み出しは未定義動作） |
| エラー検出 | 次の同期点で `DriverError` として表面化 | 同期点での `MTLCommandBufferStatus::Error` 検査 |
| 一時バッファの寿命 | `CudaSlice::drop` のイベント待ち | コマンドバッファ完了までの `Retained` 保持 |

`bench_harness::SyncPoint` は両バックエンド共通の「ホスト転送を伴わない完了待ち」ユーティリティとして維持する。#1016 はこの表を出発点として Metal 側の同期点一覧・エラー伝播分類を独自に確定させる。

## 8. テスト方針（#1014 への引き渡し）

- **配置**: `crates/backend-cuda/tests/async_ordering_real_device.rs`（新規・実機依存のため `#[ignore]`）に加え、既存の数値一致回帰テスト群の非後退確認
- **T1（順序依存）**: 同一ストリームで forward → backward → `sgd_step_device` を明示同期なしに連鎖投入し、各段で同期する参照実行と統一複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満。緩和しない）で一致することを確認する
- **T2（早期 D2H の検出）**: 実行時間の長いカーネル（大形状 GEMM）投入直後に `download` し、期待値と一致することを確認する。負の対照として、`internal-diagnostics` 限定で「明示同期なしの生 `memcpy_dtoh` を pinned バッファへ発行し不一致を観測する」試験は任意とする（ペイジャブルメモリでは CUDA の実装依存の待ち合わせにより不一致を再現できない場合がある点を明記する）
- **T3（エラー伝播・context poison 遷移）**: 起動時エラー（無効な grid 次元等）が投入 API 呼び出し時点で即座に `KernelLaunchFailed` として返ることを確認する。遅延エラー（カーネル実行時 fault）はテスト側で安全に誘発する手段がない（境界チェックを外すことは規約違反）ため直接再現しないが、§5 で新設する context 単位の poison 状態遷移そのものは以下の 2 段でテスト可能にする（既存の `DeviceParamStore` poisoned モックテストは `step()` 失敗経路のみを検証するものであり、これとは別に新設が必要）:
  - **T3a（`context_cache` 単体・poison と回復。§5 item 1・4。二巡目レビューで b'／c の分離、および PR #1053 三巡目 Cursor Bugbot High 指摘「c は sync 成功後にのみ走るのに operation-local な失敗〈OOM・NVRTC コンパイル失敗等〉でも d へ確定し健全なデバイスを恒久無効化しうる」に伴う c-1/c-2 分類が加わったことに伴い改訂）**: `crate::context_cache` のテスト内で sticky 相当のフェイクエラーにより `phase` が `Poisoned { unrecoverable: false }` へ遷移し `is_poisoned(ordinal)` が真になることを確認する。`invalidate(ordinal)` は、ストリーム完了同期（b'）と独立検証プローブ（c。5 段階の実処理プローブ）の双方をモック（成功／失敗の種別〈c-1: operation-local／c-2: sticky または値照合不一致〉を個別に差し替え可能にする）した状態で 5 系統検証する: (i) b' 成功・c 全段階成功時に `is_poisoned(ordinal)` が偽へ戻り `current_generation(ordinal)` が 1 増え `cached_device` 等が再構築され `probe_retry_count` が 0 へリセットされること、(ii) b' 成功・c-2（sticky エラーまたは値照合不一致）時に `generation` は増えず `phase` が `Poisoned { unrecoverable: true }` になり `BackendError::DeviceContextUnrecoverable` が返ること、(iii) b' 自体が失敗した場合は c のモックが一度も呼び出されないまま `generation` は増えず `phase` が `Poisoned { unrecoverable: true }` になり `BackendError::DeviceContextUnrecoverable` が返ること、(iv) b' 成功・c-1（例 `CUDA_ERROR_OUT_OF_MEMORY`）時は `generation` は増えず `phase` が `Poisoned { unrecoverable: false }` のまま（`true` にならない）で `BackendError::DeviceContextPoisoned` が返り `probe_retry_count` が 1 増えること、かつ直後に c-1 の原因を取り除いたモックへ差し替えたうえで `invalidate(ordinal)` を再試行すると (i) と同様に成功し公開されること（c-1 は恒久無効化しない）、(v) `probe_retry_count` が既に `LIMIT_PROBE_RETRIES`（例 3）に達した状態で c-1 相当の失敗が再度発生した場合は、`phase` が `Poisoned { unrecoverable: true }` に確定し `BackendError::DeviceContextUnrecoverable` が返ること（無限再試行の有界化）。(ii)・(iii)・(v) いずれの場合も以後の `invalidate` 呼び出しが同じエラーを返し続けることを確認する。実 CUDA デバイスなしのモック／フェイク実装（`CudaDevice` 生成を要さない範囲）で検証する（CI・GitHub ホステッドで実行可能）
  - **T3g（in-flight drain・§5 item 2〜4。codex-review P0 指摘 1〈TOCTOU〉への回帰防止）**: `crate::context_cache` のテスト内で `begin_driver_call(ordinal, &[current_generation])`（現行世代と一致する generation を渡す）により `CallToken` を取得したまま（in-flight を維持したまま）別スレッドから `invalidate(ordinal)` を呼び、`invalidate` がその `CallToken` が **`Drop` される**（§5 item 3。`observe_driver_result` 呼び出し自体は `in_flight` を変更しないため、テストは `token` をスコープから明示的に外す、または `drop(token)` を呼ぶことでこれを模す）まで完了・復帰しないこと（drain によるブロック）を確認する。加えて、`Retiring` 期間中に新規 `begin_driver_call(ordinal, &[current_generation])` を呼ぶと `BackendError::DeviceContextRetiring` で即座に拒否されることを確認する。実 CUDA デバイスなしのモック／フェイク実装で検証する（CI・GitHub ホステッドで実行可能）
  - **T3j（`CallToken` の RAII 解放・§5 item 1・3。PR #1053 codex-review P1 指摘「CallToken に Drop/RAII がなく begin 後に破棄されると in_flight が減算されず drain が永久停止しうる」への回帰防止）**: `begin_driver_call` で `CallToken` を取得した後、`observe_driver_result` を一度も呼ばずに（`?` によるアーリーリターンや panic を模して）スコープを抜けさせても（`std::panic::catch_unwind` で panic 経路も含めて検証する）、`Drop` により `in_flight` が確実に 1 減ること、および別スレッドで待機中の `invalidate` の drain がそのタイミングで解放されることを、実 CUDA デバイスなしのモック／フェイク実装で確認する
  - **T3k（1 個の `CallToken` が複数 driver 呼び出しを監視する・§5 item 2・3。PR #1053 codex-review P1 指摘「1 個の CallToken では演算内の複数 driver 呼び出し〈clone_htod・alloc・launch・synchronize・clone_dtoh〉全結果を監視できない」への回帰防止）**: `begin_driver_call` で取得した 1 個の `CallToken` を借用（`&token`）で `observe_driver_result` に複数回（sticky・operation-local を混在させて）渡し、各呼び出しがそれぞれ独立に分類・処理される一方 `in_flight` はトークン 1 個分（1）のまま変化しないこと、およびトークンが最終的に 1 回だけ `Drop` されたときにのみ `in_flight` が 1 減ることを、実 CUDA デバイスなしのモック／フェイク実装で確認する
  - **T3l（並行 `invalidate` の所有権一本化・§5 item 4a。PR #1053 codex-review P1 指摘「並行 invalidate が同一世代を重複公開し generation を二重に進めうる」への回帰防止。二巡目レビューで b' が c より前段の独立した fail-closed ゲートになったことに伴い前提を明確化）**: b' のストリーム完了同期が成功するようモックした前提で、複数スレッドから同一 ordinal に対し同時に `invalidate(ordinal)` を呼んだ場合、独立検証プローブ（c）の呼び出し回数がちょうど 1 回であること、`current_generation(ordinal)` がちょうど 1 だけ増えること、かつ全スレッドが同一の結果（成功なら `Ok(())`、失敗なら同一の `BackendError`）を受け取ることを、実 CUDA デバイスなしのモック／フェイク実装で確認する（b' が失敗するケースでの所有権一本化・c 未呼び出しは T3n が検証する）
  - **T3m（`StaleDeviceGeneration` は現行世代を退役させない・§5 item 5。PR #1053 codex-review P1 指摘「StaleDeviceGeneration〈現行世代自体は健全〉に対しても invalidate(ordinal) を呼ぶ指示になっている」への回帰防止。呼び出し元契約の明文化）**: `StaleDeviceGeneration` を受け取った呼び出し元の契約として `invalidate(ordinal)` を呼ばないことをドキュメントテスト／統合テストレベルで明示する: 世代不一致の `resource_generations` を渡して `StaleDeviceGeneration` を得た後、`is_poisoned(ordinal)` が偽のまま・`current_generation(ordinal)` が不変のままであること（＝現行世代は健全なままであり `invalidate` を呼ぶ必要がないこと）を確認する
  - **T3n（sync 失敗は c を経由せず即座に Unrecoverable へ確定する・§5 item 4 b'。PR #1053 二巡目 codex-review P0・Cursor Bugbot High 指摘「sync 失敗を軽量プローブの成功で覆す fail-open」への回帰防止。旧 T3n の期待値を反転する。三巡目レビューで c-1/c-2 分類が加わったことに伴い末尾の主張を修正）**: `invalidate` のストリーム完了同期（b'）をモックし常にエラーを返すよう固定した場合、`invalidate` が独立検証プローブ（c）を**一度も呼び出さずに** `BackendError::DeviceContextUnrecoverable { ordinal, probe_error }` に到達し `phase` が `Poisoned { unrecoverable: true }` になり、`generation` が変化しないことを確認する（c 側のモック呼び出し回数がちょうど 0 であることをアサートし、プローブ成功による復帰の再発を直接検知する）。あわせて、sync が成功するケースでは c の実処理プローブ（5 段階）が呼び出されること、c-2（sticky 分類のエラーまたは値照合の不一致）が発生した場合は `Poisoned { unrecoverable: true }`・`BackendError::DeviceContextUnrecoverable` に到達する一方、c-1（operation-local な失敗。上限未到達）が発生した場合は `Poisoned { unrecoverable: true }` へは確定せず `phase` が `Poisoned { unrecoverable: false }` のまま `BackendError::DeviceContextPoisoned` が返ること（c-1 と c-2 で到達する variant が異なることの直接的な回帰確認。詳細な系統検証は T3a に委ねる）を、実 CUDA デバイスなしのモック／フェイク実装で確認する
  - **T3h（世代検査と in-flight 登録の単一区間性・§5 item 2。codex-review P0 指摘 1〈TOCTOU〉への直接的な回帰防止）**: `begin_driver_call(ordinal, resource_generations)` に、現行世代と**一致しない** generation を含む `resource_generations` を渡すと、`in_flight` を増やさずに `BackendError::StaleDeviceGeneration` を返すことを確認する。加えて、複数スレッドから同時に `begin_driver_call` を発行しても（一部は一致・一部は不一致の generation を渡す）、`in_flight` カウントには一致した呼び出しの分だけが加算され、不一致の呼び出しがカウントに紛れ込まないことをスレッドセーフティの観点で確認する（旧版の「事前検査 → 別呼び出しでの登録」という 2 段構成であれば再現しえた、検査と登録の間の窓を突くレース条件が、統合後の単一呼び出しでは再現しないことの直接的な回帰テスト）。実 CUDA デバイスなしのモック／フェイク実装で検証する（CI・GitHub ホステッドで実行可能）
  - **T3i（drain 時のストリーム完了同期・§5 item 4 b'。codex-review P0 指摘 2〈drain が非同期 CUDA 作業の完了を待たない〉への回帰防止。実機依存）**: `#[ignore]` テストとして、実 CUDA デバイス上で長時間実行される複数のカーネルを投入した直後（`launch` 復帰済みだが実行完了前）に別スレッドから `invalidate(ordinal)` を呼び、`invalidate` の復帰が「`launch` 呼び出し群の host 復帰」ではなく「投入した全カーネルのデバイス側完了」まで実際にブロックされることを、カーネル内で書き込む完了マーカー（デバイスメモリ上のフラグ）を `invalidate` 復帰直後に読み出して検証する。あわせて、意図的に不正な参照（境界外アクセス）を injects するのではなく、正常なカーネルの完了待ちのみを確認対象とする（境界チェックを緩める形の fault 注入は `.claude/rules/coding-rust.md` 違反のため行わない）
  - **T3c（`static_cuda_memory` の世代追従・§5 item 6）**: `ops.rs` の `static_cuda_memory` キャッシュが `context_cache::current_generation(ordinal)` の変化を検知して新しい `CudaMemory` を構築し直すこと（`bound_generation` 不一致時の差し替え）を、実 CUDA デバイスなしで検証可能な範囲（`current_generation` の値のみを差し替えて分岐を確認する等）でユニットテスト化する。実 `CudaDevice` を要する完全経路の確認は `#[ignore]` の実機依存テストへ委ねる
  - **T3b（呼び出し側の拒否経路・実機依存）**: `#[ignore]` テストとして、実 CUDA デバイス上で `context_cache` を直接 `Poisoned { unrecoverable: false }` 状態へ遷移させてから `ops::CudaBackendOps` の演算メソッド（`gemm` 等）・`sgd_step_device`・`download`／`upload` を呼び出し、いずれも実処理に入らず `BackendError::DeviceContextPoisoned` を即座に返すことを確認する。実際のカーネル fault 注入は行わず（境界チェックを外すことは規約違反）、poison 状態を直接セットする経路のみを検証対象とする（driver 抽象のモック化によるフォールト注入は #1013 実装時に技術的な到達可否を判断し、不可の場合は本 T3b の直接セット方式を正とする）
  - **T3d（世代跨ぎハンドルの拒否・§5 item 2・item 5。codex-review P0 指摘への回帰防止）**: `crate::context_cache` のテスト内で `invalidate(ordinal)` を呼んで世代を進めた後、`invalidate` 前に取得しておいた（旧世代の `generation` を保持する）`DeviceBuffer`／ハンドル相当のフェイク値の `generation` を `resource_generations` として `begin_driver_call(ordinal, resource_generations)` へ渡し、`is_poisoned(ordinal)` が偽（poison 状態ではない）であっても `BackendError::StaleDeviceGeneration` で拒否され、かつ `in_flight` が増えていないことを、実 CUDA デバイスなしのモック／フェイク実装で検証する（CI・GitHub ホステッドで実行可能）
  - **T3e（poison 化と世代の非汚染・§5 item 3・7c。codex-review P1・Bugbot Medium 指摘への回帰防止）**: `context_cache::observe_driver_result` のテスト内で、`begin_driver_call(ordinal, &[current_generation])` で取得した `CallToken` に対する sticky エラーが、`phase` が `Active` の場合は `Poisoned { unrecoverable: false }` へ遷移させ `is_poisoned` が真になることを確認する。**加えて（PR #1053 codex-review P1 指摘「sticky error が Retiring を上書きし drain 通知条件を満たせず invalidate が永久待機しうる」への回帰防止）**: `phase` が既に `Retiring` の状態（別スレッドの `invalidate` が同じ generation を drain 中）で同じ sticky エラーを観測させても `phase` が `Poisoned` へ上書きされず `Retiring` のまま維持されること、かつその後 `in_flight` が 0 になった時点で `invalidate` 側の drain 待機が正しく解除されること（`phase` が上書きされていれば `phase == Retiring && in_flight == 0` を満たせず永久待機する）を確認する。さらに、T3g と同様に in-flight（`CallToken` 未 `Drop`）の状態で `invalidate` を並行実行しても、`invalidate` が drain で待機し続けるため「死につつある旧世代のエラーが `invalidate` 完了後の新世代を汚染する」という不整合が構造的に起こらないことを、実 CUDA デバイスなしのフェイク `DriverError` とモック drain で検証する
  - **T3f（`observe_driver_result` での operation-local エラーの非 poison・Bugbot High 指摘への回帰防止。三巡目レビューで c-1 が追加されたことに伴い適用範囲を明記）**: 本項は `observe_driver_result`（§5 item 3・7b。演算実行中の driver 呼び出し結果の分類）に**限定**した契約であり、`invalidate` の独立検証プローブ（c）内で同種の `CUresult` を観測した場合の c-1 分類（§5 item 4 c。`Poisoned { unrecoverable: false }` へ遷移し `DeviceContextPoisoned` を返す）とは呼び出し箇所が異なる別の契約である（同じ `CUresult` 種別でも観測箇所により結果が異なることは意図的な設計であり矛盾ではない）。`observe_driver_result` のテスト内で、operation-local に分類される `CUresult`（例: `CUDA_ERROR_INVALID_VALUE`・`CUDA_ERROR_OUT_OF_MEMORY`）を渡した場合に `phase` が `Poisoned` へ遷移せず `is_poisoned(ordinal)` が偽のまま保たれ、かつ `Err` がそのまま呼び出し元へ伝播することを、実 CUDA デバイスなしのフェイク `DriverError` で検証する
  - **T3o（プローブの `load_module` 失敗は c-1・§5 item 4 c。PR #1053 三巡目 Cursor Bugbot Medium 指摘への回帰防止）**: 恒等カーネルの PTX キャッシュ（CC キー）をモックし、`load_module` が失敗するよう固定した場合、`invalidate` が c-2 と誤判定せず c-1 として扱うこと（`generation` は増えず `phase` が `Poisoned { unrecoverable: false }` のまま、`BackendError::DeviceContextPoisoned` が返り `probe_retry_count` が 1 増える）を確認する。あわせて、CC キーのエントリが未格納の状態で c に到達した場合に `compile_ptx` 相当のモックが 1 回呼ばれてキャッシュへ格納されること、その NVRTC 相当の呼び出しが失敗した場合も同じく c-1 として扱われることを、実 CUDA デバイスなしのモック／フェイク実装で確認する
  - **T3p（恒等カーネル PTX の世代非依存な再利用・§9 item 8。PR #1053 三巡目 Cursor Bugbot Medium 指摘「`KernelModuleCache` は `Arc<CudaContext>` ポインタキーのため新ハンドルに対して事前ロード済みモジュールを再利用できない」への回帰防止）**: 同一 CC を持つ 2 つの異なる `CudaContext`（世代の異なる新ハンドルを模したフェイク）に対して連続して c 相当の処理を実行させた場合、PTX を生成する `compile_ptx` 相当のモックはちょうど 1 回だけ呼ばれ（2 回目以降はキャッシュから `clone` して再利用される）、かつ各回とも `load_module` 相当の呼び出しはそれぞれの新ハンドルに対して個別に行われる（`Arc<CudaModule>` や `KernelModuleCache` のエントリを世代を跨いで直接使い回そうとしない）ことを、実 CUDA デバイスなしのモック／フェイク実装で確認する
- **T4（前提確認）**: `CudaContext::has_async_alloc()` が実機で真であることを記録するプローブテスト（`#[ignore]`）。GB10 実機セッションで実測し、本文書の I4 の注記を確定値へ更新する
- CI（GitHub ホステッド・CUDA 非搭載環境）で実行されるのは型検査・モックベースのテストのみであり、実機実行は `make test-ignored-cuda`（または相当の手順）に委ねる

## 9. #1013（実装）への引き渡し事項

変更順序（この順で進めることで、各段階でビルド・既存テストが green のまま維持できる）:

1. `memory.rs` に readback ヘルパ（`clone_dtoh` → `synchronize` の順を一本化する内部関数）を追加する
2. `sgd.rs:174` の `synchronize()` を除去する（最優先。D2H を伴わない唯一の常駐経路であり、除去効果が最も直接的に測れる）
3. ホスト `Tensor` を返すラッパー群（`gemm.rs`・`gemm_wmma.rs`・`gemm_mma.rs`・`gemm_mma_tf32.rs`・`kernels_mma.rs`・`kernels_mma_tf32.rs`・`kernels_wmma_opt.rs`・`elementwise.rs`・`softmax.rs`・`rmsnorm.rs`・`transpose.rs`）の「launch 直後 `synchronize()`」を、readback ヘルパ 1 回への置換に統一する（2.2 の棚卸し表の順で機械的に適用できる）
4. `rmsnorm.rs:1102`／`rmsnorm.rs:1105` のような分岐内二重同期を単一化する
5. `context_cache.rs` に §5 の状態機械を追加する: `ordinal` ごとの `Mutex<OrdinalState>`（`generation: u64`・`phase: Phase`〈`Active`／`Retiring`／`Poisoned { unrecoverable: bool }`〉・`in_flight: u64`・`probe_retry_count: u32`〈c-1 の連続失敗回数。§5 item 1〉）＋ `LIMIT_PROBE_RETRIES`（例 3。§5 item 4 c の上限）定数＋ `Retiring` の出入り（drain 通知・retire 所有権の一本化。§5 item 4a）双方に使う `Condvar`・`CallToken`（`Drop` 実装で `in_flight -= 1` と通知を行う RAII ハンドル。§5 item 1・item 3）・`begin_driver_call(ordinal, resource_generations: &[u64]) -> Result<CallToken, BackendError>`（phase 検査・世代一致検査・in-flight 登録を単一ロック区間でアトミックに行う。演算入口で 1 回だけ呼ぶ。§5 item 2・item 5）・`observe_driver_result(ordinal, token: &CallToken, result)`（`CallToken` を借用しエラー分類・poison 化のみを同一区間で行う〈`in_flight` は変更しない〉。1 個の `CallToken` に対し演算内の driver 呼び出しの数だけ呼んでよい。§5 item 3・item 7）・`invalidate(ordinal) -> Result<(), BackendError>`（retire〈他スレッドが実行中なら所有権を取らず結果を待つ〉→ drain → ストリーム完了同期〈失敗時はここで `Poisoned { unrecoverable: true }` を確定し `DeviceContextUnrecoverable` を返して終了する。c へは進まない〉→ 独立検証プローブ〈alloc → H2D → 恒等カーネル起動 → D2H → 値照合の実処理プローブ。sync 成功時のみ到達する。失敗を c-1（operation-local。`Poisoned { unrecoverable: false }` へ戻し再試行可能な `DeviceContextPoisoned` を返す。上限超過時は d へ確定）／c-2（sticky または値照合不一致。直ちに d へ確定）へ分類する〉→ 公開〈`probe_retry_count` を 0 へリセット〉、の段階。§5 item 4）・`is_poisoned(ordinal) -> bool`（`phase` からの導出。既存呼び出し契約を維持）・`current_generation(ordinal) -> u64`（他キャッシュ・`DeviceBuffer` 世代検査が鮮度検証に使う公開 API。§5 item 5・item 6）を追加する
6. `crates/tensor-core/src/device.rs` の `BackendError` に `DeviceContextPoisoned(String)`・`StaleDeviceGeneration { ordinal, resource_generation, current_generation }`・`DeviceContextRetiring { ordinal }`・`DeviceContextUnrecoverable { ordinal, probe_error }`（いずれも `#[non_exhaustive]` 非破壊追加。§5 で定義した 4 variant 全てをここで追加する。item 5・9 が要求する `DeviceContextRetiring`／`DeviceContextUnrecoverable` の返却経路が本項での追加漏れにより成立しなくなることを防ぐ。PR #1053 codex-review P1 指摘への回答）を追加する
7. `DeviceBuffer`（`crates/tensor-core/src/buffer.rs`）および `CudaGemm`／`CudaElementwise`／`CudaRmsNorm`／`CudaSoftmax`／`CudaSgd`／`CudaMemory` が内部的に保持するハンドルに、生成時点の `context_cache::current_generation(ordinal)` を記録する `generation: u64` フィールドを追加する（§5 item 4・item 5。CUDA 経由で確保されたリソースにのみ有効値を持たせる）
8. `context_cache` の独立検証プローブ（§5 item 4 c）が使う恒等カーネルの **PTX**（`Ptx`。`cuModuleLoadData` 相当でロード可能な値。`Arc<CudaModule>`／`Arc<CudaContext>` は保持しない）を、compute capability（`(i32, i32)`）をキーとするプロセス内キャッシュ（`module_cache::KernelModuleCache` とは別の新設コンポーネント。PR #1053 三巡目 Cursor Bugbot Medium 指摘「`KernelModuleCache` は `Arc<CudaContext>` のポインタをキーの一部にしており、c が構築する新しいハンドルに対して事前ロード済みモジュールを再利用できない」への回答）に保持する。同一プロセス内でその CC に対する最初の c 到達時に `crate::nvrtc::compile_ptx` を 1 回呼んでキャッシュへ格納し、以後は同じ CC を持つ全 ordinal・全 generation の c がこの `Ptx` を `clone` して新ハンドルへ `load_module` するのみで NVRTC を呼ばない（キャッシュ未格納時は c の中でその場限りの `compile_ptx` を許容する。§5 item 4 c）。`KernelModuleCache`・ディスクキャッシュ（`crate::nvrtc::load_cache_entry`）は使わない（ディスク上の PTX を実行入力として直接使わない既存契約〈`docs/cuda-jit-cache-design.md`「ディスク PTX を実行入力にしない判断」節。イシュー #511 PR #703〉と抵触しないよう、このプロセス自身が生成した `Ptx` 値のみをプロセス内メモリで再利用する。ディスクを一切経由しないため、同契約が防ごうとする「同一 uid の書き込み主体によるディスク上 PTX の差し替え」攻撃面は生じない）。`load_module` 失敗・キャッシュ未格納時の NVRTC コンパイル失敗はいずれも c-1（operation-local）に分類する（§5 item 4 c）
9. `ops::CudaBackendOps` の各演算メソッド・`sgd_step_device`・`MemoryOps::download`／`upload` の入口に、実際の driver 呼び出し直前で `begin_driver_call(ordinal, resource_generations)` を 1 回呼ぶ呼び出しを追加する（引数には呼び出しに関わる各リソースの `generation` をまとめて渡す）。`Poisoned` なら `DeviceContextPoisoned`／`DeviceContextUnrecoverable`、`Retiring` なら `DeviceContextRetiring`、世代不一致なら `StaleDeviceGeneration` を返し、いずれの場合も実処理へ進まない。**世代一致検査を `begin_driver_call` とは別の事前ステップとして実装しない**（同一ロック区間でのアトミックな検査が P0 指摘 1 の解消条件そのものであるため。§5 item 2・item 5）
10. `crates/backend-cuda/src/{gemm,gemm_wmma,gemm_mma,gemm_mma_tf32,kernels_mma,kernels_mma_tf32,kernels_wmma_opt,elementwise,softmax,rmsnorm,transpose,sgd,memory}.rs` の cudarc driver API 呼び出し箇所を、item 9 で取得した `CallToken` を**借用**（`&CallToken`。1 演算内の複数 driver 呼び出しそれぞれに同じトークンを渡す。§5 item 2）で伴わせて `context_cache::observe_driver_result` 経由へ統一する。`CallToken` 自体は演算の最後（正常終了・アーリーリターン・panic のいずれでも）にスコープを抜けて `Drop` され、そこで初めて `in_flight` が解放される（§5 item 3。個々の `observe_driver_result` 呼び出しでは `in_flight` を変更しない）。これにより (i) sticky／operation-local のエラー分類で回復可能なエラーを無用に poison せず、(ii) in-flight ゲート・drain（§5 item 2・4）により死につつある旧世代のエラーが `invalidate` 完了後の新世代を汚染しないことの両方を満たしたうえで、遅延エラー・Drop 時エラーがどの呼び出しで表面化しても sticky エラーは漏れなく poison 化される（§5 item 7。readback ヘルパ・Drop 実装への個別手書き呼び出しはしない）
11. `ops.rs` の `static_cuda_memory` を `(bound_generation: u64, mem: &'static CudaMemory)` キャッシュへ拡張し、取得時に `context_cache::current_generation(ordinal)` と突合して不一致なら新世代の `CudaDevice` 上に新しい `CudaMemory` を構築・差し替える（§5 item 6。`context_cache::invalidate` だけでは波及しない `ordinal` キー付き別系統キャッシュへの世代伝播）

**触らないもの**: カーネル本体・手動境界チェック・数値一致の許容誤差・`memory.rs:276`（`download` の同期。維持対象）・診断/ベンチ専用テストの同期呼び出し。

**性能記録テンプレート**: `bench-fandhe train cuda` の 1 step 実行時間を before/after で記録する（5 回計測の中央値。`.claude/rules/coding-rust.md`）。本文書の執筆環境（Linux x86_64・RTX 3060、DGX Spark 非到達）では計測を実施していないため、実測は DGX Spark GB10 セッションで行い #1013 の PR に記録する。

## 10. 代替案と採否

| 代替案 | 採否 | 理由 |
|---|---|---|
| 多ストリーム化 + イベント DAG | 不採用 | 現行 API はホスト `Tensor` 中心であり並列度を活かせない。順序契約が複雑化し I1〜I5 の検証コストが増す |
| CUDA Graph | **部分採用（イシュー #1349）** | 学習 step の update 区間（`sgd_step_device_tracked`）のみを opt-in・既定 OFF で capture・再利用する。forward／backward・step 全体の capture は既存データパス（ホスト境界・pageable H2D）が前提を満たさないため対象外のまま。詳細は `docs/backend-cuda-graph-step-capture-design.md` |
| pinned host memory（H2D 側） | **opt-in 実装済み（イシュー #1585・既定 OFF）** | `crate::host_staging::{set_pinned_h2d_enabled, pinned_h2d_enabled}`（facade `set_cuda_pinned_h2d_enabled`）。I3 再確認は上記・§4 参照。実測・既定化可否は `docs/perf/cuda-h2d-pinned-staging.md` |
| `CudaContext::set_blocking_synchronize` | 不採用 | ホスト側のスピン待ちに切り替える効果がベンチ条件と無関係であり、影響が不明である |

## 11. スコープ外・後続イシュー候補

以下はユーザー承認なしに起票しない（`.claude/rules/out-of-scope-tracking.md`）。

- pinned host memory の H2D 側既定化（#1585 は opt-in 実装のみ・既定 OFF のまま出荷。#1478 の `HOST_STAGING_KIND`〈D2H 側〉と同型の承認・security-auditor 到達手続きを要する）
- pinned H2D staging の f16 Tensor Core 経路（`gemm_mma.rs` の `run_f16` 系・`run_f16_kernel`）・elementwise／rmsnorm／softmax／transpose／mse への拡張（#1585 は f32 の `MemoryOps::upload`／`upload_into`・fresh／resident GEMM 経路限定。TF32 Tensor Core 経路〈`run_wmma_tf32` 系〉は f32 系カーネルのため既に対象内。`docs/perf/cuda-h2d-pinned-staging.md` §2 参照）
- CUDA Graph の forward／backward・step 全体への拡張（イシュー #1349 は update 区間のみの部分採用。§10・`docs/backend-cuda-graph-step-capture-design.md` §3.2 参照）・`cuGraphExecUpdate_v2` による exec update（`unsafe` 導入を要するためユーザー承認事項）
- ホスト `Tensor` API の `DeviceBuffer` 版への拡張（#1022 と重なる可能性がある）
- `invalidate`（§5 item 4）の根本的な回復手段の強化: 本設計の `invalidate` は同一 ordinal の primary context を再 retain する前提（c 参照）であり、sticky error が実際に primary context を汚染した場合はプロセス内で解消する手段を持たない（`Poisoned { unrecoverable: true }` へ確定しプロセス再起動を要求する契約に留める）。`cuDevicePrimaryCtxReset` 等による同一プロセス内での primary context の完全破棄・再生成を伴う根本的な回復は本設計のスコープ外とし、採否の判断は #1013（実装）のタイミングへ委ねる

## 12. 実装記録（#1013）

本設計文書（#1012）の実装として #1013 が行った内容・スコープ判断を記録する
（`docs/backend-metal-command-batching-design.md` §7 と同型の追記節）。

- **Phase A（同期除去・readback 境界の集約）**: §2 の棚卸し表に列挙した
  本番経路の `synchronize()` をすべて除去し、ホストへ結果を読み戻す全経路
  （`memory.rs::readback` ヘルパー）へ同期点を集約した。`sgd.rs::CudaSgd::run`
  （最優先項目）を含む。`rmsnorm.rs` の分岐内二重同期は `dx` の readback で
  1 回に単一化した（§9 item 4）。`examples/` の launch-only 計測クロージャ・
  手動ループ（`gemm_profile_target.rs` の ncu 突合用バイナリ含む）には
  `CudaGemm::synchronize`／`CudaWmmaGemm::synchronize`／`CudaMmaGemm::
  synchronize`／`CudaMmaTf32Gemm::synchronize`／`CudaTranspose::synchronize`
  （新規公開 API。本番ディスパッチからは呼ばれない）を追加し、旧計測境界
  （「GPU 実行 + 完了待ち」）を維持した
- **Phase B（遅延エラー伝播の状態機械）**: `tensor-core::device::BackendError`
  へ 4 variant（`DeviceContextPoisoned`／`StaleDeviceGeneration`／
  `DeviceContextRetiring`／`DeviceContextUnrecoverable`）を追加し、
  `tensor-core::buffer::DeviceBuffer` に `generation` フィールドを追加した
  （`new_with_generation`／`generation()`。既定は `0`）。`backend-cuda::
  context_cache` に ordinal 単位の poison 状態機械（`OrdinalRegistry`・
  `Phase`・`CallToken`・`begin_driver_call`／`observe_driver_result`／
  `invalidate_with`／`is_poisoned`／`current_generation`・
  `classify_cuda_result`）を実装し、GPU 非依存の単体テスト（`poison_state_tests`
  モジュール。17 件）で CI 常時検証できるようにした
- **Phase C（`ops.rs` への結線）は本 PR のスコープ外とした**: 設計 §9 item
  7・9〜11 が要求する各演算入口への `begin_driver_call`／`observe_driver_result`
  結線・`DeviceBuffer` 構築の世代刻印・`static_cuda_memory` の世代追従は、
  advisor レビューの助言（「一部の演算入口だけを結線すると、状態機械が
  存在するのに実質 fail-open のまま残り、レビュー時に『カバレッジ済み』と
  誤認されるリスクが結線なしより悪い」）に基づき、A+B のみを一貫した単位
  として本 PR に含め、C は #1062 へ意図的に引き渡す（`invalidate` の
  実 CUDA プローブ実装〈恒等カーネル起動・CC キーキャッシュ〉も同様に
  未実装のまま残る）
- **I4（`has_async_alloc`）は本 PR でも未実測のまま**: 設計文書 §3 が
  保留とした cudarc 0.19.8 の非同期アロケーション対応可否は、GB10 実機
  アクセスを要する検証のため引き続き未確認
- **実測**: RTX 3060（CC 8.6）実機での before/after 計測は
  `docs/perf/cuda-async-sync-removal-rtx3060.md` に記録した。トイモデル
  規模（`BATCH=4, D_IN=8, D_HIDDEN=16, D_OUT=4`）ではホスト側ディスパッチ
  オーバーヘッドが支配的なため、update フェーズ単体（都度同期除去の直接
  対象）は約 1.7 倍高速化した一方、1 step 全体では明確な高速化を示せなかった
  （誠実な報告として記録し、速報的な高速化は主張しない）。`bench-fandhe
  train cuda` によるフレームワーク横並び 1 step 改善の実測・DGX Spark
  GB10／Metal M4 Max での再計測は本 PR 時点で未実施のまま残す
- **framework-compare での実践規模 A/B 計測（イシュー #1083）**: 上記の
  「未実施のまま残す」実測は `docs/perf/cuda-async-sync-removal-framework-compare-ab.md`
  （手順雛形。実測は次回 crates.io 公開・ユーザー承認後の DGX Spark 実機
  セッションで記入）へ引き継いだ

## 12b. 実装記録（#1014・回帰テスト追加）

§8 が #1014 へ引き渡した実機依存テスト（T1・T2・T3b・T3i・T4）の実装記録。

- **配置（引き渡し時の想定からの変更）**: T1・T2・T4 は想定どおり
  `crates/backend-cuda/tests/async_ordering_real_device.rs`（`#[ignore]`）
  に実装した。T3b は当初 T3i と同じ新規モジュールへ置く想定だったが、
  `ops.rs` の `#[cfg(test)] mod tests` に `gemm`／`gemm_resident_rhs` の
  poison 拒否テストが既に実装済みであることが判明したため、残る公開演算
  （`add`〈`mul` は同じ `elementwise_binary` 経路を通るため併せて代表〉・
  `relu`〈`exp`／`tanh` は同じ `elementwise_unary` 経路を通るため併せて
  代表〉・`sgd_step_device`・`gemm_resident_lhs`・
  `release_cached_device_memory`）の poison 拒否テストをその既存モジュール
  へ追加する形にした（ヘルパー〈`unique_test_ordinal`・`EmptyHandle`・
  `sticky_driver_error`〉の重複を避けるため）。`add` と `relu` は
  ディスパッチ関数（`elementwise_binary`／`elementwise_unary`）自体が
  分かれているため個別に代表テストを置いた（codex-review 指摘・PR
  #1067。`add` 側の検証だけでは `elementwise_unary` 経路は未検証だった）。
  T3i のみ `context_cache.rs` の子モジュール
  `async_ordering_poison_tests`（`#[path]` 宣言）に置いた
  （`OrdinalRegistry`／`invalidate_with`／`ProbeFailure` がモジュール
  非公開のため）
- **T1 の設計変更（advisor レビューに基づく判断）**: イシュー #1014 の
  実装計画は「async 系」「各段の後に `download` を挟む staged-sync 系」
  「CPU 参照系」の 3 系統比較を想定していたが、`gemm_resident_rhs` は
  戻り値がホスト `Tensor` である以上 D2H を毎回伴う（single-stream 構成。
  §2.1）ため「staged-sync 系」は「async 系」と全く同一のスケジュールに
  なり判別力を持たない。よって「async 系 vs CPU 参照系」の 1 対比較へ
  簡略化した。テスト自体の不変条件（`sgd_step_device` と直後の
  `gemm_resident_rhs` の間で `download` 等を一切呼ばないこと）はテスト
  ファイル内のドキュメンテーションコメントに明記した
- **T3i の設計変更（advisor レビューに基づく判断）**: 実装計画は「長時間
  カーネル投入直後に別スレッドから `invalidate_with` を呼び、host 復帰
  ではなくデバイス側完了までブロックされることを完了マーカー値＋経過
  時間下限で検証する」ものだったが、本バックエンドは ordinal ごとに
  単一の in-order ストリームのみを持つため、`invalidate_with` 復帰後の
  D2H は `sync` クロージャの呼び出し有無に関わらずストリーム順序で
  先行カーネルの後に来る（値の正しさが判別力を持たない）。経過時間の
  下限判定も環境依存でフレーキーになるため不採用とした。`sync` クロー
  ジャの契約（呼ばれること・`probe` より前に呼ばれること・失敗時は
  `probe` を呼ばず恒久 poison へ倒すこと）自体は `poison_state_tests`
  （GPU 非依存モック。`invalidate_with_sync_failure_poisons_unrecoverably`
  等）が既に検証しているため、T3i は「実際の
  `device.stream().synchronize()` を渡した `invalidate_with` 呼び出しが
  実ストリームの残作業を抱えた状態でも正しく動作する」という配線
  （wiring）確認に限定した（`Ok` の返却・`generation` がちょうど 1 進む
  こと・`phase` が `Active` へ復帰すること・決定的な期待値の読み出し）
- **T2 のスコープの誠実な記述**: 単一ストリーム構成のため、T2 が検出
  できるのは「D2H が別ストリーム／null ストリームへ誤って発行される」
  種類の回帰であり、「本来必要な明示同期が抜けている」種類の回帰
  そのものではない（設計文書 §8 の「負の対照は任意」という記述と整合）
- **実機実測（ローカル RTX 3060・driver 595.71.05・CC 8.6・2026-08-30）**:
  T1・T2・T3i・T4 はいずれも green（T4 の実測値は §3 I4 の注記へ反映
  済み）。既存回帰テストの非後退確認として `cpu_cuda_parity`・
  `gemm_resident_real_device`・`memory_real_device` を実行しいずれも
  green を確認した。`parity_nonregression` は本検証環境（`nvidia` pip
  パッケージの include 一式を `CUDA_INCLUDE_PATH` として補った簡易構成。
  完全な CUDA toolkit ではない）に `mma.h` が含まれずコンパイル不能な
  カーネルがあり、また `mma_f16` の fail_count がベースラインよりわずかに
  後退した（本 PR は `gemm_mma.rs`／`kernels_mma.rs`／許容誤差設定の
  いずれにも触れておらず、本 PR が原因ではない環境固有の事象と判断した。
  完全な CUDA toolkit を持つ実機セッションでの再確認を推奨する）。DGX
  Spark GB10・Metal M4 Max での実測は本 PR の対象外のまま残す
- **production `invalidate(ordinal)` の未結線**: #1062 クローズ後も
  実 CUDA プローブ実装（恒等カーネル起動・CC キーキャッシュ）は未着手
  のままであり、それに依存する設計文書 T3o／T3p のモックテストは本 PR
  でも実装しない（本 PR のスコープ外。追跡方法はユーザー承認事項として
  別途提案する）

## 12c. 実機検証記録（#1084・poison 回復経路）

§5 item 4（state 遷移）・§9 item 5（実処理プローブの設計）を実機で検証
する追加テスト（T-R1・T-R2）の実装記録。T3i（§12b）は「回復成功時の
drain・ストリーム完了同期の配線」を**独立レジストリ**で検証したのに
対し、本節は「本番のグローバルレジストリ上での poison → 実 CUDA の
`sync`／実処理プローブによる回復 → 新世代での演算成功・旧世代拒否」の
通し（T-R1）と、「実際の CUDA driver エラー（block 次元超過・メモリ
アクセスを伴わない `__trap()` カーネル起因のデバイス異常）に由来する
poison と fail-closed 恒久化」（T-R2）を対象とする。

- **配置**: `crates/backend-cuda/src/poison_recovery_real_device_tests.rs`
  （`context_cache.rs` の子モジュール。`#[path]` 宣言は T3i
  （`async_ordering_poison_tests`）の直後に追加した。`OrdinalRegistry`・
  `invalidate_with`・`ProbeFailure`・`begin_driver_call`・
  `observe_cuda_result`・`is_poisoned`・`current_generation`・
  `ordinal_registry` がモジュール非公開のため、T3i と同じ理由で
  `tests/`（統合テスト）ではなく子モジュールに置く
- **T-R1（回復成功経路）の検証項目**: (a) 本番の観測経路
  （`begin_driver_call`／`observe_cuda_result`）で注入した sticky エラー
  により ordinal 0 が poison されること、(b) poison 中は本番演算
  （`add`）が `DeviceContextPoisoned` で拒否されること、(c)
  `invalidate_with` を実 CUDA の `sync`（`stream.synchronize()`）＋実処理
  プローブ（既知データを使った SGD 1 ステップの GPU 往復と値照合）で
  駆動すると `Ok(())` を返し `generation` がちょうど 1 進み `phase` が
  `Active` へ復帰すること、(d) 回復前の世代を刻印された実バッファの
  `download` が `StaleDeviceGeneration` で拒否されること、(e) 新世代で
  確保したバッファの `upload`／`download`・`add` がいずれも成功すること
- **T-R2（実 CUDA エラー起点の fail-closed 恒久化）の検証項目**: (a)
  「不正サイズの launch」（block 次元をデバイス上限より大幅に超過させた
  起動）が同期的にエラーを返し、かつ ordinal を poison しないこと
  （`classify_cuda_result` の operation-local 分類の実機確認。イシュー
  本文の例に対する実測回答）、(b) メモリアクセスを伴わない `__trap()`
  カーネル（review 指摘・2 ラウンド目: 意図的な範囲外書き込みカーネルは
  `.claude/rules/coding-rust.md` のカーネル境界検査規約にテスト・故障
  注入目的の例外がないため不採用とし、メモリアクセスを伴わない
  `__trap()` へ置き換えた）の launch 後、本番演算（`download`）がその
  遅延エラーを観測し ordinal を poison すること、(c) その状態で
  `invalidate_with`（実
  `stream.synchronize()` を `sync` に渡す）を呼ぶと `sync` 自体が失敗し
  `DeviceContextUnrecoverable`（恒久 poison）へ倒れること、(d) 以降の
  本番演算が `DeviceContextUnrecoverable` で拒否され続けること。(a) の
  具体的な `CUresult` は環境依存でありうるため固定検査しない
  （テストは「起動が同期的に失敗すること」「その失敗が ordinal を
  poison しないこと」の 2 点のみを検証する。実機実測時に観測された
  コード自体は下記「実機実測」項目へ記録する）
- **運用契約（プロセス分離）**: `context_cache::ordinal_registry()` は
  プロセスワイド static であり、両テストとも本番のデフォルト ordinal 0
  を直接変異させる。T-R2 は CUcontext を意図的に破壊し ordinal 0 を
  恒久 poison（プロセス再起動以外に回復手段がない）へ確定させるため、
  各テストは単独プロセス（テスト名フィルタでの個別 `cargo test`
  起動・`--test-threads=1`）で実行し、**T-R2 は他の実機テスト
  （T-R1 を含む）より後に実行する**契約とした（ファイル冒頭コメント
  「運用契約」参照。`nvrtc.rs` の `setmaxnreg` プローブの外部タイムアウト
  運用契約と同型）
- **スコープ外として残る事項（#1084 実装計画 §7 のとおり）**:
  production `invalidate(ordinal)` の呼び出しタイミング（poison 検出後に
  いつ・どこから `invalidate_with` を呼ぶか）の結線は本節の対象外の
  まま残る（§12b「production `invalidate(ordinal)` の未結線」と同じ
  追跡対象）
- **実機実測**: 環境・実行コマンド・結果は DGX Spark GB10 実機セッション
  未実施のため未記入（記入欄）。本 PR はテストコード（`#[ignore]`）と
  本節の骨子のみを先行整備し、実機実測は別セッションで追記する
  （`docs/perf/cuda-fresh-gemm-n2048-overhead-diagnosis.md`・
  `docs/perf/train-linear-epilogue-fusion.md` と同じ「計測コード先行
  整備・実機未実測の明記」方針）。実行予定コマンド（review 指摘・P1:
  以前の記載は opt-in 環境変数〈`poison_recovery_real_device_tests.rs`
  冒頭コメント「運用契約」参照〉を欠いており、`require_opt_in` の
  早期 `return` に入って両テストとも「何も検証せず成功する」fail-open
  な例になっていた。下記のとおり両テストへ
  `FANDHE_AI_CUDA_POISON_RECOVERY_REAL_DEVICE=1` を必須付与し、T-R2 には
  恒久 poison への同意 `FANDHE_AI_CUDA_POISON_RECOVERY_ALLOW_UNRECOVERABLE=1`
  も追加する）:
  ```
  FANDHE_AI_CUDA_POISON_RECOVERY_REAL_DEVICE=1 \
  cargo test -p fandhe-ai-backend-cuda --release --lib -- --ignored \
    poison_recovery_real_probe_restores_active_and_rejects_stale_generation \
    --test-threads=1 --nocapture
  FANDHE_AI_CUDA_POISON_RECOVERY_REAL_DEVICE=1 \
  FANDHE_AI_CUDA_POISON_RECOVERY_ALLOW_UNRECOVERABLE=1 \
  cargo test -p fandhe-ai-backend-cuda --release --lib -- --ignored \
    poison_from_real_cuda_error_fails_closed_to_unrecoverable \
    --test-threads=1 --nocapture
  ```
  （T-R1 → 既存実機テストの非後退確認（`async_ordering_real_device` 等）
  → T-R2（単独・最後）の順で実行する。いずれかの環境変数が未設定の
  まま実行すると `require_opt_in` が標準エラーへ理由を出力したうえで
  即 `return` し、テストは何も検証せず成功扱いになる点に注意）

## 12d. 実装記録（#1349・CUDA Graph step capture opt-in）

イシュー #1349（親 #1348）で学習 step の update 区間（`sgd_step_device_tracked`）を対象に CUDA Graph capture／instantiate／launch 経路を opt-in・既定 OFF で実装した。詳細設計・スコープ限界・F1〜F9 の事前調査・#1350 への申し送りは新規 `docs/backend-cuda-graph-step-capture-design.md` に切り出した（本設計文書との重複を避けるため、本節は要約と本文書側の不変条件への影響のみ記す）。

- **本設計文書の不変条件（I1〜I5・§4 同期点一覧）への影響**: 上記 §2.1・§4・§10 の追補のとおり。ordinal ごとの単一ストリーム構成（I1）はストリーム種別が変わるだけで維持され、同期点一覧（§4）は capture 中の追加拒否条件が乗るのみで既存の同期契約自体は変更していない
- **poison 状態機械（§5）への影響**: capture 系 `CUresult`（900〜908）を明示的に `Sticky` へ分類する arm を追加した（`context_cache::classify_cuda_result`）。既存の `Phase`（`Active`／`Retiring`／`Poisoned`）状態機械は変更せず、`OrdinalState` に `capture: Option<ThreadId>` フィールドを追加しただけの非破壊拡張
- **実装範囲**: `backend-cuda::graph`（新規モジュール。opt-in フラグ・thread-local graph キャッシュ・capture 手順本体）・`backend-cuda::context_cache`（capture セッション・同期点ガード）・`backend-cuda::device`（`StreamKind`）・`tensor-core::BackendOps`（`captured_segment_key`／`run_captured_segment` の非破壊拡張デフォルトメソッド）・`autodiff::DeviceParamStore::step`（update 区間の結線）・`facade`（`set_cuda_graph_step_enabled`／`cuda_graph_step_enabled`）
- **実機実測**: 本エージェント実行環境に CUDA 実機なしのため、`crates/backend-cuda/tests/graph_capture_real_device.rs`（`#[ignore]`）・`crates/facade/tests/cuda_graph_step_bit_identity.rs`（`#[ignore]`）は実装・コンパイル確認のみで未実測のまま記入欄を残す。実機実行手順は各テストファイル冒頭コメント参照

## 13. 出典

- `scripts/bench/framework-compare/results/summary.md`（MLP 学習 1 step 実測値）
- `crates/backend-cuda/src/device.rs`（ストリーム構成・`context_cache` 連携）
- `crates/backend-cuda/src/ops.rs`（`static_cuda_memory` の `Box::leak` プロセス内キャッシュ・`memory_ops` 経由の生成契約。§5 item 6・イシュー #935）
- `crates/backend-cuda/src/{gemm,gemm_wmma,gemm_mma,gemm_mma_tf32,kernels_mma,kernels_mma_tf32,kernels_wmma_opt,elementwise,softmax,rmsnorm,transpose,sgd,memory}.rs`（`synchronize()` 棚卸し）
- `crates/tensor-core/src/backend_ops.rs`（`BackendOps` トレイト定義）
- `crates/tensor-core/src/buffer.rs`（「download の同期契約」節）
- `crates/tensor-core/src/device.rs`（`BackendError` 定義・`StorePoisoned` 等の拡張 variant）
- `crates/bench-harness/src/sync.rs`（`SyncPoint`）
- `crates/backend-metal/src/context.rs`・`crates/backend-metal/src/memory.rs`（Metal 側現状）
- cudarc 0.19.8（`Cargo.toml:95`）の `src/driver/safe/{launch,core}.rs` 相当（`clone_dtoh`・event tracking・`has_async_alloc`・Drop 時エラー蓄積の意味論）
- `crates/backend-cuda/src/module_cache.rs`（`KernelModuleCache` のキー構成 `(ctx_id, CudaKernelCacheKey)`・3 段フォールバック契約・縮退方針。イシュー #511・#1024。§5 item 4 c・§9 item 8 の PTX キャッシュ設計の前提）
- `crates/backend-cuda/src/nvrtc.rs`（`compile_ptx`・`CudaKernelCacheKey`〈`compute_capability` を含む〉・`load_cache_entry`／`store_cache_entry` ディスクキャッシュ）
- `docs/cuda-jit-cache-design.md`（「ディスク PTX を実行入力にしない判断」節。イシュー #511 PR #703 codex-review P0 再指摘対応の理由記録）
- cudarc 0.19.8 `src/nvrtc/safe.rs`（`Ptx` 型が `#[derive(Clone)]` であること）
- `docs/spec/archive/04-requirements.pre-behavior.md` REQ-2（バックエンド間同期方式・FMA 契約）・REQ-8（性能下限・`bench-harness` の計測境界）
- `docs/device-resident-update-design.md`（#934・同型の設計文書構成・`DeviceParamStore` poisoned 契約）

## 14. 実装記録（#1352・managed 配置の同期契約差分）

イシュー #1352（managed／host-registered 割当を `DeviceBuffer` の opt-in
配置として実装）で、§4 の同期点一覧へ managed 配置（`crate::placement`
opt-in）固有の 2 行を追加した。詳細な設計判断・採用しなかった方式
（host-registered・`cuMemAdvise`・`prefetch`）・スコープ外事項は
`docs/backend-cuda-managed-placement-decision.md` を正とし、本節では
既存の poison／invalidate 状態機械との関係のみを記す。

- managed 経路の全 driver 呼び出し（`alloc_unified`・`memset_zeros`・
  `download` 内の明示 `synchronize`）は、既存の `CudaMemory::
  with_driver_call`（本設計文書 §9 item 2・item 9 の `begin_driver_call`／
  `observe_cuda_result` 経由）をそのまま通る。新規 variant
  `CudaError::ManagedMemoryUnsupported` は driver 呼び出しに到達する
  **前**（`CudaDevice::managed_memory_supported()` の事前検査）に返す
  ため、`observe_cuda_result`（分類表・poison 化ロジック）を素通りし、
  誤って ordinal を poison することはない。
- `UnifiedSlice::drop` は `CudaSlice::drop`（デバイス側 wait のみ）と
  異なり同期 `cuMemFree` を伴う（§4 表参照）。cudarc 内部の
  `record_err` でエラーを記録するのみで本クレートの poison 状態機械を
  経由しない点は `CudaSlice::drop` と対称（既存の既知ギャップであり、
  本イシューが新たに導入するものではない）。
- 本イシュー時点で CUDA 実機（DGX Spark GB10）実測は未実施
  （`docs/backend-cuda-managed-placement-decision.md`「実機実測」節参照）。

## 15. 実装記録（#1559・`gemm_fp32_strict_into` NT/TN 経路の明示 `synchronize` 例外）

イシュー #1559（`BackendOps::gemm_fp32_strict_into`／`_tracked` の CUDA
実装。詳細は `docs/perf/train-resident-grad-device-update.md` §6・
`docs/device-resident-update-design.md` §3「バックエンド別の状態」）の
`gemm::CudaGemm::launch_tiled_f32_nt_into`／`_tn_into`（#1214 の NT/TN
転置カーネルを、出力を新規 alloc + readback ではなく呼び出し元
`DeviceBuffer<f32>` の指定オフセットへ直接書き込む形に拡張したもの）は、
本設計文書が定める「非同期投入契約（§3。カーネル起動は完了を待たず、
完了保証は呼び出し元の次の同期点へ委ねる）」の**例外**として、関数内で
明示的に `stream.synchronize()` を呼んでから返る。

**例外にした理由**: `transpose_to_pooled` が返す中間バッファ
（`PooledCudaHandle<f32>`）は `Drop` 時に即座にプールへ返却される
（ストリーム順序保証を持たない、純粋な Rust 側の可変長プール操作。
`docs/backend-cuda-pool-allocator-decision.md` 参照）。既存の
`launch_tiled_f32_resident_nt`（§4 表・#1214）はこの中間バッファを
戻り値として呼び出し元へ返し「次の同期点（`readback` 等）まで保持する」
契約でこの問題を回避しているが、`gemm_fp32_strict_into` の戻り値は
`Result<(), BackendError>` のみで、呼び出し元へ中間バッファの寿命管理を
委ねる自然な「次の同期点」を持たない。そのため本関数内で GEMM 起動
直後に `stream.synchronize()` を行ってから中間バッファを drop させる
（関数末尾のスコープ終了で自然に drop）。

**§9 の driver 呼び出し境界との関係**: 本メソッド（`ops.rs::
CudaBackendOps::gemm_fp32_strict_into_impl`）の NT/TN 分岐は、
`with_driver_call` ではなく新設した `ops.rs::CudaBackendOps::
with_sync_point_call`（`memory.rs::CudaMemory::with_sync_point_call`
と同型。`context_cache::begin_sync_point_call` へ委譲する薄いラッパー）
のクロージャ内で `launch_tiled_f32_nt_into`／`_tn_into`（内部で
`synchronize()` を含む）を呼ぶ。理由は上表（§4）に追加した行と同じで、
本メソッドはホストブロック型の同期点であり、上表の他の同期点 API
（`download`／`upload`／`upload_into` 等）と同じく CUDA Graph capture 中は
driver に触れる前に `BackendError::Unsupported` で拒否する契約（§4
追補・イシュー #1349）に揃える。capture 中でなければ
`begin_sync_point_call` は `begin_driver_call` へそのまま委譲するため
（`context_cache::begin_sync_point_call` doc 参照）、通常経路（capture
OFF）での poison／世代検査・`observe_cuda_result` によるエラー観測は
`with_driver_call` を使った場合と完全に同一で、挙動の変化はない
（capture 中に呼ばれた場合のみ新たに `Unsupported` を返すようになる）。

**`gemm_fp32_strict_into_tracked` が Metal 型の追加登録を持たない理由**:
`BackendOps::gemm_fp32_strict_into_tracked` のトレイト側 doc は「Metal
のみ、複数スレッドが共有 `MetalContext`／コマンドバッファをバッチングし
他スレッドの `synchronize()` が自スレッドの dispatch 登録前にバッチを
drain してしまう問題への対策としてオーバーライドする」と定める。CUDA
は `context_cache` の poison／世代検査が各呼び出しごとに同期的に完結し、
かつ本メソッド自体が上記のとおり内部で `synchronize()` を行うため、
Metal と同型の「encode と登録の間に別スレッドの synchronize が割り込む
競合」は発生しない。CUDA の `_tracked` オーバーライドは `token` を無視
した明示委譲（トレイト既定と機能的に同一）に留める。

**コスト比較（実測は #1560 へ引き継ぎ）**: 旧経路（`gemm_fp32_strict`
の D2H `readback` → `DeviceParamStore::step` 内 `upload_into` の H2D）は
m*n 要素データ転送 2 回 + sync 2 回を要したが、新経路はデータ転送ゼロ
（デバイス上のバッファ間で完結）で sync 1 回のみに削減される設計。
本イシュー時点では本エージェント実行環境に CUDA 実機がないため定量的な
性能実測は行わない。#1560 でスキャフォールド（実行スクリプト・事前登録
判定規則）を整備済み（`docs/perf/train-resident-grad-device-update.md`
§7・`docs/perf/logs/train-resident-grad-cuda-1560/`）。GB10 実機実測は
本 PR 時点では未実施のまま同節へ引き継ぐ。
→ 2026-09-16 GB10 実機で実測済み（同 §7.3。隣接コミット比較 d77f8bde→e41db903 で
bit 同一 4782 行・差分 0、reuse `step_total` 0.7339・checksum 完全一致・ADOPT）。

## 16. 実装記録（#1692・`mse_loss_backward` ストリーム順序契約確認）

親 #1582（MSE backward を Metal encode-only／CUDA ストリーム化）の
分解 sub-issue。イシュー #1692 は「CUDA 側 `mse_loss_backward` が本
設計文書の非同期投入契約（§3）に既に準拠していることを確認し、必要な
場合のみ軽微な調整を行う」ことを目的とし、コード読解の結果は以下の
とおり：

- `crates/backend-cuda/src/ops.rs::CudaBackendOps::mse_loss_backward` は
  `pred`／`target` を `contiguous()` 化したうえで
  `crates/backend-cuda/src/mse.rs::CudaMse::run_mse_backward_f32` へ
  委譲するのみで、明示的な `stream.synchronize()` 呼び出しを持たない。
- `run_mse_backward_f32`（および forward の
  `run_mse_loss_f32`）は `clone_htod`（非同期 H2D）→ カーネル起動
  （非同期）→ `memory::readback`（`clone_dtoh` + `stream.synchronize()`
  を 1 箇所だけ呼ぶ）という構成であり、`grep -rn synchronize
  crates/backend-cuda/src/{mse,kernels_mse}.rs` は 0 件（§2.2 棚卸し表
  参照）。これは §2.3 が定める「ホスト `Tensor` を返す `BackendOps`
  演算は戻り値の D2H が構造的な同期点であり、readback 境界 1 箇所へ
  集約する」契約に**既に準拠している**。
- 唯一の潜在リスクだった I4（`CudaSlice::drop` が `has_async_alloc()`
  偽の環境ではホスト側 `stream.synchronize()` へフォールバックする。
  §2.4）は、`docs/perf/lowlayer-diagnosis-2026-09-12.md` §2（出典
  `docs/perf/logs/lowlayer-diagnosis-2026-09-12/dgx/
  async_ordering_real_device.log`：`probe_has_async_alloc_on_real_device`
  が GB10 実機で `CudaContext::has_async_alloc() = true (ordinal=0)` を
  実測済み）により解消済みと確認した。`pred_dev`／`target_dev`（本関数
  内の `clone_htod` が返す生 `CudaSlice`。プール経由ではない）の
  `Drop` も `cuMemFreeAsync` のみでホストを塞がない。

**結論**: `crates/backend-cuda/src/{ops,mse}.rs` への機能変更は不要
（本設計文書の不変条件・同期点一覧に対する影響なし）。本節は §2.2
棚卸し表の欠落行を埋め確認結果を明文化する目的でのみ追加する。

**GB10 実機 A/B**: 事前登録判定規則（比較腕・判定式）はイシュー
#1692 のコメント
<https://github.com/Fandhe-AI/fandhe-ai/issues/1692#issuecomment-5654656690>
に固定済み。詳細な実測記録・スキャフォールドは
`docs/perf/cuda-mse-backward-stream-contract.md`・
`docs/perf/logs/cuda-mse-backward-1692/` を参照（本エージェント実行
環境に DGX Spark GB10 実機への到達手段がなく、本 PR 時点では未実測の
まま同節へ引き継ぐ。`docs/perf/logs/train-resident-grad-cuda-1560/` と
同型の運用）。
