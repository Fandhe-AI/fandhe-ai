# Metal コマンドバッファ共有と同期境界の設計

対応 Issue: #1016（イシューツリー #1015 の設計担当子イシュー）。
ツリー位置: #1008 → #1007 → #1015「複数 dispatch を 1 コマンドバッファにまとめ
`waitUntilCompleted` をホスト実体化時のみにする」→ 本文書（設計）／#1017（実装）。

**スコープ宣言**: 本文書は設計・契約の記述のみを行う。`crates/**` のコードは
変更しない。実装は #1017 が本文書の設計に基づいて行う。

**CUDA 側との対応関係**: 「1.3 の設計と同一契約」として参照される CUDA 側の
非同期実行設計は #1011（親）／#1012 が担当するが、本文書の執筆時点で #1012 の
成果物（`docs/backend-cuda-async-execution-design.md` 相当）は main にも
リモートブランチにも存在しない（`git ls-remote`・`gh pr list` で確認済み）。
そのため本文書は #1012 に依存せず、Metal 側の実装事実（現行コード）から契約を
自立して定義する。§3.8 の CUDA 対応表は現行 `backend-cuda` の実装（`stream`
API・`synchronize()` 呼び出し箇所）を根拠にしたものであり、#1012 がマージされ
次第、両文書の用語・境界を突き合わせて相互参照を追記する（forward reference）。

## §0 位置づけ・スコープ

- 本文書は #1015 ツリーの第 1 段（設計）。実装は #1017 が担当する。
- 本文書が確定するのは「どこでコマンドバッファ／エンコーダを共有してよいか」
  「どこで `waitUntilCompleted` に相当する同期を必ず挟むか」という契約であり、
  具体的な Rust API のシグネチャは #3.2 に「案」として示すが最終決定は #1017 が
  実装しながら行う。
- 実機（Apple Silicon Metal）でのベンチマーク実測は本 PR の対象外。§4 の効果
  測定欄は Mac セッションでの記入待ちとして空欄のまま残す（推定値で埋めない）。
- 数値一致複合判定（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）・カーネルの
  手動境界検査（REQ-8）・許容誤差・依存バージョン固定は一切変更しない。

## §1 背景・実測根拠

現行 Metal バックエンドは「演算 1 回 = コマンドバッファ 1 個 + コンピュート
エンコーダ 1 個 + `commit()` + `waitUntilCompleted()` + status 検査」の完全同期
実行である（`crates/backend-metal/src/context.rs:150-179` `MetalContext::
dispatch_sync`）。この固定費がボトルネックであることは以下で実測済み。

- `docs/perf/device-resident-update-bench.md` §3〜§4: デバイス常駐パラメータ
  更新（`DeviceParamStore::step`）が update フェーズ単体で cpu 比 約 132〜152
  倍遅い。原因は「コマンドバッファ生成・commit・完了待ちのディスパッチ単位
  あたり固定費 × パラメータ数」と分析されている（改善実装自体は同文書では
  スコープ外として記録）。
- `docs/perf/metal-fixed-overhead-diagnosis.md` §1: Metal GEMM の実行時間が
  サイズに依らず約 5 ms に張り付く。MLP 1 step あたり GEMM 呼び出しは 6 回
  発生するため、この固定費が積み上がる。
- `scripts/bench/framework-compare/results/summary.md`（環境 5・Apple M4
  Max・macOS）(b')「MLP 学習（デバイス常駐パラメータ更新モード）」表: metal
  の train は fresh 中央値 19.699 ms に対し reuse 中央値 20.381 ms（fresh/reuse
  比 0.97 倍。**reuse が速くなっていない**）。同文書の「環境 5 の備考」は
  この原因を「`register_resident_leaves` が毎 step 全パラメータを D2H
  download する経路が reuse でも残存する（#954 申し送り）」と記録しており、
  本イシューが対象とする「演算ごとの `waitUntilCompleted`」はこの残存コスト
  の構成要素の一つである。本文書はこの数値を「改善前の実測基準点」として
  引用するに留め、コマンドバッファ共有単独でどこまで縮むかは実機計測（§4）
  に委ねる。

## §2 現状整理（コードから確定できる事実）

### 2.1 `dispatch_sync` の手順

`MetalContext::dispatch_sync`（`crates/backend-metal/src/context.rs:150-174`）
は以下を 1 呼び出しごとに行う。

1. `autoreleasepool` で囲む（Cocoa アプリの周囲 pool が存在しない Rust バイナリ
   で `commandBuffer()`／`computeCommandEncoder()` の autoreleased オブジェクト
   がプロセス寿命分蓄積するのを防ぐため。同ファイルの doc コメント参照）。
2. `queue.commandBuffer()` → `computeCommandEncoder()` を新規生成。
3. 呼び出し元クロージャで dispatch を積む（`encode(&encoder)`）。
4. `endEncoding()` → `commit()` → `waitUntilCompleted()`。
5. `cmd_buf.status() == MTLCommandBufferStatus::Error` を検査し、エラーなら
   `MetalError::CommandBufferExecutionFailed { message }` を返す（`commit()`
   自体は成功を返すだけで GPU 側の fault・OOM・discarded work を検知しない
   ため、この status 検査を省くと出力バッファの古い／不完全な内容を読む
   無言の数値誤りにつながる、と doc コメントに明記されている）。

呼び出し点は `crates/backend-metal/src/gemm.rs:731,849,979,1042,1172,1187`・
`elementwise.rs:140,163`・`sgd.rs:126`・`rmsnorm.rs:210`・`softmax.rs:142`
の計 11 箇所（`grep -n dispatch_sync` で確認。実装時に再確認すること）。

**§4.2 の Mac セッション記入時点（2026-08-31・HEAD）での再カウント（レビュー
指摘対応）**: 上記 11 箇所の列挙は #1017 着手前時点のものであり、以下の
2 点で HEAD とは既に乖離している。(1) `sgd.rs` は #1017 実装後
`dispatch_sync` を経由せず `ctx.encode` を直接呼ぶ（`token: None` の場合の
み `MetalSgd::run` 内で `ctx.synchronize()` を追加で呼ぶ。`sgd.rs:150,171`。
`grep -n '\.dispatch_sync(' crates/backend-metal/src/sgd.rs` は 0 件）ため、
そもそも「11 箇所」に `sgd.rs` を含めるのは #1017 以降誤り。(2) #1078
（MSE loss reduction 融合）で `mse.rs` に新規 `dispatch_sync` 呼び出し
（3 箇所）が追加されている。`grep -n '\.dispatch_sync(' crates/backend-metal/
src/*.rs`（2026-08-31 実測）による HEAD 時点の実件数は
`gemm.rs:780,906,1077,1207,1270,1406,1421`（7 箇所）・
`elementwise.rs:143,169`（2 箇所）・`mse.rs:132,145,184`（3 箇所）・
`rmsnorm.rs:216`（1 箇所）・`softmax.rs:145`（1 箇所）の**計 14 箇所**
（`sgd.rs` は含まれない）。§4.2 はこの HEAD 時点の実件数を根拠とする。

### 2.2 非常駐経路はホスト実体化を挟む

`ops.rs::gemm`（`crates/backend-metal/src/ops.rs:303-334`）・`elementwise.rs::
run_binary` 系は「ホストスライス入力 → `MetalBuffer::new_with_data`（H2D 相当）
→ dispatch → `download`/`read_to_vec`（D2H 相当）→ `Tensor` 返却」という構造の
ため、**演算 1 回ごとにホスト実体化が構造的に発生する**。したがってバッチ化の
一次的な受益者は device-resident 経路（`ops.rs::sgd_step_device` →
`DeviceParamStore::step`。パラメータ数分ループしてバックエンドを呼ぶ。
`crates/autodiff/src/optim/device_store.rs`）であり、forward 側の常駐化
（別イシュー #1022 と紐づく想定）が入るまで GEMM 経路単体の受益は限定的で
ある。§4 の効果測定はこの前提を踏まえて解釈する。

### 2.3 コンテキストはプロセスワイド singleton

`context_cache::cached_context()`（`crates/backend-metal/src/context_cache.
rs:111-124`）は `OnceLock<Mutex<Option<Arc<MetalContext>>>>` によるプロセス
内キャッシュで、`Arc<MetalContext>` を複数スレッドから共有する（`Send + Sync`
を `assert_send_sync` で静的検証。同ファイル 88-98 行）。コマンドバッファの
バッチ状態を `MetalContext` に持たせる場合、内部可変性（`Mutex`）が必須になる
（複数スレッドが同時に同一 `MetalContext` を使いうるため）。

### 2.4 バッファは `StorageModeShared` 固定・同期を前提にした実装

`MetalBuffer` は `StorageModeShared`（CPU/GPU 共有メモリ）で確保している
（`crates/backend-metal/src/buffer.rs:88,104`。PoC-v2-4 実測に基づく判断が
同ファイル冒頭コメントに記録されている）。`MetalMemory::download`
（`crates/backend-metal/src/memory.rs:299`）はホストデータ確定を返り値の契約
とし、実装は内部で `download_inner`（同 269 行）を呼ぶだけで **明示的な同期
呼び出しを含まない**。これは「呼び出しに先立つ `dispatch_sync` が既に
`waitUntilCompleted` 済みだから安全」という**現状の暗黙の前提の上に成立して
いる**。同様に `PoolZeroFill::zero_fill`（同 324-325 行。`fandhe_ai_tensor_core::
pool::PoolZeroFill` の実装）は CPU 側からバッファへ直接書き込む処理であり、
これもホスト書き込みハザードの発生点である。**バッチ化してエンコーダをまたぐ
非同期実行にした瞬間、この前提が崩れる**。これが本設計の核心の課題である。

### 2.5 `Tape` と `DeviceParamStore` の寿命

`Tape`（`crates/autodiff/src/tape.rs:219-`）はステップごとに新規生成・破棄
される運用（同ファイル「学習ループでの運用」節）。一方 `DeviceParamStore`
（`crates/autodiff/src/optim/device_store.rs`）は `Tape` と独立した寿命で
パラメータ・velocity バッファをデバイス上に常駐させ、`poisoned` 状態機械
（`sgd_step_device` の実行時エラー後に遷移し、以降 `step`／`sync_to_host`／
`register_resident_leaves`／`snapshot_resident_leaves` を `BackendError::
StorePoisoned` で拒否する。同ファイル冒頭コメント）を持つ。バッチ化後の
エラー伝播（§3.7）はこの既存の poisoned 契約を土台にする。

## §3 設計（design decisions）

### 3.1 用語（CUDA 側と共有する語彙）

| 用語 | 意味 |
| --- | --- |
| 投入（encode） | エンコーダへ dispatch を積む操作。非同期。呼び出しはブロックしない |
| flush | 開いているエンコーダを `endEncoding()` し、コマンドバッファを `commit()` する。**完了は待たない** |
| 同期点（synchronize） | flush 済みでなければ flush したうえで `waitUntilCompleted()` を呼び、`status` を検査する。完了後に復帰する |
| ホスト実体化 | ホストがデバイス側の計算結果を読む操作全般（`read_to_vec`・`download`・`to_tensor` 等） |

CUDA 側で対応する語彙は §3.8 の対応表を参照。

### 3.2 共有単位と API 案（#1017 が実装する形）

`MetalContext` に「開いているバッチ」（open batch）の状態を追加する。

- 内容: 現在のコマンドバッファ・現在のコンピュートエンコーダ・投入済み op の
  ラベル列（エラー時の診断用）・そのバッチが参照する in-flight `MetalBuffer`
  の保持列・**そのバッチへ dispatch を投入した呼び出し元が登録する共有失敗
  トークン列（影響トークン登録。§3.7 (2) のエラー伝播が同期呼び出し元の同一性
  に依らず対象へ届くようにするための登録先）**。トークンの型は
  `tensor-core`（`crates/tensor-core`）が定義するバックエンド非依存の共有
  失敗セル（案: `DispatchFailureCell`。`Arc<Mutex<Option<BackendError>>>`
  相当。`clone()` は `Arc` の複製のみで軽量）とし、`backend-metal` はこの
  トークンを「`set()` できる不透明な共有ハンドル」としてのみ扱う。
  **`backend-metal` が `autodiff::DeviceParamStore` 型そのもの（`Weak`
  参照を含む）を保持・import することはない**（AGENTS.md「クレート境界の
  維持」。`autodiff` は `tensor-core` に依存するが `tensor-core`／
  `backend-metal` は `autodiff` を知らないという既存の依存方向を維持し、
  `backend-metal → autodiff` の逆依存／循環を作らない。旧案〈本節初版〉は
  `Batch` に `Weak<DeviceParamStore>` を持たせる設計だったが、レビュー指摘
  により本節の共有トークン方式へ改める）。
- 影響トークン登録の呼び出し規約: `sgd_step_device`（`autodiff` 側）は
  自身が保持する `DispatchFailureCell` を `clone()`（`Arc` 複製）して batch
  へ `encode` する際に渡し、バッチの登録列へ追加する（同一バッチへ複数
  トークンが登録されうる。バッチはどのコンテキスト呼び出し経路〈
  `synchronize()` の明示呼び出し・別スレッドの `download`／
  `sgd_step_device` が誘発する暗黙 flush 等〉で完了処理されても、登録済みの
  全トークンへ `set()` できる状態を保つ）。`DeviceParamStore` 自体は値として
  返され `Arc` で包まれていない（`facade::compat::Sequential::
  init_device_param_store` の戻り値。§2.5）ため `Weak<DeviceParamStore>` は
  構築できないが、共有トークンは `DeviceParamStore` 本体とは独立に発行する
  小さな `Arc` セルであるためこの制約に影響されない（`DeviceParamStore` が
  先に drop されてもトークンだけが `Batch` 側に残るだけで誰も読まなくなり
  実害がない。旧案「ストアが先に drop された場合は無視する」と同じ安全側の
  帰結を `Weak` なしで得る）。ポイズン遷移そのもの（`poisoned` フィールドへ
  の書き込み）は `backend-metal` は一切行わない。`backend-metal` が行うのは
  登録済みトークンへの `set()`（§3.7 (2)）のみであり、`poisoned` へ遷移
  させる判断とその実行は `DeviceParamStore` 自身（`autodiff` クレート内）が
  次回の `check_not_poisoned()` 呼び出し時に自分のトークンを検査して行う
  （下記 §3.7 (2) 改訂）。
- 保持方法: `Mutex<Option<Batch>>`（§2.3 の `Arc<MetalContext>` 複数スレッド
  共有契約と整合させるため）。
- `encode(label, |encoder| ...) -> Result<(), MetalError>`: open batch が
  無ければ新規に `commandBuffer()`／`computeCommandEncoder()` を生成してから
  クロージャを呼ぶ。ある場合はそのエンコーダへ積み増す。**呼び出しは
  待たない**。
- `flush(&self) -> Result<(), MetalError>`: 開いている場合のみ `endEncoding()`
  → `commit()` を行い、open batch を「未完了だが投入済み」の状態にする。
  Metal のコマンドバッファは一度 `commit()` すると再利用できない仕様のため、
  flush 後に新規 `encode` が呼ばれた場合は新しいコマンドバッファを生成する。
- `synchronize(&self) -> Result<(), MetalError>`: `flush()` → 直近でコミット
  した（複数あれば全ての未完了）コマンドバッファに対し `waitUntilCompleted()`
  → `status() == Error` ならバッチ内の op ラベル列を含めて
  `MetalError::CommandBufferExecutionFailed { message }` を返す（どの演算で
  失敗したかを診断メッセージから失わないようにする。既存の `dispatch_sync`
  の status 検査契約〈§2.1〉を拡張し、単一 dispatch から「バッチ内の複数
  dispatch のどれか」に一般化する）。
- `dispatch_sync` は `encode` + `synchronize` を組み合わせた薄いラッパーとして
  温存する。既存呼び出し元（PoC-v2-4 実測に基づく「ホスト転送を伴わない完了
  待ち」の計測境界）との互換性、および既存の数値一致回帰テストの不変を保つ
  ため、シグネチャ・戻り値の意味は変えない。
- エンコーダの dispatch type は既定（serial）を使う。同一エンコーダ内の
  dispatch は投入順に実行され、先行 dispatch の書き込みは後続 dispatch から
  可視という Metal の serial エンコーダの契約をそのまま利用する（`Concurrent`
  dispatch type とメモリバリアの明示制御は §5 で不採用と判断）。
- `MetalContext` は単一 `MTLCommandQueue` をプロセスワイド singleton として
  持つ（§2.3）ことを不変条件とする。同一 queue に commit したコマンドバッファ
  同士の実行順序は commit 順（in-order queue）で保証される。これは CUDA の
  単一ストリームによる in-order 実行契約と同型であり（§3.8）、複数
  `MTLCommandQueue`・`MTLEvent`／`MTLSharedEvent` によるクロスキュー同期は
  導入しない（`objc2-metal =0.3.2` に API 自体は存在するが、単一 queue で
  順序が閉じているため不要。§5(b)）。

### 3.3 エンコーダ・コマンドバッファの寿命

open batch は以下のいずれかで閉じる。

1. 明示的な同期点への到達（`synchronize()` 呼び出し、または `dispatch_sync`
   経由）。
2. 明示的な `flush()` 呼び出し（完了を待たずにコマンドキューへ投入したい
   場合。例えば複数の独立した部分グラフを investing してから 1 回だけ待つ、
   といった用途を #1017 が必要とすれば使う）。
3. `MetalContext` の drop 時: drop 実装で必ず `synchronize()` 相当を呼び、
   未完了の GPU work をプロセス終了・コンテキスト破棄後に残さない
   （`Arc<MetalContext>` はプロセスワイド singleton のため通常は drop されない
   が、テストでの明示的な破棄・将来のマルチデバイス対応に備えて契約として
   明記する）。
4. バッチ内 dispatch 数の安全弁上限（無限にエンコーダへ積み続けてコマンド
   バッファが肥大化するのを防ぐ）。具体的な上限値は #1017 の実装時に決定する
   （本文書では「上限を設ける」ことのみを契約として確定する）。

`autoreleasepool` はクロージャの字句スコープでのみ開始・終了できる（objc2
の API 契約）ため、「バッチ生成〜synchronize まで 1 pool を開いたまま保持
する」設計は採用できない。現行の「1 dispatch ごとに 1 pool」は維持せず、
代わりに `encode`／`flush`／`synchronize` の**各呼び出しをそれぞれ個別の
短命 `autoreleasepool` で囲む**設計に改める（呼び出し 1 回 = pool 1 回。
バッチをまたいで pool を持ち越さない）。

複数の `encode` 呼び出し・その後の `synchronize` にまたがって生存させる
必要があるオブジェクト（open batch が保持するコマンドバッファ・エンコーダ・
in-flight バッファ・§3.2 の共有失敗トークン `DispatchFailureCell`）は、生成した
`autoreleasepool` クロージャの内側で `Retained`（objc2 の所有権保持型）へ
変換したうえで `Batch` 構造体のフィールドとして pool の外（`encode` 呼び出し
自体の戻り値経由）へ持ち出し、次回以降の `encode`／`flush`／`synchronize`
呼び出し（＝別の pool）からはその `Retained` 経由でのみ参照する。これにより
「オブジェクトの寿命は個々の呼び出しの pool スコープを超えて `Batch` が
所有する」「pool 自体は各呼び出しの字句スコープに閉じる」の両方を矛盾なく
満たす（`autoreleasepool` は既定でスコープ終了時にプール内の autoreleased
オブジェクトを解放するため、persist させたいオブジェクトを暗黙のスコープ
依存にしない）。

### 3.4 バッファ寿命・再利用契約

Metal の `commandBuffer()` はリソースを retain する既定の動作のため、GPU
側からの参照自体は安全である。問題は **ホスト側からのアクセス**である。

契約: **in-flight のバッチが参照しうる `MetalBuffer` へのホスト読み書き
（`read_to_vec`・`zero_fill`・`contents()` の直接書き込み・`new_with_data`
によるプール再利用）は、必ず `synchronize()` を経由してから行う。**

個別バッファ単位の依存追跡（このバッファはこのコマンドバッファでしか参照
されていない、といった細粒度の判定）は行わない。ホストアクセスが発生する
たびにバッチ全体を同期する、過剰同期側（安全側）の設計に倒す。これは
§2.4 で述べた「暗黙の前提」を明示化したうえで、バッチ化後も安全性を維持する
ための最小の変更である。

演算内の一時バッファ（`a_buf`／`b_buf`／`c_buf` 等、GEMM・elementwise 各
関数がローカルに確保するバッファ）は、現行の「関数スコープで生存し
`dispatch_sync` の同期完了まで生きていることが保証される」契約から、
「バッチの in-flight 保持列に登録され、そのバッチが `synchronize()` される
まで解放されない」契約へ置き換える。

`PooledMemory`（`docs/memory-pool-design.md`・別イシュー #1018 が担当する
メモリプール）との関係: `zero_fill` は上記の通り同期点として扱う。メモリ
プールの導入後もこの契約（ゼロ埋めはホスト書き込みであり同期を要する）は
変更しない。

**#1099 追記**: 上記は `fandhe_ai_tensor_core::pool::PooledMemory<
MetalMemory>`（`memory.rs::PoolZeroFill for MetalMemory::zero_fill`）を
指しており、この経路は無変更のまま維持する。一方、`crate::pool::
MetalAllocator`（`buffer.rs::alloc_zeroed_pooled`／`alloc_uninit_pooled`
経由。`ops.rs` の GEMM／MSE 出力バッファ確保が使う、実際に本イシューが
問題視した経路）は、#1021 の pending-return 不変条件によりフリーリスト
上のバッファが常に GPU 未参照であることが構造的に保証されるため、
`synchronize()` を経由せずに「ホスト書き込み前に GPU 完了を待つ」という
一般契約を満たせることが判明し、`synchronize()` を除去した。証明・実測
は §8 を参照。

### 3.5 同期点一覧（受け入れ条件 (a)）

| API / 契機 | 種別 | 理由 | CUDA 対応（§3.8） |
| --- | --- | --- | --- |
| `MetalMemory::download`（`MemoryOps::download` の全バックエンド共通契約「復帰時点でホストデータ確定」。`crates/tensor-core/src/buffer.rs` 「download の同期契約」節） | 暗黙 | ホスト実体化 | `CudaMemory::download_inner` の `clone_dtoh` 後 `stream.synchronize()`（`crates/backend-cuda/src/memory.rs:255-280`） |
| `MetalBuffer::read_to_vec`／`HalfBuffer::read_to_vec` | 明示（呼び出し元が同期済みであることを保証する経路に限定するか、`synchronize` を内包するかは #1017 で選択） | ホスト実体化 | 同上 |
| 非常駐 op（`gemm`／`add`／`mul`／`relu`／`exp`／`tanh`／`gemm_bias_act`／`run_fused_*` 等）の `Tensor` 返却 | 暗黙（構造的） | §2.2 の通り現状は演算ごとにホスト実体化する構造のため同期点になる。将来の forward 常駐化（別イシュー）で解消されうる | カーネル起動直後の readback パターンと同型 |
| `DeviceParamStore::sync_to_host`／`register_resident_leaves`（download を伴う）／`predict_resident` の `to_tensor` | 明示 | ホスト実体化 | 同上 |
| `PoolZeroFill::zero_fill` | 明示 | ホスト書き込み（§2.4・§3.4） | 該当なし（CUDA は zero-fill を GPU 側カーネルまたは `cuMemsetD32Async` で行う想定。本文書では確定させない） |
| `MetalContext` drop | 明示 | 未完了 GPU work を残さない（§3.3 (3)） | コンテキスト破棄時の `stream.synchronize()` 相当 |
| テスト・ベンチの計測境界（`dispatch_sync`／`synchronize`） | 明示 | spec の計測プロトコル（正本 `docs/spec/archive/04-requirements.pre-behavior.md` の性能計測境界の定義）と一致させる | 同型 |

**同期点にしないもの**: `sgd_step_device` の各呼び出し（encode のみで
synchronize しない。`DeviceParamStore::step` がパラメータ数分ループする際に
毎回待つと本イシューの目的〈固定費の削減〉が達成できないため）・`Tape` の
drop（`Tape` は計算グラフのノード管理のみを担い GPU リソースを直接持たない
ため同期対象外）・`flush()` 単体（完了を待たない操作として定義しているため）。

### 3.6 unified memory 下の可視性保証（受け入れ条件 (b)）

`StorageModeShared` は CPU と GPU が同一物理メモリを参照する（Apple Silicon
の unified memory アーキテクチャ。`crates/backend-metal/src/buffer.rs` 冒頭
コメント参照）。可視性の方向ごとに保証が異なる。

- **ホスト→GPU**: `commit()` より前に完了しているホスト側の書き込みは、
  同じバッファを参照する dispatch から可視である。`didModifyRange` の呼び出し
  は `StorageModeManaged`（Intel Mac 等）専用の契約であり、Apple Silicon の
  `StorageModeShared` では不要（`MTLResourceOptions::StorageModeManaged` は
  本リポジトリでは使用しない。§2.4 の採用理由と同じ）。
- **GPU→ホスト**: コマンドバッファの `status` が `Completed` に到達した後に
  のみ可視性が保証される。`commit()` 後・完了前にホストが同一バッファを
  読む、または上書きすることは未定義動作（データ競合）であり、§3.4 の契約
  （ホストアクセスは必ず `synchronize()` を経由する）で fail-closed に禁止
  する。
- `StorageModePrivate` + blit によるステージングは、`crates/backend-metal/
  src/buffer.rs` の既存の不採用判断（PoC-v2-4 実測に基づく `StorageModeShared`
  採用）を維持し、本設計でも変更しない。
- 複数スレッドからの利用: `Arc<MetalContext>` の open batch 状態は
  `Mutex`（§3.2）で直列化する。`synchronize()` はグローバル（呼び出し時点で
  その `MetalContext` が保持する全ての未完了バッチを対象とする）に倒し、
  スレッドごとの部分同期は行わない（過剰同期側の設計。§3.4 と同じ判断軸）。
  異なる `Tape`（学習ステップ）をまたぐ実行順序も、単一 `MTLCommandQueue` の
  commit 順によって保証される。

### 3.7 エラー伝播

遅延検出（`synchronize()` 時に初めて GPU 側のエラーが判明する）を前提とし、
以下の契約とする。

1. エラーが判明した時点で、そのバッチに含まれていた全ての dispatch の出力を
   **無効とみなす**（バッチ内のどの dispatch が実際に失敗要因かを個別に
   切り分けない。診断のためラベル列はエラーメッセージに含める。§3.2）。
2. `DeviceParamStore` の poison 遷移は、**`backend-metal` 側が直接行わず、
   `DeviceParamStore` 自身（`autodiff` クレート内）が §3.2 の共有失敗
   トークン（`DispatchFailureCell`）を検査して自己遷移する**ことで行う。
   `backend-metal` 側の役割は、エラーを検出した `synchronize()` 呼び出し
   （呼び出し元が `DeviceParamStore::step`・別スレッドの `download`・
   `MetalContext` drop のいずれであっても同一処理）が、そのバッチに登録
   された全てのトークンへ `set(err)` することのみに限定する（`tensor-core`
   が定義する型への操作であり、`autodiff::DeviceParamStore` の内部状態には
   一切触れない。§3.2 の「クレート境界の維持」）。`DeviceParamStore` 側は
   `check_not_poisoned()`（`step`／`sync_to_host`／`register_resident_leaves`
   ／`snapshot_resident_leaves` の共通入口）の先頭で自分のトークンを検査し、
   `set()` 済みであれば `poisoned` フィールドへ遷移させたうえで
   `BackendError::StorePoisoned` を返す。これにより、ストア自身が後から
   自発的に `synchronize()` を呼んで初めて poison されるのではなく、
   同一 `MetalContext` を共有する別スレッド・別 API のホスト実体化が先に
   synchronize してバッチのエラーを消費した場合でも、元の `DeviceParamStore`
   は「他者の synchronize」に依存せず自分のトークン経由で poison される
   （fail-closed の維持。対称なホスト実体化が一切発生しない経路 — バッチが
   登録したトークン全てに対応するストアが以降 `step`／`download`／
   `synchronize` を呼ばないまま放置される場合 — についても、次回いずれかの
   API 呼び出し時に §3.5 の暗黙・明示同期点を経由して同じバッチの status を
   再検査し、未消費のままだったエラーを遅延なく該当トークンへ伝播する。
   すなわちバッチの status 検査結果はバッチ側で一度確定させたら破棄せず、
   `Batch` が保持する `Result` としてキャッシュし、登録トークンが増える限り
   再送可能にする）。
   `poisoned` フィールドは現状 `bool`（内部可変性なし）だが、
   `sync_to_host`／`snapshot_resident_leaves` は `&self` で
   `check_not_poisoned()` を呼ぶ（§2.5 のとおり `step`／
   `register_resident_leaves` は `&mut self`）ため、自己遷移を実装するには
   `poisoned` を `Cell<bool>`（または同等の内部可変性）へ、`DispatchFailureCell`
   自体を保持するフィールドを追加する変更が `autodiff` 側に必要になる。
   いずれも `autodiff` クレート内で完結する変更であり、`backend-metal` 側の
   変更を要しない。
   これは既存の `StorePoisoned` 状態機械（§2.5・`.claude/rules/security.md`
   A08「部分的に更新されたデバイス側パラメータをそのまま学習継続・推論に
   使わせない」）の拡張であり、新しい状態を追加するものではない。
3. `BackendOps`（`crates/tensor-core/src/backend_ops.rs:122`）へ非破壊的な
   拡張として `synchronize(&self) -> Result<(), BackendError>`（デフォルト
   実装 `Ok(())`。CPU は no-op、CUDA は `stream.synchronize()`、Metal は
   本文書の `synchronize()`）を追加する案を、**CUDA 側 #1012 と要整合の
   共有契約案**として提示する。採否・最終シグネチャは #1012／#1017 の内容が
   揃った時点で main が判断する（本文書では「案」に留め、確定させない）。

### 3.8 CUDA 契約との対応表

| Metal | CUDA | 差分 |
| --- | --- | --- |
| `MTLCommandQueue`（単一 queue） | CUDA stream | 同型（in-order 実行契約） |
| `encode`（dispatch をエンコーダへ積む） | kernel `launch` | 同型（非同期投入） |
| `flush`（`endEncoding` + `commit`。待たない） | （CUDA には明示的な flush 概念はなく、stream への投入自体が非同期） | Metal はコマンドバッファ単位の commit が必要な点が異なる |
| `synchronize`（flush + `waitUntilCompleted` + status 検査） | `stream.synchronize()` | 同型の同期点 |
| `synchronize` 後の `read_to_vec`（コピー不要） | `clone_dtoh` + `stream.synchronize()`（`crates/backend-cuda/src/memory.rs:255-280`） | Metal は `StorageModeShared`（UMA）のためデバイス→ホストの明示コピーが不要。CUDA は `cuMemcpyDtoHAsync` による明示コピーが必要 |
| `status() == Error` | sticky context error（CUDA のエラーはコンテキスト全体に波及し以降の呼び出しも失敗し続けうる） | Metal のコマンドバッファエラーはそのコマンドバッファに閉じており、次のコマンドバッファは独立して実行できる点が異なる |
| （§3.7 (3) の `BackendOps::synchronize` 案） | 該当 API 未定（#1012 待ち） | forward reference |

## §4 期待効果と実機計測計画（Mac セッション記入欄）

**実測日・環境**: 2026-08-31・Apple M4 Max（macOS）。HEAD（#1017 実装
反映済み）でビルド・計測。計測は release ビルド（`cargo build --release`）
後に実施した。

### 4.1 計測境界の注意（比較の前提）

`scripts/bench/framework-compare/bench-fandhe`（`fandhe-ai =0.4.0` の
crates.io ピン。`.claude/rules/deps-policy.md` の第 9 区分）は本ワーク
ツリーの改善前コードしか計測できないため、以下の 2 種類の計測を分離した
（タスク指示・本文書冒頭の指示どおり実測前の推定値は記載しない）。

1. **#1017 の効果を隔離するマイクロベンチ**（HEAD 上・同一プロセス内で
   バッチ化前後の 2 経路を横並び計測。他の性能改善コミットの影響を
   受けない）。
2. **HEAD 絶対値としての MLP 学習 1 step 計測**（`bench-fandhe --task
   train --mode reuse` と同一モデル形状・シード・step 数・warmup 数の
   プロトコルを HEAD の `facade` crate（path 依存）で再現。crates.io
   0.4.0 基準点との比較は「#1017 単独の delta」ではなく「#1017 を含む
   HEAD までの全改善コミットの累積 delta」である点を明記する）。

### 4.2 コマンドバッファ生成数・`waitUntilCompleted` 呼び出し回数

**再カウントの方法（codex-review PR #1097 P2 是正・2026-08-31 再実測）**:
前版は「GEMM 6 + SGD 1 = 7 回」という不完全な内訳から「境界で 1 組だけ
統合され 7→6」と静的に導出していたが、実測ベンチ（§4.4・
`mnist_scale_train_reuse_bench.rs` の 1 step）は `MseLoss::forward`／
`backward` も実行しており、Metal の `mse_loss`／`mse_loss_backward`
（`crates/backend-metal/src/mse.rs` の `dispatch_sync` 呼び出し 3 箇所・
132/145/184 行）を経由する。これが「7 回」に含まれていなかった。本節は
一時的な実行時カウンタ（`MetalContext::encode`／`synchronize` に
`AtomicUsize` を追加し、ラベル列も記録）を `context.rs`・
`crates/facade/tests/`（一時ファイル）へ**一時的に**追加し、実際の
reuse ループ 1 step を計測してから、計装を `git checkout` で完全に revert
した（本番コードへは計装を残していない。以下の数値はその実測ログを
根拠とする）。

**実測結果（steady-state・3 step warmup 後、単独 1 step と 10 step
平均の両方で一致。2026-08-31・M4 Max）**:

| 指標 | 実測値（1 step あたり） |
| --- | --- |
| `encode()` 呼び出し総数（= 個々のディスパッチ数） | **9**（10 step 平均でも 9.000 と完全一致） |
| 実際に生成されたコマンドバッファ数 | **9**（`encode()` 呼び出し数と完全一致） |
| `waitUntilCompleted()` 呼び出し数 | **9**（10 step 平均） |
| バッチあたりの dispatch 数（`BatchMeta::dispatch_count()`） | 全 9 バッチとも **1**（`batch_state.rs:55`） |

単独 1 step のラベル列は `["dispatch_sync" ×8, "sgd_step_f32" ×1]`
（`dispatch_sync` は `gemm.rs`／`elementwise.rs`／`mse.rs` の
`ctx.dispatch_sync` ラッパーが常に同一の文字列リテラルを渡すため
〈`context.rs:317` 付近の `self.encode("dispatch_sync", ...)`〉、ラベル
だけでは呼び出し元まで判別できない）。内訳は構造的に次のとおりと推定
される: forward の Linear1（`gemm_resident_rhs`。`ops.rs:571-` が既定実装
で呼ぶ `dispatch_strided_bias_act_prepared`）1 回 + forward の ReLU
（`elementwise.rs`）1 回 + forward の Linear2（`gemm_resident_rhs`）1 回
+ MSE forward（`mse.rs:132,145` の 2 段リダクション）2 回 + MSE
backward（`mse.rs:184`）1 回 + backward 側の resident GEMM 系呼び出し
（`gemm_resident_lhs`〈`ops.rs:777`〉等）2 回 = 8 回、に `sgd_step_f32`
（SGD tracked encode。`sgd.rs:150`）1 回を加えた計 9 回。この内訳の各
呼び出し元までの厳密な対応は、ラベルが区別できないため実測ログのみ
からは確定できない（総数 9 とバッチサイズ分布が全 1 であることが
主張の核心であり、個別呼び出し元の対応は補助的な推定に留める）。

**なぜ #1017 のバッチ化が全く発現しないか（file:line 根拠）**: 9 個の
バッチがいずれも dispatch 数 1（＝マージなし）だった理由は、GEMM・MSE
の出力バッファがプール経由の **zero-on-reuse** 確保
（`mem.alloc_zeroed(...)`。`crates/backend-metal/src/ops.rs:674`
〈`gemm_resident_rhs` の `c_dev_buf`〉・`ops.rs:777`
〈`gemm_resident_lhs`〉・`ops.rs:1114`〈別の resident GEMM 経路〉）で
確保されており、`SizeClassPool` がフリーリストの再利用バッファを返す際
（`crates/backend-metal/src/pool.rs:329,343-358`）、`zero_on_reuse ==
true` なら **`self.context.synchronize()` を無条件に呼んでからゼロ
クリアする**契約になっているため（「前利用者のバイト残留を防ぐため」。
`pool.rs:345-347` のコメント参照）。この `synchronize()` は当該 GEMM／
MSE 呼び出し自身の `dispatch_sync`（＝ `encode()` + `synchronize()`）が
走る**前**に発生する。したがって、直前の op（前 step の
`sgd_step_device_tracked` が残した未 flush バッチを含む）がまだ open の
ままであっても、次の GEMM／MSE 呼び出しの出力バッファ確保時点で
プール由来の `synchronize()` が先に走り、open batch を flush してしまう
——結果として当該 GEMM／MSE 自身の `encode()` が呼ばれる頃には常に
`slots.open.is_none()` であり、**マージの機会自体が構造的に発生しない**
（steady-state な MLP 学習では GEMM 出力サイズが毎 step 同一のため、
2 step 目以降はほぼ確実にプールのフリーリストが命中し、この
`synchronize()` が毎回発火する）。

- `sgd_step_device`（`token: None`。§3.7 (3) の非バッチ契約）は
  変更前・変更後とも「`encode` 直後に `ctx.synchronize()`」を維持
  （`ops.rs:375-390`・`sgd.rs` doc コメント）。無変更。
- `sgd_step_device_tracked`（`token: Some`）は #1017 で `encode` のみを
  行い、その場では待たない契約へ変更された（`context.rs::encode`）。
  `DeviceParamStore::step` は #1023（#1017 以前）で既にパラメータ数に
  依らず 1 回の起動へ集約済み（`device_store.rs:43-44`）であるため、
  reuse ループの 1 step あたりの `sgd_step_device_tracked` 呼び出しは
  常に **1 回**。
- **結論（実測により訂正）**: 上記のプール由来 `synchronize()` の介在に
  より、`sgd_step_device_tracked` が「待たない」契約になったこと自体は、
  **現行の MLP reuse 学習ループにおいてコマンドバッファ数・
  `waitUntilCompleted()` 呼び出し数を 1 つも削減しない**（実測: 9 回→
  9 回、削減率 0%）。#1017 が変えるのは、SGD 起動の完了待ちが「起動直後
  の専用ブロッキング待機」から「次の GEMM／MSE 呼び出しが自身の出力
  バッファをプールから再利用する際に副次的に要求する `synchronize()`
  への遅延」へ移った、という点のみであり、コマンドバッファ・wait の
  **回数**そのものへの寄与は本ワークロードでは実測上ゼロである。
  §4.3 のマイクロベンチ（GEMM／MSE のようなプール確保を挟まず
  `sgd_step_device_tracked` だけを連続投入する）が示す高速化は、この
  「プール確保が介在しない」特殊条件下でのみ現れる上限効果であり、
  実際の学習ループでは発現しないことを本節の実測が示す。

### 4.3 マイクロベンチ: #1017 の効果を隔離した計測（HEAD・新規追加）

`crates/backend-metal/tests/command_batching_bench.rs`
（`command_batching_micro_bench_untracked_vs_tracked`）で、同一 shape
（要素数 1024）・同一パラメータ／勾配バッファに対し、非バッチ経路
（`sgd_step_device`。呼び出しごとに同期）とバッチ経路
（`sgd_step_device_tracked`。100 回連続 `encode` の後に 1 回だけ
`download` で同期）を 100 回連続更新× 5 trial の中央値で比較した。
**各 trial で非バッチ経路とバッチ経路の最終パラメータ（`download` の
戻り値）を REQ-2 の統一複合判定（相対誤差 1e-3 未満 または 絶対誤差
1e-5 未満）で突き合わせ、一致を確認したうえで時間を採用する**
（codex-review PR #1097 P2 是正。初版はバッチ経路の `download` 結果を
破棄しており 100 回更新の反映を未検証のまま計測していた）。

| 経路 | 100 回連続更新の中央値（Q1〜Q3） |
| --- | --- |
| 非バッチ（`sgd_step_device`。#1017 以前の `sgd_step_device_tracked` デフォルト委譲と同一の同期契約） | 12.129 ms（10.446〜13.435 ms） |
| バッチ（`sgd_step_device_tracked`。#1017） | 0.718 ms（0.705〜0.751 ms） |

speedup 約 16.9 倍（`tracked_faster=true`。5 trial とも数値一致検証
green）。これは #1017 が導入した「`encode` の連続投入 + 単一の遅延同期」
機構そのものの効果を、他の性能改善コミットと混同せず HEAD 上で単独に
隔離した計測である。**§4.2（実測により訂正済み）で確認したとおり、
現行の MLP reuse 学習ループでは GEMM／MSE 出力のプール確保
（zero-on-reuse）が毎 dispatch ごとに `synchronize()` を強制するため、
この約 17 倍のマージ効果は発現しない**（実測: MLP 1 step あたりの
コマンドバッファ・wait 回数削減は 0%。§4.2）。本節の数値は「GEMM／MSE
のようなプール確保を挟まない、`sgd_step_device_tracked` の連続投入」と
いう狭い条件下での #1017 機構自体の上限効果を示す指標であり、実際の
MLP 1 step の短縮への直接的寄与ではない。

### 4.4 HEAD 絶対値: MLP 学習 1 step（MNIST 規模 2 層 MLP・train・reuse）

`crates/facade/tests/mnist_scale_train_reuse_bench.rs`
（`mnist_scale_train_fresh_vs_reuse_metal`）で、`bench-fandhe` と同一の
モデル形状（`BATCH=64`／`D_IN=784`／`D_HIDDEN=256`／`D_OUT=10`）・
乱数シード・`TRAIN_STEPS=100`／`TRAIN_WARMUP=20`（先頭 20 step を捨て
残り 80 step の median/Q1/Q3 を取る、`bench-fandhe` と同一境界の 1 実行）
のプロトコルを HEAD の `facade` crate（path 依存）で再現した。**計測
境界の訂正（codex-review PR #1097 P1 是正）**: 初版は上記 1 実行の外側に
追加の全量 warmup 実行（`run_fresh`／`run_reuse` の破棄呼び出し）を
挟んでおり `bench-fandhe` と計測境界が異なっていた。本版はこの追加
warmup を削除し、`bench-fandhe` と同一境界の 1 実行を 5 trial 独立に
繰り返し、各実行の median をさらに中央値化した（各実行内の先頭 20 step
が `bench-fandhe` と同じ役割の warmup を兼ねる）。**数値検証（同 PR
P2 是正）**: `bench-fandhe` と同じく最終 step の loss の有限性、reuse
では終端同期後のパラメータ個数・全要素有限性を検証し、いずれかが破れた
場合は計測結果を採用せず失敗させる契約にした（初版は loss を読み捨て、
同期後パラメータも未検査だった）。

| | fresh（ホスト経由 SGD） | reuse（デバイス常駐 SGD） | reuse/fresh |
| --- | --- | --- | --- |
| HEAD（本実測。M4 Max。5 trial 中央値） | 19.070 ms（19.043〜20.405 ms） | 9.485 ms（9.358〜9.533 ms） | 2.011 倍高速 |
| `fandhe-ai =0.4.0`（`results/summary.md` 環境 5 (b') 表。§1 引用） | 19.699 ms | 20.381 ms | 0.966 倍（reuse が遅い） |

**境界差の明記（§4.1）**: 上段（HEAD）と下段（0.4.0）は計測対象コード
のバージョンが異なる。HEAD の reuse 9.485 ms は #1017 単独の効果ではなく、
0.4.0 以降にマージされた性能改善コミット群（#1013・#1023・#1028・
#1043〜#1047・#1044・#1078〜#1082 等。冒頭コメント参照）を累積した結果
であり、§4.3 のマイクロベンチが #1017 単独の delta を担う。

### 4.5 #1015 受け入れ条件の充足判定

受け入れ条件「改善が見られること、かつ既存の数値一致 parity テストが
green のまま」を以下のとおり判定する。

- **改善**: (a) HEAD 絶対値として reuse が 0.4.0 の 20.381 ms から
  9.485 ms へ改善し、かつ 0.4.0 で発生していた「reuse が fresh より
  遅い」逆転（0.966 倍）が解消され reuse が fresh の 2.011 倍高速に
  なった（§4.4。ただし累積 delta であり #1017 単独の寄与ではない）。
  (b) #1017 が導入したバッチ化機構そのものは、その機構を直接行使する
  経路（連続 `sgd_step_device_tracked` 呼び出し）において約 16.9 倍の
  高速化を示した（§4.3）。しかし §4.2 の実測（一時計装・revert 済み）
  により、**現行の MLP reuse 学習ループではこの機構が一切発現しない**
  ことが判明した: GEMM／MSE の出力バッファがプール経由の zero-on-reuse
  確保（`ops.rs:674,777,1114` の `mem.alloc_zeroed`）であり、プールの
  フリーリスト再利用が `pool.rs:329,343-358` の `self.context.
  synchronize()` を毎 dispatch ごとに強制するため、`sgd_step_device_
  tracked` が残す未 flush バッチは常にこの副次的な `synchronize()` で
  単独 flush され、後続 dispatch とマージする機会が構造的に存在しない
  （実測: 1 step あたりのコマンドバッファ・`waitUntilCompleted()`
  呼び出し数は 9 回のまま、削減率 0%）。したがって (a) の HEAD 絶対値
  改善は #1017 以外の性能改善コミット（§4.4 冒頭コメント参照）に
  ほぼ全面的に帰属し、**#1017 自身が本 MLP ワークロードの実行時間短縮に
  寄与した実測上の根拠は無い**点を正直に記録する。#1017 の効果が実際に
  現れうるのは、GEMM／MSE のような zero-on-reuse プール確保を挟まない
  経路（例: 複数パラメータの `sgd_step_device_tracked` を連続投入し
  最後にまとめて `download` する用途。§4.3 のマイクロベンチが示す条件）
  に限定される。
- **parity green**: `make test-ignored-metal`（`cargo test -p
  fandhe-ai-backend-metal --release -- --ignored --nocapture` 相当）
  を実行し、既存の実機依存テスト（`command_batching.rs` の #1017
  受け入れ条件 1〜4 を含む）・parity テスト（`sgd_device_parity.rs`・
  `cpu_metal_parity.rs`・`gemm_*_parity.rs`・`rmsnorm_parity.rs`・
  `softmax_parity.rs` 等）・`command_batching_bench.rs` の数値一致検証
  （§4.3）を含む全 31 個の `test result: ok`（failed 0）ブロックで完走
  したことを確認済み（2026-08-31 実測・codex-review PR #1097 の P1/P2
  是正後に再実測。内訳: lib unittests 1〈`src/lib.rs`〉+ `tests/*.rs`
  統合テスト 28 本〈本ファイル §4.3 の新規 `command_batching_bench.rs`
  を含む〉+ `[[example]]` の `test = true` 指定分 1〈`examples/
  gemm_splitk_shapes_bench.rs`。`Cargo.toml` コメント参照〉+ 末尾の
  `Doc-tests fandhe_ai_backend_metal` パス 1〈doctest 0 件〉= 31。
  `grep -c 'test result: ok'` と `grep -c '^running'` がいずれも 31 で
  一致することを実行ログから確認済み）。`cargo clippy --workspace
  --all-targets --all-features -- -D warnings` はネイティブ macOS ターゲット
  で exit 0（0 error）。Linux ターゲットでの dead_code 是正
  （`crates/facade/tests/mnist_scale_train_reuse_bench.rs` への
  `#![cfg(target_os = "macos")]` 追加）は `cargo check --target
  x86_64-unknown-linux-gnu -p fandhe-ai --tests` で当該ファイル由来の
  warning が 0 件になったことを確認済み（本 Mac に `x86_64-linux-gnu-gcc`
  クロスリンカが無いため `cargo clippy --workspace --target
  x86_64-unknown-linux-gnu` のフルビルドは再現不能。詳細は PR #1097
  対応コミットの報告を参照）。

## §5 代替案と採否

| 案 | 内容 | 採否 |
| --- | --- | --- |
| (a) | 演算ごとのコマンドバッファ + `waitUntilScheduled` のみで完了を待たない | 不採用。ホストからの可視性保証（§3.6）が得られない |
| (b) | 複数コマンドバッファを `MTLEvent`／`MTLSharedEvent` で連鎖させる | 不採用。単一 `MTLCommandQueue` の commit 順で順序保証が既に成立しており、クロスキュー同期の機構は不要（§3.2） |
| (c) | `MTLDispatchTypeConcurrent` + `memoryBarrierWithScope` による並列化 | 保留（スコープ外）。並列化の余地は将来課題として別イシュー提案の対象とする |
| (d) | `addCompletedHandler` によるコールバックベースの完了通知 | 保留。block FFI の呼び出しに伴う `unsafe` の増加に見合う利点が現時点では明確でない |
| (e) | `StorageModePrivate` + blit ステージング | 不採用（既存判断を維持。`crates/backend-metal/src/buffer.rs` 冒頭コメント） |

## §6 #1017 への引き渡し事項・#1012 との整合点・スコープ外

### 6.1 #1017 のテスト方針

実機依存テストは `#[ignore]` + `cfg(target_os = "macos")` の二重分離
（既存の `tests/sgd_device_parity.rs` 冒頭と同方針）を踏襲する。最低限含める
べきケース:

1. 同一バッチ内で A → B の依存がある dispatch（B が A の出力バッファを読む）
   の実行順序回帰（serial エンコーダの投入順実行契約が壊れていないことの
   確認）。
2. 複数パラメータに対する `sgd_step_device` の連続投入後の `sync_to_host`
   parity（既存の 100 step 累積判定パターンを流用し、許容誤差は変更しない）。
3. `synchronize` 時のエラーが（`backend-metal` が登録済みトークンへ
   `set()` した結果として）`DeviceParamStore` を次回の `check_not_poisoned()`
   呼び出し時に `poisoned` へ正しく自己遷移させること。加えて §3.7 (2) の
   共有失敗トークン登録契約を検証するケースとして、同一バッチへ `encode`
   した `DeviceParamStore` とは別の API（例: 別スレッドからの `download`）
   が先に synchronize してエラーを消費した場合でも、元の `DeviceParamStore`
   がトークン経由で poisoned へ遷移すること（呼び出し元の同一性に依らない
   ことの回帰確認）。
4. `dispatch_sync` 互換経路（既存呼び出し元を変更しない場合の後方互換）の
   既存 parity テストが不変であること。

Linux でも実行できる部分（バッチ状態機械のラベル列管理・投入数上限判定など
Metal API を直接呼ばない純粋なロジック）は `cfg(target_os = "macos")` の外側
のモジュールへ切り出すことを推奨する。

### 6.2 #1012 との整合点

#1012 マージ後に確認・追記すべき事項:

- §3.1 の用語（投入／flush／同期点／ホスト実体化）が CUDA 側の語彙と対応
  していること。
- §3.7 (3) の `BackendOps::synchronize` 案の採否・シグネチャ確定。
- §3.8 の対応表の記載内容が #1012 の記述と矛盾しないこと。

### 6.3 スコープ外（`out-of-scope-tracking.md` に従い記録のみ。起票はユーザー承認後）

- メモリプール本体の設計・実装（別イシュー #1018）。
- forward 経路の常駐化（別イシュー、#1022 と紐づく想定）。
- SGD の単一カーネル化（別イシュー、#1023 と紐づく想定）。
- `MTLDispatchTypeConcurrent` によるバッチ内並列化（§5(c)）。

## 7. 実装記録（#1017）

§0 で「最終決定は #1017 が行う」としていた事項の確定内容:

- **`Batch: Send`（§2.1）**: `unsafe impl Send for Batch`
  （`crates/backend-metal/src/context.rs`）を採用した。`Batch`
  （`cmd_buf`／`encoder`／`in_flight`／`tokens`）は `MetalContext::batch`
  （`Mutex<BatchSlots>`）のロック下でのみアクセスされ、`encode`／
  `flush`／`synchronize`／`Drop` の全経路がこの直列化を通る（Mutex に
  よる全アクセスの完全直列化）。§2.1 で検討した代替案（thread_local
  バッチ・個別コマンドバッファ即時 commit・`addCompletedHandler`）は
  いずれも不採用のまま（context.rs の SAFETY コメント参照）。
- **共有失敗トークンの経路（§3.7 (2)）**: `BackendOps` へ
  `sgd_step_device_tracked`（デフォルトメソッド。既定は
  `sgd_step_device` へ委譲。`crates/tensor-core/src/backend_ops.rs`）を
  追加する非破壊拡張を採用した。トークン
  （`fandhe_ai_tensor_core::DispatchFailureCell`。
  `crates/tensor-core/src/dispatch_failure.rs`）は `MetalContext::encode`
  と同一ロック区間でバッチへ登録する。「encode 後に別 API で登録」方式
  は不採用。
- **`BackendOps::synchronize`（§3.7 (3)）**: 本 PR では追加しない。
  `#1012`（CUDA 側）マージ後に main が trait 契約を判断する（§6.2 は
  未着手のまま残す）。
- **上限値**: `MAX_DISPATCHES_PER_BATCH = 256`
  （`crates/backend-metal/src/batch_state.rs`）。
- **同期点**: `memory.rs::download_inner`／`PoolZeroFill::zero_fill`・
  `MetalContext::Drop` に `synchronize()` を追加した（§3.5 の表どおり）。
  既存の `dispatch_sync` 呼び出し元（`gemm.rs`／`elementwise.rs`／
  `rmsnorm.rs`／`softmax.rs`）はシグネチャ・挙動とも無変更。
- **§4 実測**: 2026-08-31・Apple M4 Max 実機で実測済み（§4 参照）。
  `crates/backend-metal/tests/command_batching_bench.rs`
  （#1017 単独の効果を隔離するマイクロベンチ）・`crates/facade/tests/
  mnist_scale_train_reuse_bench.rs`（`bench-fandhe` 相当プロトコルの
  HEAD 絶対値計測）を新規追加した。`crates/backend-metal/tests/
  command_batching.rs` 冒頭コメント・`crates/facade/tests/
  device_param_store_bench.rs` の `legacy_vs_resident_per_step_metal`
  は正しさ検証・小規模ベンチの既存参照として引き続き有効。

### 7.1 #1550: dispatch 回数テスト 2 件の main 側 FAIL の切り分け

`main`（a87aac69 時点）実機実行で以下 2 件が FAIL していた事象の切り分け記録。

- **`command_batching_bench.rs::pool_reuse_interleaved_with_tracked_steps_preserves_batching`**:
  原因は数値・経路側ではなく**テスト分離不備**。同一バイナリ内の
  `command_batching_micro_bench_untracked_vs_tracked` と並列実行される
  と、両テストがプロセスワイド singleton `MetalContext` の診断カウンタ
  （`diag_encode_calls` 等）を共有してしまい、before/after 差分が汚染
  される（ファイル冒頭コメントに「`--test-threads=1` 必須」と書かれて
  いたが機構的な強制が無かった）。是正: 両テストの冒頭で
  プロセス内 `static Mutex<()>` ガード（`serialize_diagnostic_counter_tests()`。
  `crates/backend-metal/tests/gemm_splitk_auto_wiring.rs::
  RuntimeFlagGuard` と同型）を取得して直列化し、`--test-threads=1`
  なしの既定並列実行でも安全にした。
- **`mnist_scale_train_reuse_bench.rs::mnist_scale_train_reuse_metal_batch_counters`**:
  単独実行（`--exact --test-threads=1`）でも `encode_delta` が期待値 9
  ではなく 11 になる FAIL。`git bisect`（good=`6789a6b7`〈#1110〉・
  bad=`a87aac69`）で原因コミットを特定した結果、
  **`e8061f47`（#1223「VJP の `eval::matmul` 呼び出し 3 箇所を
  `BackendOps::gemm` 経由へ切り替える」）が first bad commit**と判明
  した。原因は `Op::LinearResident` の VJP（`d_weight`）が host CPU
  `eval::matmul`（Metal GPU dispatch ゼロ）から
  `BackendOps::gemm_fp32_strict` 経由の Metal GPU dispatch へ切り替
  わったこと。本 MLP（2 層）は L1・L2 各層で `d_weight` を 1 回ずつ
  計算するため、1 step あたり新規に 2 回の Metal GPU gemm dispatch が
  追加される（+2 encode）。Metal は `fill_resident_weight_grad`
  未実装（#1212 で CUDA/Metal ともスコープ外に据え置き）のため、この
  2 回の gemm 結果はホストへ `download` する必要があり、`download` が
  同期点として現在の open バッチを都度終端する。このため
  `command_buffer_delta`／`wait_delta` も同数（+2）増える
  （既存のバッチ化経路〈forward・SGD〉が分割されたわけではない。
  `dispatch_sync`／`gemm_bias_act_strided` の各ラベルの内訳を
  `ctx.encode` に一時的な `eprintln!` を仕込んで実機実測し確認済み。
  `e8061f47` 自体の時点では Metal 側 NT/TN 専用入口〈#1215〉が未実装
  のため 2 回とも `dispatch_sync`〈host round-trip〉経由、HEAD 時点
  〈#1215 適用後〉では `gemm_bias_act_strided`〈tracked encode +
  `mem.download`〉経由に変わっているが、追加の同期境界が生じる点は
  変わらない）。#1223 自体は CPU 実機で ADOPT 確定済み
  （`docs/perf/train-backward-gemm-wiring.md`）、Metal は #1215 の
  M4 Max 実機実測（`docs/perf/metal-gemm-vjp-transposed-entry.md`。
  train phases reuse step_total 1.109× 改善）で非後退が確認されている
  意図した経路変更と判断し、期待値を 9/8/8 から **11/10/10** へ更新
  した（コード側の是正は行っていない。cb/wait 増分を回収する方向の
  対応は #1212 の Metal 側 `fill_resident_weight_grad` 実装〈未着手〉
  へ引き継ぐ）。

### 7.2 #1555: `d_weight` GEMM の同期境界最適化

イシュー #1555 にて Metal 側の `BackendOps::gemm_fp32_strict_into` と
`MemoryOps::upload_into` を実装し、reuse 経路の weight 勾配をデバイス常駐 staging へ
直接書き込む結線により、`d_weight` GEMM の同期点が整理された。

`mnist_scale_train_reuse_metal_batch_counters` の実測値が以下のとおり更新:

| 指標 | before（#1099 直後） | after（#1555 実装後） | 変化 |
|---|---|---|---|
| `encode()` 呼び出し総数 | 11 | 11 | 不変 |
| コマンドバッファ生成数 | 10 | **9** | −1 |
| `waitUntilCompleted()` 呼び出し数 | 10 | **9** | −1 |

L1・L2 各層の `d_weight` GEMM（従来は host round-trip `dispatch_sync` 経由）が、
resident weight grad staging 直接書き込み経路へ切り替わったことにより、各層ごとの
GPU 完了待機が削減された。具体的には、2 層の `d_weight` 計算が従来は各々 GPU 完了を
待つ 2 つの同期点を生成していたが、これが bias 勾配 `upload_into` の防御的
synchronize 1 回に集約された。`d_input` の GEMM 同期は依然として残る（scope 外）。
（#1099 直後の 9/8/8 へは戻らない。§4 時点の最適構成を維持）

### 7.3 #1562: `d_input` 経路の同期境界の切り分け・定量化（測定タスク）

親イシュー #1557（#1555 引き継ぎ）配下の #1561「Metal `d_input` GEMM の
同期境界を回収する」の最初の子イシュー。§7.2 が「`d_input` の GEMM 同期は
依然として残る（scope 外）」と明記していたのを受け、本節は (1)
`d_input` の戻り値がどこで host 値として消費されるかのコード事実整理、
(2) `d_input` 由来の同期・download が backward 時間に占める割合の実機
定量化、(3) 回収案の比較を行う**測定・調査タスク**（本イシューの受け入れ
条件は「コード変更は無しでもよい」）。実装（案の実装・前後比較）は次の
子イシュー #1563 に分離する。

#### 7.3.1 コード事実整理

- `Op::LinearResident` の VJP（`crates/autodiff/src/grad.rs:279-289`）は
  `d_input` を無条件に計算する。`gemm_resident_lhs` の戻り値 `tmp`
  （デバイスから download 済みの host `Tensor<f32>`）を `transpose2d`
  した `d_input` を `contributions`（`(NodeId, Tensor<f32>)` のペア）
  として返す。
- `Tape::backward_impl`（`crates/autodiff/src/backward.rs:148,180,237`）
  は `grads: Vec<Option<Tensor<f32>>>` という**host 専用**のストレージで
  勾配を保持し、逆順走査の各ステップで `grads[id].clone()` を次ノードの
  `upstream`（`&Tensor<f32>`）として `grad::vjp` へ渡す。`accumulate` も
  `crate::eval::add`（host CPU 実装）で合算する。つまり
  `Gradients`／`backward_impl` のデータ構造自体が host `Tensor<f32>`
  専用であり、`DeviceBuffer` をそのまま次ノードへ受け渡す経路は現状
  存在しない。
- Metal 実装 `MetalBackendOps::gemm_resident_lhs`
  （`crates/backend-metal/src/ops.rs:1322-1421`）は GPU dispatch
  （`dispatch_strided_bias_act_prepared`）の直後に
  `mem.download(&c_dev_buf)` を呼び、`MetalMemory::download`
  （`crates/backend-metal/src/memory.rs`）が `self.context.synchronize()`
  → `read_to_vec()` を実行する。**呼び出しごとに 1 回の GPU 完了待ち
  （`waitUntilCompleted`）を伴う**。
- 2 層 MLP（`D_IN=784, D_HIDDEN=256, D_OUT=10, BATCH=64`。
  `crates/facade/tests/mnist_scale_train_reuse_bench.rs`）では L1・L2
  各層で 1 回ずつ、計 2 回 `gemm_resident_lhs` が呼ばれる。形状は
  L1: `w=[784,256]`・`g_t=[256,64]`（結果 `tmp=[784,64]` →
  `d_input=[64,784]`）、L2: `w=[256,10]`・`g_t=[10,64]`（結果
  `tmp=[256,64]` → `d_input=[64,256]`）。
- L1 の `d_input`（layer 1 の `input` = モデル入力 `x`。学習対象外の葉）
  は `Sequential`／`DeviceParamStore::step`／`SequentialVars::
  trainable_grads` のいずれからも読まれない
  （`docs/autodiff-nograd-leaf-dinput-skip-decision.md` §2.2）。すなわち
  **L1 の `d_input` 計算（GEMM 1 回＋同期 1 回＋`g_t` の H2D＋readback）
  は現状 100% 無駄な計算**であり、回収余地としては #1219
  （`requires_grad` 前方伝播による opt-in スキップ。設計確定・未実装）
  で完全に排除できる候補である（`g_t = transpose2d(g)`・
  `d_input = transpose2d(tmp)` の 2 回の転置はいずれも `Tensor::
  transpose` による zero-copy stride view 作成であり計算コストを
  持たない——「転置 2 回」を計算コストの内訳に含めない。イシュー #1562
  codex-review 是正。§7.3.2「方針 B」の Variant A/B 分解も同じ理解へ
  訂正済み）。
- L2 の `d_input` は L1 の VJP の `upstream`（`g`）になる（多層伝播の
  中継点）。この連鎖は L1 側の ReLU epilogue マスク
  `elementwise_mul_mask`（`grad.rs:567-582`。`dense_vec` で host 配列化
  する**host 専用**実装）で必ず host 値を要求するため、L2→L1 を device
  常駐のまま繋ぐには新規に「device 側 ReLU backward マスクカーネル」が
  必要（現状存在しない）。
- bias 勾配の `upload_into` 由来の同期（#1564 のスコープ）は
  `DeviceParamStore::step`（`crates/autodiff/src/optim/device_store.rs`）
  内で発生し、`backward_device_param_store` 自体には含まれない。よって
  `d_input` の同期を backward フェーズ内に限定して測る場合、bias 側の
  同期と混同しない。

#### 7.3.2 計測方針・成果物

Linux 実行環境（本エージェント実行環境）には Apple Silicon 実機が
ないため、`docs/perf/*` の前例（直近では #1555／#1554 自身を含む）と
同じ「Linux 側で計測用コード・スクリプト・雛形ドキュメントまで完成させ、
実機実測は Mac セッションへ記入欄付きで申し送る」方式を採る。

- **方針 A（全体カウンタの backward 限定計測）**:
  `crates/facade/tests/mnist_scale_train_reuse_bench.rs` の
  `mnist_scale_train_reuse_metal_backward_dinput_phase`
  （`#[ignore]`。`serialize_diagnostic_counter_tests()` 使用）が
  `tape.backward_device_param_store(&loss, store)` の**呼び出し前後
  だけ**でカウンタ差分（encode/command_buffer/wait）と壁時間（5 回
  計測中央値）を取る。**事前登録仮説（イシュー #1562 codex-review 是正
  後）**: 当初仮説（`encode_delta=4`・`command_buffer_delta=wait_delta=2`。
  d_input 2 回＋d_weight 2 回のみを勘定）は、backward 区間が
  `Op::MseLoss` の VJP（`grad.rs`。`ops.mse_loss_backward` → Metal
  実装 `run_mse_backward_f32` が**それ自身の `ctx.dispatch_sync`
  （encode + 即時 `synchronize`）を持つ**）から始まる事実を見落として
  いた（レビュー指摘。呼び出し前に `loss.to_tensor().get(&[])` が
  forward 側のバッチを既に flush・wait 済みのため、backward 開始時点
  では `slots.open == None` が保証される）。backward の VJP 評価順は
  ノード生成の逆順（`MseLoss` → `L2 LinearResident` → `L1
  LinearResident`）であり、各ステップの GPU dispatch を `context.rs`
  の `encode`（`slots.open.is_none()` のときのみ新規コマンドバッファを
  生成し `diag_command_buffers` を加算）・`synchronize`（committed
  バッチを `waitUntilCompleted` し `diag_wait_until_completed` を加算）
  の契約に沿って机上で追跡すると次のようになる:
  1. `MseLoss` VJP: `dispatch_sync` → encode #1（新規 cb #1）→
     synchronize（wait #1、cb #1 を commit・待機して閉じる）
  2. L2 `d_input`（`gemm_resident_lhs`）: `dispatch_strided_bias_act_
     prepared` = encode #2（新規 cb #2）→ synchronize（wait #2）
  3. L2 `d_weight`（encode-only。#1555/#1556）: encode #3（新規 cb #3。
     同期しないため cb #3 は開いたまま残る）
  4. L1 `d_input`: encode #4（**cb #3 が開いたままのため新規 cb を
     開かず同じバッチへ追加**）→ synchronize（wait #3。cb #3 を
     commit・待機——L2 の `d_weight` と L1 の `d_input` が同一バッチに
     まとまって待たれる）
  5. L1 `d_weight`（encode-only）: encode #5（新規 cb #4。窓終了時点
     では未 commit のまま残り、`diag_command_buffers` は
     **生成タイミングで加算される**ため本 delta に含まれるが、
     `wait` はこの窓の外〈SGD update の bias `upload_into` 同期等〉で
     発生する）
  この机上トレースに基づく訂正仮説: `encode_delta=5`（上記 #1〜#5）・
  `command_buffer_delta=4`（cb #1〜#4 の生成）・`wait_delta=3`（wait
  #1〜#3。cb #4 の wait は窓外）。ただし本追跡は「backward 中の
  `materialize_fallible`（`pred_val`／`x_val`／ReLU マスク用
  `out_value`）がいずれも forward 時点でキャッシュ済みの値を返し、
  新規デバイス同期を伴わない」という前提に立っており、実機での
  検証は未実施。当初仮説・訂正仮説のいずれも実測との不一致は
  assert では止めず（record only・non-gating）ログへ乖離を残す設計は
  不変。
- **方針 B（`gemm_resident_lhs` 単体の隔離マイクロベンチ）**:
  `crates/backend-metal/tests/resident_lhs_dinput_phase_bench.rs`
  （`#![cfg(target_os = "macos")]`・`#[ignore]`。自前の
  `MetalContext::new()`＋`MetalGemm::new(&ctx)` を使い、プロセスワイド
  singleton の診断カウンタ・共有バッチには影響しない隔離環境）が L1・L2
  と同じ形状で（**`--test-threads=1` で直列実行する**。L1・L2 は独立の
  `MetalContext::new()` を持つが同一物理 GPU を奪い合うため、既定の
  マルチスレッド並列実行では互いの `synchronize()` 計測へ資源競合が
  混入しうる。イシュー #1562 codex-review 是正。`orchestrate.sh`・
  README・本ファイルの実行例をすべて統一）:
  - Variant A（現状相当）: `encode_strided_bias_act_prepared`（encode）
    → `ctx.synchronize()`（同期）→ `read_to_vec`（readback）→ 転置
    view 作成（production の `d_input = transpose2d(tmp)` と同じ
    `Tensor::transpose`。`storage` を `Arc::clone` するだけの zero-copy
    stride view で要素コピーを伴わない）の 4 区間を `Instant` で分解する。
    戻り値は `std::hint::black_box` で消費する（旧版は全要素をコピーする
    独自ホスト転置 `transpose_row_major` を計測しており、view 作成の
    O(1) コストを実データコピーの O(n) コストへ過大に見積もっていた。
    イシュー #1562 codex-review 是正）。
  - Variant B（回収余地の上限測定）: `encode_strided_bias_act_prepared`
    のみを計測し、同期・readback を計測窓の外に出す（次 trial への
    影響回避のため計測外で drain する）。
  - `(Variant A の encode+sync+readback) − (Variant B の encode)` が
    「同期・readback を排除できた場合に理論上回収できる時間」の
    **上限目安**を与える。
  - `internal-diagnostics` feature 有効時は、同期区間を
    `MetalContext::synchronize_with_gpu_timestamps`
    （イシュー #1259 で公開化済み）へ差し替え、GPU カーネル専有時間
    （`kernel_gpu_secs`）と host 側純粋待ち時間を追加で分離出力する。
- **隔離計測の限界（過大評価しないための明記）**: 方針 B は共有バッチを
  持たない独立コンテキストでの計測であり、本番経路（プロセスワイド
  singleton・forward／SGD と共有バッチ）における `download` の
  `synchronize()` は「当該 GEMM だけでなく、その時点までにバッチへ
  積まれた他の dispatch（forward・前段の d_weight 等）の完了待ちも
  兼ねる」。したがって `2 ×`（隔離計測の synchronize+readback コスト）
  は「d_input 経路が backward 全体に強制する追加の同期境界の壁時間」の
  **上限目安**であり、本番 in-situ での厳密な寄与分離（他 dispatch との
  重なりを除いた真の増分）には `grad.rs`／`ops.rs` への一時計装が必要
  になる。これは本イシューでは行わず、必要なら #1563 または新規イシュー
  へ引き継ぐ。
- **方針 C（クロスチェック）**: `scripts/bench/framework-compare/` は
  `fandhe-ai =0.8.0`（crates.io 2026-09-09 公開版）を registry pin して
  おり、#1555／#1556（HEAD の d_weight encode-only 化）はそのピンより
  後にマージされている。`bench-fandhe --task train --mode reuse
  --phases` を使う場合は既存 `run_ab_*.sh` 群と同じ非コミットの path
  patch（`crates/facade` を path 依存へ一時差し替え）で HEAD を指す
  状態にした上で補助的なクロスチェックとしてのみ使う（`PHASE_BACKWARD`
  は不分割の単一区間のため、d_input 単体の内訳はこの経路からは得られ
  ない。主たる定量値は方針 A・B）。`docs/perf/logs/metal-dinput-sync-
  1562/` に、実行オーケストレーションスクリプト（`--dry-run` 対応）・
  `env_info.txt` テンプレート（内部ホスト名は含めない）・README
  （実行手順・事前登録判定規則）の雛形を用意した。実測値は Mac
  セッションでの記入待ち。

#### 7.3.3 回収案の比較（判断材料。採否は含まない）

| 候補 | 概要 | 対象 | 同期削減見込み | 追加カーネル | 変更範囲 | 数値契約 | 前提・引き継ぎ先 |
|---|---|---|---|---|---|---|---|
| (a) encode-only 化＋バッチ readback 遅延 | 複数 `gemm_resident_lhs` の `download` を 1 回にまとめる | L1+L2 双方 | 部分的（N 回→1 回の synchronize） | 不要 | `backward_impl` が upstream を都度消費する現構造（`backward.rs:180`）と衝突するため中〜大規模な再構成が必要。単独では非現実的（`Gradients` を host 専用のまま維持する限り、次ノードの VJP が即座に値を要求するため「遅延」できる余地がない） | 変更なし | 実現には (b) との併用または backward_impl のアーキテクチャ変更が前提。単独案としては非推奨 |
| (b) 常駐チェーン化（`linear_backward_device` 相当） | `linear_forward_device`（`docs/perf/linear-forward-device-gpu.md`）と同型の encode-only・`DeviceBuffer` 入出力版 backward 入口を新設し、層間の upstream を device 常駐のまま渡す | L2→L1 のみ（ReLU マスクを device 側で行う新規カーネルが前提） | 大（L2/L1 間の 1 回の同期境界を除去） | 要（device 側 ReLU backward マスクカーネル） | `tensor-core::BackendOps` へのメソッド追加・`grad.rs`／`ResidentResolver` トレイトの拡張・CUDA 側は対象外のまま `Unsupported` フォールバック | REQ-2 統一複合判定（`dispatch_strided_bias_act_prepared` 系と同じく bit 一致ではない） | 新規カーネル実装が必要なため #1563 の範囲を超える可能性が高く、新規イシュー起票を検討 |
| (c) #1219 の opt-in スキップ（L1 の d_input を丸ごと省略） | `requires_grad` 前方伝播（設計確定・未実装）で L1 の `input`（学習対象外の葉 `x`）への d_input 伝播自体をスキップする | L1 のみ | L1 分の 1 回の同期を完全排除（GEMM・転置・H2D も含めゼロに） | 不要 | `docs/autodiff-nograd-leaf-dinput-skip-decision.md` の実装イシュー起票（未着手）に依存 | 変更なし（既定経路は無変更） | 独立した親イシュー系列（#1219 起票草案）に依存。本イシューでは実装せず「最有力候補」として明記するに留める |
| (a′) 層内合流（encode 順序入れ替え。#1563 で採用） | 各層内の encode-only な d_weight（`fill_resident_weight_grad`）を、同期点を持つ d_input（`gemm_resident_lhs`）より**前**へ移す。両者は独立計算のため bit 同一 | L1+L2 双方の d_weight 分の open バッチ肩代わりを解消 | 中（bias `upload_into` の防御的 synchronize が no-op 化。command_buffer/wait が 9/9→8/8） | 不要 | `crates/autodiff/src/grad.rs` の `Op::LinearResident` 分岐内の呼び出し順のみ（新規 API 不要・ゼロカーネル） | 変更なし（bit 同一が構造的に成立） | d_input 自身の同期境界 2 件（L1・L2 各層の `gemm_resident_lhs` 内 `synchronize`）は未回収のまま残る（回収は部分的。(a)/(b)/(c) が対象とする範囲とは独立） |
| (d) 現状維持 | 何もしない | — | 0 | — | — | — | 比較のベースライン |

**所見**（採否そのものはユーザー承認・別 issue 判断に委ねる。本節は
判断材料の提供に留まる）: L1 の `d_input` は (c) が最有力（無条件に
無駄な計算・低リスク・小変更）。L2 の `d_input` を狙う (b) は新規
カーネルを要し #1563 の枠を超える可能性が高いため要 issue 分割判断。

#### 7.3.4 実測記入欄（Mac セッション）

```
実行コマンド（`--test-threads=1` で直列化。イシュー #1562 codex-review 是正）:
  cargo test -p fandhe-ai --release --test mnist_scale_train_reuse_bench -- --ignored --nocapture --test-threads=1 mnist_scale_train_reuse_metal_backward_dinput_phase
  cargo test -p fandhe-ai-backend-metal --release --test resident_lhs_dinput_phase_bench -- --ignored --nocapture --test-threads=1
  cargo test -p fandhe-ai-backend-metal --release --features internal-diagnostics --test resident_lhs_dinput_phase_bench -- --ignored --nocapture --test-threads=1

backward-only median（5 run 中央値・ms）: 2026-09-16 実測済み → median=0.634042 ms（q1=0.623666 / q3=0.638083, n=5）
encode_delta / command_buffer_delta / wait_delta（trial ごと）: 2026-09-16 実測済み →
  encode_deltas=[5, 5, 5, 5, 5] command_buffer_deltas=[4, 4, 4, 4, 4] wait_deltas=[3, 3, 3, 3, 3]
  （§7.3.2 の訂正仮説 encode_delta=5・command_buffer_delta=4・wait_delta=3 と 5 trial すべて一致）

resident_lhs_dinput_phase_bench（L1: p=784,q=256,r=64／L2: p=256,q=10,r=64）:
  ※ 通常ビルド（resident_lhs_phase.log）の値。n=5
  L1 variant_a: encode=0.006167 ms sync=0.471208 ms readback=0.003209 ms transpose=0.000375 ms total(encode+sync+readback)=0.490124 ms
  L1 variant_b: encode_only=0.009375 ms
  L1 recoverable_upper_bound(A_total - B_encode)=0.480749 ms
  L2 variant_a: encode=0.006333 ms sync=0.148500 ms readback=0.001375 ms transpose=0.000292 ms total(encode+sync+readback)=0.155708 ms
  L2 variant_b: encode_only=0.005458 ms
  L2 recoverable_upper_bound(A_total - B_encode)=0.150250 ms
  ※ `--features internal-diagnostics` 再実行（resident_lhs_phase_gpu_timestamps.log）の値。n=5
  L1 variant_a: encode=0.006500 ms sync=0.243084 ms readback=0.003417 ms transpose=0.000083 ms total=0.253001 ms | variant_b: encode_only=0.015166 ms | recoverable_upper_bound=0.237835 ms
  L2 variant_a: encode=0.005958 ms sync=0.156542 ms readback=0.001291 ms transpose=0.000208 ms total=0.171542 ms | variant_b: encode_only=0.006791 ms | recoverable_upper_bound=0.164751 ms
  kernel_gpu（internal-diagnostics。GPUEndTime-GPUStartTime median）: L1=0.109375 ms L2=0.013667 ms

env_info（内部ホスト名は含めない）: 2026-09-16 実測済み → Apple M4 Max（論理 CPU 16）・macOS 26.6.2（Darwin 25.6.0 arm64）・rustc 1.98.1・
  実行コミット c9bf9830f7ed69c7cb56b22c0a5cf4d9e64938f5（#1563 適用前の before 腕）・record_only（専有ゲートなし）・
  load average（1 分）実行前 14.87 / 実行後 28.04（共有負荷下。別セッションの workspace 全体テストが並走）
```

実測は `docs/perf/logs/metal-dinput-sync-1562/`（生ログ・env_info）へ
記録する。

**2026-09-16 実測記録（#1563 の `orchestrate.sh` ステップ 4 による
backfill。生ログは `docs/perf/logs/metal-dinput-sync-1562/`・同一実行の
写しは `docs/perf/logs/metal-dinput-sync-1563/issue_1562_backfill.log`）**:

- 方針 A のカウンタは 5 trial すべてが `5/4/3` で、§7.3.2 の訂正仮説
  （`encode_delta=5`・`command_buffer_delta=4`・`wait_delta=3`）と
  **一致**。当初仮説（`4/2/2`）は再現しない（`Op::MseLoss` VJP の
  `dispatch_sync` を数え落としていた訂正前の値であり、訂正後の仮説が
  実機でも成立することを確認）
- 方針 B の `recoverable_upper_bound` は L1 0.480749 ms／L2 0.150250 ms
  （通常ビルド）で、`variant_a` の `sync` が total の 96〜95% を占める
  （encode・readback・transpose は合計 0.01 ms 未満）。`kernel_gpu`
  内訳では L1 0.109375 ms／L2 0.013667 ms が純粋な GPU カーネル専有
  時間で、`sync` の残り（L1 で約 0.13 ms・L2 で約 0.14 ms。internal-
  diagnostics 実行の `sync` 基準）は host 側の `waitUntilCompleted`
  待ち・ドライバオーバーヘッドに帰属する
- **要確認**: L1 の `sync` が通常ビルド（0.471208 ms）と
  internal-diagnostics 再実行（0.243084 ms）とで約 2 倍異なる。両方
  とも共有負荷下（load average 1 分 14.87〜28.04）の単発計測であり
  専有環境での再計測は未実施のため、どちらを代表値とするかは確定
  しない（record only。本イシューは相対比較〈A vs B〉が主目的で、
  いずれの実行でも `sync` 支配・`recoverable_upper_bound ≈ sync` の
  構造は同じ）
- 本節の値は #1563 適用前（c9bf9830）の状態で測定したもの。#1563
  適用後のカウンタは §7.4.5 を参照

### 7.4 #1563: 層内合流の実装・回収しない結論の確定

親イシュー #1557 → #1561 → #1562（測定・完了）の最後の子イシュー。
§7.3.3 の比較表 (a)〜(d) に加え、比較表になかった**ゼロカーネル・
bit 同一・小変更の回収余地**（(a′) 層内合流）を実装し、d_input 自身の
同期境界の回収可否について結論を確定する。

#### 7.4.1 採用した変更（案 (a′)）

`crates/autodiff/src/grad.rs` の `Op::LinearResident` 分岐で、VJP の
呼び出し順を「d_input（`gemm_resident_lhs`。同期点を持つ）→ d_weight
（`fill_resident_weight_grad`。encode-only）」から「**d_weight（encode-
only）→ d_input（同期点を持つ）**」へ入れ替えた。

- **bit 同一の根拠**: d_input（`W @ g^T`）と d_weight（`x^T @ g`）は
  互いに独立な計算であり、どちらを先に GPU コマンドバッファへ encode
  しても出力は変わらない（構造的に保証される順序無依存性。`contributions`
  の並び・`!filled_resident` フォールバック・bias 分岐の順序は不変の
  まま維持した）。
- **効果**: 各層の d_weight の GPU コマンドが、同じ層の d_input の
  同期点へ「合流」するようになる。従来は各層の d_weight が同期しない
  まま open バッチとして残り、L1（最終層）の d_weight だけが
  `DeviceParamStore::step` の bias `upload_into` の防御的 `synchronize()`
  に肩代わりされて完了していた（§7.2「#1555 追記」・冒頭 doc comment）。
  変更後は backward 終了時点で open バッチが残らないため、この
  `upload_into` の `synchronize()` は `committed` が空で
  `waitUntilCompleted` を 1 回も呼ばない no-op になる
  （`crates/backend-metal/src/context.rs::synchronize_observed` の
  契約）。
- **カウンタ事前登録 delta**: steady-state 1 step で encode ±0・
  command_buffer −1・wait −1（#1555 時点の 11/9/9 → 11/8/8）。backward
  窓限定テスト（`mnist_scale_train_reuse_metal_backward_dinput_phase`）
  は #1562 時点の仮説 5/4/3 → 5/3/3 へ更新（コード変更に伴う机上トレース
  の詳細は `crates/facade/tests/mnist_scale_train_reuse_bench.rs` の
  同テスト doc comment 参照）。

#### 7.4.2 d_input 自身の同期境界は回収しない（結論）

（補足: conv 逆伝播に限り、#5006 が view 保留と走査ローカルの保留リストで読み戻しを遅らせた。`docs/perf/train-c3-step-breakdown.md` §25。さらに #5007 は積む段の後に `commit_open_batch`（commit のみ・待たない。同期点ではない）を呼ぶ。）

§7.3.3 の (a)〜(c) の判定をそのまま採用し、d_input 自身の 2 件の同期
境界（L1・L2 各層の `gemm_resident_lhs` 内 `synchronize`）は本イシュー
では回収しない:

- **(a) encode-only 化＋バッチ readback 遅延**: `Tape::backward_impl`
  が host `Tensor<f32>` 専用の `Vec<Option<Tensor<f32>>>` で勾配を保持
  し、逆順走査の各ステップで次ノードの VJP が upstream の値を即座に
  要求する構造（`crates/autodiff/src/backward.rs`）のため、単独では
  非現実的（§7.3.3 表のまま）。
- **(b) 常駐チェーン化（`linear_backward_device` 相当）**: L2→L1 間の
  ReLU epilogue マスクを device 側で計算する新規カーネルが前提となり、
  #1563 の枠（`grad.rs` の呼び出し順入れ替えのみ）を超える。新規カーネル
  実装を伴う変更単位のため、実装するなら独立イシューとして切り出す
  べきと判断した（本イシューでは実装しない）。
- **(c) #1219 の opt-in スキップ（L1 の d_input を丸ごと省略）**:
  §7.3.1 で確認したとおり L1 の d_input（モデル入力 `x` への勾配）は
  現状どこからも読まれない 100% 無駄な計算であり、最有力の回収候補
  である。ただし `docs/autodiff-nograd-leaf-dinput-skip-decision.md`
  §9 の実装イシュー起票は「ユーザー承認後に限る」とされており、
  `.claude/rules/out-of-scope-tracking.md` の規約に従い本イシュー内では
  起票しない（§7.4.4「引き継ぎ」参照）。

#### 7.4.3 #1564・#1566・#1582・#1577 との関係（同期の二重主張をしない）

- **#1564**（bias 勾配の `upload_into` 防御的同期）: 本イシュー (a′) の
  適用により、steady state では `upload_into` の `synchronize()` が
  `committed` 空の no-op になる。これは #1564 が対象とする「待ち」その
  ものであり、#1564 側の設計文書追補（§10.2-5「#1563 が同期を削ると
  前提が変わりうる」）で既に予告されていた事象が実際に発生する。#1564
  の実装判断（実装するか・どう変えるか）は #1564 側の担当範囲のまま
  とし、本イシューでは直接コメントしない（out-of-scope-tracking.md に
  よりユーザー承認事項）。
- **#1566**（案 A′: bias 勾配 resident 化）: #1566 の価値（host
  書き込み自体の排除）は本変更と独立に成立する。ただし #1566 が
  #1555 時点のカウンタ（11/9/9）を基準に見積もっていた予測は、本
  イシューにより基準が 11/8/8 へ変わるため再導出が必要になる。#1566
  と本ブランチが並行実装される場合は、マージ前に rebase してカウンタ
  期待値を再導出する必要がある。
- **#1582**（MseLoss backward の encode-only 化）・**#1577**（ReLU
  マスクの stride 対応）: いずれも既存 issue で追跡済みの別領域の同期
  境界であり、本イシューはそれらの待ちの解消を主張しない
  （`crates/backend-metal/src/mse.rs`・`elementwise_mul_mask` は本
  イシューで変更していない）。

#### 7.4.4 引き継ぎ

- (c) #1219 の実装イシュー起票（`docs/autodiff-nograd-leaf-dinput-skip-
  decision.md` §9 の草案）はユーザー承認後に行う
- (b) `linear_backward_device`（device 側 ReLU backward マスク＋常駐
  チェーン）の新規イシュー化はユーザー承認後に検討する

#### 7.4.5 実測記入欄（Mac セッション）

```
bit 同一（metal_reuse_step_grad_bit_dump. main vs branch）: 2026-09-16 実測済み → 4462/4462 行・diff 0 行（bit-identical。bitdump_label_diff.txt も 0 行＝項目集合一致）
#[ignore] 群非後退: 2026-09-16 実測済み → 全 pass（mnist 3 passed／gemm_resident_parity 2 passed／device_param_store_backend_parity〈on_metal フィルタ〉2 passed／command_batching 2 passed）
カウンタ（mnist_scale_train_reuse_metal_batch_counters）:
  before（#1555 時点。再現確認）: encode=11 command_buffer=9 wait=9（再現）
  after（#1563）: encode=11 command_buffer=8 wait=8（hard assert pass）
カウンタ（mnist_scale_train_reuse_metal_backward_dinput_phase。record-only）:
  before（#1562 時点。再現確認）: encode=[5,5,5,5,5] command_buffer=[4,4,4,4,4] wait=[3,3,3,3,3]（backward-only median=0.620416 ms q1=0.619500 q3=0.760083）
  after（#1563）: encode=[5,5,5,5,5] command_buffer=[3,3,3,3,3] wait=[3,3,3,3,3]（backward-only median=1.073333 ms q1=1.064667 q3=1.176042。同テストの ignored_after_mnist.log 側実行では median=0.635666 ms q1=0.628167 q3=0.643750）
A/B（scripts/bench/framework-compare/run_ab_dinput_sync_metal.sh。5 round・record_only）:
  size=64 reuse step_total 中央値比 after/before=0.9373（before 1.767 ms〈min 1.675 / max 1.797〉→ after 1.656 ms〈min 1.583 / max 1.668〉。run 内比 0.9912, 0.9259, 0.8960, 0.9283, 0.9138＝5/5 run すべて 1.00 未満） checksum一致=完全一致（全セル 0.080541）
  fresh（対照・非判定）: 中央値比=0.9746（before 2.061 ms → after 2.009 ms。run 内比 0.9867, 0.9949, 0.9746, 0.8182, 1.0248。checksum 完全一致）
env_info（内部ホスト名は含めない）: 2026-09-16 実測済み → Apple M4 Max（論理 CPU 16）・macOS 26.6.2（Darwin 25.6.0 arm64）・rustc 1.98.1・
  before=c9bf9830f7ed69c7cb56b22c0a5cf4d9e64938f5／after=e851e91ae59660603f181c5847e776dba2d7106a（隣接コミット比較）・record_only（専有ゲートなし）・
  load average（1 分）約 13〜41（uptime_before 13.65 / uptime_after 40.93 / A/B 中 42.50〜42.14。別セッションの workspace 全体テストが並走する共有負荷下）
```

実測は `docs/perf/logs/metal-dinput-sync-1563/`（生ログ・env_info）へ
記録する。

**2026-09-16 実測記録・判定（Apple M4 Max。README の事前登録判定規則
1〜8 に照らす。生ログは `docs/perf/logs/metal-dinput-sync-1563/`）**:

- **比較対象の確定（経緯）**: README の「before=origin/main（#1563
  適用前）」は起票当時の main を指す。実測時点の main（565300e4）は
  #1563（PR #1665・マージコミット e851e91a）に加え、それ以後の変更
  （#1566 の bias 勾配 f64 統一・#1690 等）を含むため、初回実行
  （before=c9bf9830〈e851e91a の第 1 親〉・after=565300e4）では bit
  dump に 117 行の diff（値の差分 14 件。いずれも `grad[1]`〈8 件〉／
  `grad[3]`〈6 件〉＝bias 勾配で、13 件が 1 ULP・1 件〈step[3].grad[1][13]〉
  が 2 ULP）が出た。これは #1563 以外の後続変更の影響であり #1563 の
  bit 同一契約の検証にならないため、**隣接コミット比較
  （before=c9bf9830・after=e851e91a）で再実行し、これを正式記録とする**。
  初回（vs main）は `docs/perf/logs/metal-dinput-sync-1563/vs-main/`
  （`bitdump_diff.txt`・`bitdump_label_diff.txt`）に事実のみ残す
- 規則 1（bit 同一）: **充足**。両腕 4462 行・項目集合一致・diff 0 行
- 規則 2（`#[ignore]` 群非後退）: **充足**。4 ログとも全 pass・既知
  FAIL なし。`device_param_store_backend_parity` は `orchestrate.sh` の
  `IGNORED_CMD_STORE_PARITY` に `on_metal` フィルタを付けて実行した
  （フィルタなしでは CUDA 必須テストが `set -eu` で中断するため。#1691
  側 orchestrate と同じ扱い。同ディレクトリの `orchestrate.sh` に同一
  内容の 1 行修正を反映済み）
- 規則 3（カウンタ）: **充足**。`batch_counters` は before 11/9/9 を
  再現・after 11/8/8（hard assert pass）。`backward_dinput_phase` は
  before 5/4/3・after 5/3/3 を 5 trial すべてで再現（§7.4.1 の机上導出
  どおり cb 生成が 4 → 3 に 1 減り、wait は 3 のままだが内訳が変わる
  ——before では d_weight(L1) 分の cb が窓内で未 wait のまま SGD update
  側へ持ち越されていたのに対し、after では層内合流により窓終了時点で
  open バッチが残らず全て窓内で wait 済み）
- 規則 4（A/B・Tier 1）: **充足**。size=64 reuse `step_total` 中央値比
  0.9373 ≤ 1.00・5/5 run すべて 1.00 未満・checksum 完全一致
  （`--require-checksum-exact` 機械判定 pass）
- 規則 5（fresh 対照）: 0.9746（非判定。`Op::LinearAct` 経路・本変更
  非到達のため差はノイズ帯と解釈。run 内比 0.8182〜1.0248 と幅が大きい）
- 規則 6（`--phases` 診断・reuse・単発）: backward 607.2 → 702.8 us
  （1.157）・device_update 213.2 → 4.8 us（0.022）・step_total 1.751 →
  1.620 ms（0.925）。backward 窓が増え device_update 窓がほぼ消える方向
  は、#1562 時点で d_weight(L1) 分の cb wait が SGD update 側へ持ち越さ
  れていた（`wait_delta` 5/4/3 の注記）ものが #1563 で backward 窓内へ
  移った（5/3/3）というカウンタの変化と整合する（単発計測・非判定）
- 規則 7: record_only・uptime／pmset 記録済み（pmset は thermal／
  performance warning の記録なし）
- 規則 8: 未達なし
- **verdict: ADOPT（非後退・bit 同一・カウンタ 11/9/9 → 11/8/8 再現。
  #1563 の結線を維持）**
- **要確認**: `backward_dinput_phase` の backward-only median が after
  腕で 1.073 ms（`backward_phase_after.log`）と 0.636 ms（同テストの
  `ignored_after_mnist.log` 側実行）とで約 1.7 倍異なる。before 腕
  （0.620 ms）と比べても前者は大きく、共有負荷下（load average 1 分
  13〜41）の単発計測に起因する可能性が高いが、専有環境での再計測は
  未実施のため確定しない（record only・非判定。カウンタ値自体は両
  実行とも 5/3/3 で一致）

### 7.5 #1690: MSE forward/backward の encode-only 化

親イシュー #1582（MSE backward の Metal encode-only／CUDA ストリーム
化）の分解タスク。`crates/backend-metal/src/mse.rs` に残っていた 3 箇所
の `ctx.dispatch_sync`（forward `run_mse_loss_f32` の `mse_partial_f32`／
`mse_finalize_f32` 2 段リダクション・backward `run_mse_backward_f32` の
1 段）を、`sgd.rs::MetalSgd::run` と同型の `ctx.encode` +
`fandhe_ai_tensor_core::DispatchFailureCell` 登録パターンへ切り替えた
（§3.7 の failure token 契約と同じ設計）。

#### 7.5.1 変更内容

- `MetalMse::run_mse_loss_f32`／`run_mse_backward_f32` の既存公開
  シグネチャ・戻り値契約（GPU 実行完了まで待って結果を返す）は不変の
  まま、内部でローカル `DispatchFailureCell` を生成して新設の
  `_tracked` メソッド（`run_mse_loss_f32_tracked`／
  `run_mse_backward_f32_tracked`）へ委譲する薄いラッパーへ変更した
  （`sgd.rs::MetalSgd::run` の `token: Option<&DispatchFailureCell>`
  引数とは異なり、MSE 側は常に関数内で自ら `ctx.synchronize()` する
  ため `token` は必須引数——forward・backward いずれも呼び出し元へは
  同期済みの結果を返す契約自体を変えないため）。
- forward: `mse_partial_f32`（1 段目）・`mse_finalize_f32`（2 段目）を
  いずれも `ctx.encode`（待たない）へ変更し、最後に 1 回だけ
  `ctx.synchronize()` する。2 段目の間にある `partial_buf`／`out_buf`
  の `MetalBuffer::alloc_uninit_pooled` 確保は `zero_on_reuse=false`
  （未初期化確保）のため同期を強制せず、2 encode を同一バッチへ積む
  ことを妨げない（`buffer.rs` 参照）。
- backward: `mse_backward_f32` を `ctx.encode` へ変更したが、呼び出し元
  `crates/autodiff/src/grad.rs`（`Op::MseLoss` の VJP）が戻り値
  `Tensor<f32>`（`dpred`）に対して直後に `dense_vec(&dpred)`（ホスト
  即時アクセス）で `dtarget` を計算する契約のため、本関数は関数を出る
  前に**必ず自ら** `ctx.synchronize()` する（無条件）。
- 両関数とも `ctx.synchronize()` が `Ok` を返した直後に
  `token.is_set()` を追加検査する共通ヘルパ `check_dispatch_token`
  （`mse.rs` 内 private 関数）を経由する: プロセスワイド singleton
  `MetalContext` を使う別スレッドが本関数自身の `synchronize()` より
  先に同じバッチを `synchronize()` し尽くしていた場合、本関数の
  `synchronize()` は「待つべきバッチが既に空」で無条件に `Ok(())` を
  返してしまい実行時エラーを見逃す（fail-open）おそれがあるため
  （§3.7 (2) と同種の競合）。`token` は `encode` と同一ロック区間で
  登録済みのため、他スレッドの `synchronize()` がエラーを検出して
  いれば確実に `set()` 済みであり、`is_set()` の追加検査で
  fail-closed に拾い上げる。

#### 7.5.2 カウンタ見積り（机上導出）

`crates/facade/tests/mnist_scale_train_reuse_bench.rs::
mnist_scale_train_reuse_metal_batch_counters`（1 step 全体の計測窓。
`MseLoss::forward` の GPU dispatch もこの窓に含まれる）のカウンタは
#1566 適用後の **11 / 8 / 8**（encode / command_buffer / wait）から
**11 / 7 / 7** へ変わる見積り。forward の 2 encode（旧: 各々が独立に
`dispatch_sync` で commit・wait していた）を 1 回の `synchronize()` へ
まとめたことによる −1 cb・−1 wait であり、この削減量は「直前に他の
encode-only dispatch がどれだけ溜まっていたか」に依存しない局所的な
差分である（2 回の同期点を 1 回へ統合すれば常に厳密に 1 減る）。

一方、同ファイルの `mnist_scale_train_reuse_metal_backward_dinput_
phase`（record-only。backward 区間限定の計測窓で forward を含まない）
の事前登録仮説（`encode_delta=5`／`command_buffer_delta=3`／
`wait_delta=3`）は**変わらない**。この窓に寄与するのは backward の
`MseLoss` VJP（`run_mse_backward_f32`）1 回のみで、上記のとおり本
関数は encode-only 化後も呼び出し元の即時ホストアクセス契約により
自ら 1 回 `synchronize()` するため、wait 回数は 1→1 のまま変わらない。

いずれも Mac 実機セッションでの実測確認はまだ行っていない
（`docs/perf/logs/` への記録は #1691 へ引き継ぐ）。

#### 7.5.3 #1561・#1564・#1566 との関係（同期の二重主張をしない）

本イシューが削減するのは MSE forward 自身の 2→1 のみである。
`Op::LinearResident` の `d_input`（#1561・#1562・#1563）・bias 勾配
（#1564・#1566）側の同期境界は本イシューでは変更しておらず、それら
の待ちについて本イシューは何も主張しない（`crates/backend-metal/
src/gemm.rs`・`crates/autodiff/src/grad.rs` の resident 経路は本
イシューで変更していない）。

#### 7.5.4 実測記入欄（Mac セッション。#1691 へ引き継ぎ）

イシュー #1691 で事前登録判定規則・記録文書
（`docs/perf/metal-mse-backward-encode-only-ab.md`）・実行スクリプト
一式（`docs/perf/logs/metal-mse-backward-1691/`。`orchestrate.sh`・
`aggregate.py`〈`--self-test` 付き〉・`README.md`）を用意した。本 PR の
実行環境（Linux）に Apple Silicon 実機への到達手段がないため、以下は
依然として未実測のまま Mac セッションへ申し送る。

```
bit 同一（既存 `#[ignore]` テスト mse_parity.rs 等）: 未実測
カウンタ（mnist_scale_train_reuse_metal_batch_counters）:
  before（#1566 時点。再現確認）: encode= command_buffer= wait=
  after（#1690）: encode= command_buffer= wait=
env_info（内部ホスト名は含めない）: 未実測
```

実測は `docs/perf/logs/metal-mse-backward-1691/orchestrate.sh` へ記録
（README・事前登録判定規則を参照）。本 PR 時点では未実測。

**#3180 追記（Mac mini 実測。2026-10-20）**: HEAD ソースの `mnist_scale_train_reuse_metal_batch_counters` は
steady-state 1 step で encode／command_buffer／wait = **11／7／7**（机上導出と一致）。backward 窓
（`mnist_scale_train_reuse_metal_backward_dinput_phase`）は 5 試行とも **5／3／3**（一致）。出典:
`docs/perf/logs/train-infer-phases-macmini-3180/counters/`・`docs/perf/train-step-phase-breakdown.md` §18.3。

### 7.6 #2113: train forward の encode-only 合流（opt-in・既定 OFF）

#### 7.6.1 対象と変更点

- 対象は train reuse forward の `BackendOps::gemm_resident_rhs_act`（`DeviceParamStore::linear_forward_with_activation` から呼ばれる）。Metal はこれをオーバーライドしておらず、`tensor-core` の既定合成（`gemm_resident_rhs` → `self.relu`）が `act == Relu` で 2 回同期していた（gemm は `dispatch_strided_bias_act_prepared` + `download`、relu は `run_unary` の `dispatch_sync`）。
- 変更は `gemm.rs` ではなく `ops.rs`（Metal オーバーライドの追加）と `elementwise.rs`（`encode_unary_resident_tracked`）。gemm 側の encode-only 入口は `linear_forward_device` 用に既存。
- ON かつ `act == Relu` のときだけ、gemm（`act_relu=false`）→ resident relu を同一バッチへ encode-only で積み、`synchronize` を 1 回にする。カーネル・入力は不変で bit 同一。`DispatchFailureCell` を全 encode に渡し `synchronize` 後に検査する（fail-closed。#1690 と同じ契約）。encode の間に確保を挟まない。
- opt-in は `train_forward_encode_runtime.rs`（既定 `false`。facade の公開面・環境変数は追加しない）。OFF と `act == None` は変更前の呼び出し列のまま。

#### 7.6.2 カウンタ見積り（机上導出・Mac 実機未確認）

- HEAD の steady-state 1 step は 11/7/7（#1690 適用後。`mnist_scale_train_reuse_metal_batch_counters`。Mac mini 実機で 11/7/7 を確認済み〈#3180・`docs/perf/train-step-phase-breakdown.md` §18.3〉）。ON で L1 gemm と relu が 1 同期へ合流し **11/6/6**（encode 不変・cb −1・wait −1）。backward 区間のみの窓（5/3/3）は不変。
- `device_update` フェーズ（3.4 µs）は本変更の対象外で record_only。効果は `forward_resident` フェーズに現れる見込み。
- 融合 epilogue（`act_relu=true` の結線）は encode-only 化ではなくカーネル融合（#1044 の Metal 未実施分）で効果の帰属が混ざるため採らない（10/6/6 見込み。別途検討）。

#### 7.6.3 他イシューとの関係

- #1690（MSE forward の encode-only 化・REJECT）・#1563（backward の d_input 層内合流）とは同期境界が独立で、効果を重複主張しない。infer は `predict_device_chain` を優先し本オーバーライドへ到達しないため判定対象外。

#### 7.6.4 実測記入欄

未実測。判定規則は `docs/perf/logs/metal-train-forward-encodeonly-2113/RULE.txt`、手順は同 README を参照（M4 Max・GB10 とも実機セッションへ申し送り）。

### 7.7 #3251: 学習ステップ全体の encode-only チェーン

#### 7.7.1 対象と変更点

- 対象は学習 1 step 全体（forward・MSE・backward・SGD）。入力 `x`・目標 `y` を常駐入力（#3250）として受け、#3218〜#3220 の
  `_tracked` 部品と `sgd_step_device_tracked` だけで 1 区間に積む。実体は backend 非依存の
  `DeviceParamStore::train_step_device_chain`（`crates/autodiff/src/optim/device_store/train_chain.rs`）。Metal 側のコード変更は無い
  （部品は #3218〜#3220・#3224 で実装・実測済み）。公開形は `docs/compat-resident-train-step-decision.md` §4・実装記録は同 §11。
- 同期は loss を読む `download` の 1 回だけ。比較: 従来の `Tape` 経路は 11 / 7 / 7（§7.5.4。encode / command_buffer / wait）。

#### 7.7.2 カウンタの机上導出

2 層 MLP（784-256-10）の 1 step: forward 2（各層 1）+ MSE forward 2（partial + finalize の 2 段）+ MSE backward 1 + dW 2 + d_input 1
（L1 の d_input は計算しない〈#3245〉）+ ReLU マスク 1 + SGD 1 = **encode 10**。同期は loss 読み出しの 1 回（チェーン区間は 0）。

#### 7.7.3 実測（Mac mini・5 run）

| 項目 | 導出 | 実測 |
|---|---|---|
| チェーン区間の wait | 0 | 0（5 run） |
| チェーン + loss 読み出しの wait | 1 | 1（5 run） |
| encode | 10 | 10（5 run） |
| command_buffers | 判定外 | 1（5 run） |

- 従来の 7 回から **1 回**へ。判定規則は `docs/perf/logs/train-step-chain-metal-3251/RULE.txt`（事前登録）、記録は同 `README.md`・`macmini/`。
- loss・更新後パラメータは Tape 経路と bit 一致（784-256-10・784-128-64-10、momentum 0／0.9 系、各 3〜4 step）。
- 性能（0.65〜0.9 ms の目安）は本節の範囲外（未計測）。

### 7.8 #4365: カーネル内の境界検査失敗の完了時通知（`encode_with_status`）

- 背景: §3.7 の遅延検出はコマンドバッファの実行エラー（`MTLCommandBufferStatus::Error`）だけを扱う。CrossEntropy の不正 target のように
  「GPU 実行は成功したがカーネルが不正入力を検出した」場合は、そのままではどのトークンにも登録されない（ホストへ黙って NaN を返す fail-open になる）。
- 方式: `MetalContext::encode_with_status(label, resources, token, status, encode_fn)`。`status` は 1 要素の `MetalIndexBuffer`（0 初期化）で、
  カーネルが不正検出時に 1 を relaxed store する（atomic は store のみ）。`encode` と**同一ロック区間**で `token` と `status` を `Batch::status_checks` へ登録し
  （「encode 後に別 API で登録」の競合は §3.7 (2) と同じ理由で採らない）、`synchronize_observed` が `waitUntilCompleted` 後・`status() != Error` のときだけ
  読んで、非 0 または長さ 0（fail-closed）なら**そのトークンだけ**へ `BackendError::InvalidArgument` を set する。
- `synchronize()` の戻り値は変えない（GPU 実行は成功しており、同じバッチの無関係な呼び出し元を失敗させない）。自動 flush（256 dispatch）をまたいでも
  `status_checks` はバッチごとに保持されるため通知は残る。判定と set は `batch_state::apply_status_check`（FFI 非依存・Linux で単体テスト）。
- 既存の `encode` はシグネチャ・挙動とも不変（共有本体 `encode_inner` へ委譲するだけ）。`unsafe impl Send for Batch` の SAFETY コメントへ
  `status_checks` も同じ `Mutex` 下でのみ触る旨を追記した（監査対象）。新規 `unsafe` ブロックは無い。
- 利用者: `crates/backend-metal/src/cross_entropy.rs`（`ce_row_loss_f32`・`ce_backward_f32`）。
- 非有限 `scale`（backward）との関係: `scale` はホスト入口（`cross_entropy_model::require_finite_scale`）が encode の前に `InvalidArgument` で拒否する（所有者承認 2026-11-24。<https://github.com/Fandhe-AI/fandhe-ai/issues/4365#issuecomment-7125569393>）。target 値はカーネル内でしか検査できないため、不正 target と非有限 `scale` が同居する呼び出しでは `scale` の拒否が先に返り、encode されず `status` 通知も起きない。カーネルは非有限 `scale` 用の分岐を持たない（届いた場合の保証はメモリ安全のみ）。

## 8. 実装記録（#1099。§4.2・§4.4・§4.5・§3.4・§3.5 の追記）

§4.2・§4.5 が特定した「9 個のバッチがいずれも dispatch 数 1（マージ
なし）」の直接原因（`pool.rs::MetalAllocator::alloc_inner` の
zero-on-reuse 経路が無条件 `self.context.synchronize()` を呼ぶ）を
解消した（イシュー #1099）。

### 8.1 §3.4／§3.5 の契約改訂

§3.4 の「メモリプール導入後もこの契約（ゼロ埋めはホスト書き込みであり
同期を要する）は変更しない」は、**`crate::pool::MetalAllocator`
（`buffer.rs::alloc_zeroed_pooled`／`alloc_uninit_pooled` 経由。
`ops.rs` の GEMM／MSE 出力バッファ確保が使う経路）に限り本イシューで
変更する**。`fandhe_ai_tensor_core::pool::PooledMemory<MetalMemory>`
（`memory.rs::PoolZeroFill for MetalMemory::zero_fill`。§3.5 表の
`PoolZeroFill::zero_fill` 行）は本イシューのスコープ外の**別の**
プール機構であり、同期契約は無変更のまま維持する（`zero_fill` 自身は
「そのバッファを最後に読み書きした dispatch」の完了を待つ必要がある
という一般契約自体は変わらないが、`MetalAllocator` はこの一般契約を
満たすことを別の不変条件〈8.2〉で構造的に保証できるため、同期を
経由せずに満たす）。

`crate::pool::MetalAllocator::alloc_inner` の zero-on-reuse 経路
（`pool.rs`）から `self.context.synchronize()` を除去した。安全性の
根拠（#1021 の pending-return 不変条件）:

1. バッファの返却経路は `PooledMetalHandle::Drop` →
   `MetalContext::defer_pool_return` のみ（`context.rs:249-`）。
   `BatchSlots` の同一ロック区間内で `open`／`committed`（in-flight）
   バッチの有無を検査し、in-flight ならフリーリストへ入れず
   `pending_pool_returns` へ退避する（`pool_pending.rs::
   PendingReturns::defer_or_release`）。
2. 退避分の合流（`put_all_merged`）は `MetalContext::synchronize` の
   `waitUntilCompleted()` **完了後**、同一ロック保持のまま行う
   （`synchronize` は待機中も `BatchSlots` ロックを保持し続けるため、
   「committed を take した後・完了前」に別スレッドの Drop が即時
   返却へ抜ける TOCTOU 窓は存在しない）。
3. 即時返却（`in_flight == false`）が成立するのは open/committed
   バッチが 1 つも無い時点のみで、その時点でこのコンテキストの全
   GPU work は完了済み。

よって**フリーリスト上のバッファはいかなる open／committed／実行中
コマンドバッファからも参照されない**（GPU 未参照）ことが不変条件と
して成立し、`take()` で得た再利用バッファへのホスト書き込み
（`zero_fill_logical`）に同期は不要（§3.6 の「ホスト→GPU」可視性
保証はバッファを参照する dispatch の commit 前にホスト書き込みが
完了していることのみを要求し、本経路はその条件を満たす）。

**エラー伝播の位置づけの変化**: 従来は再利用確保時の `synchronize()`
が前バッチの実行エラーを alloc エラーとして早期に表面化させていたが、
除去後はエラー自体が失われるわけではなく、次のホスト実体化（各 op の
`dispatch_sync`／`download`／`Drop` が呼ぶ `synchronize()`）で
`DispatchFailureCell` 経由で登録済み全トークンへ伝播する契約（#1017・
§3.7 (2)）がそのまま働く。位置が「確保時」から「次の同期点」へ遅延
するのみで、エラーが握り潰される経路は増えない。

### 8.2 `PoolStats` 契約との非矛盾

`record_reuse` 後、`zero_on_reuse` 分岐は従来 `synchronize()` 失敗時に
`record_loan_end` で統計を巻き戻していたが、この分岐自体が
`synchronize()` 呼び出しと共に消滅した（`zero_fill_logical` はホスト
側のみの操作で失敗しない）。`pending_return_bytes`／
`record_pending_return`／`put_merged`（`docs/device-memory-pool-design.md`
§3.1・§3.3）の契約には一切触れておらず、返却経路（`defer_pool_return`）
・合流経路（`synchronize` 内の `drain_for_merge` → `put_all_merged`）は
無変更のまま。取得経路（`take()` → `record_reuse`）のみを変更した。

### 8.3 実測（2026-08-31・Apple M4 Max 実機）

**§4.2 の再実測（診断カウンタは本番コードへ恒久化。テスト・診断専用
`#[doc(hidden)]` API として `crates/backend-metal/src/context.rs::
MetalContext::diagnostic_batch_counters`／`lib.rs::
__diagnostic_batch_counters_snapshot` に残す。§4.2 が「一時計装・
`git checkout` で完全に revert」した方式から変更した）**:
`crates/facade/tests/mnist_scale_train_reuse_bench.rs::
mnist_scale_train_reuse_metal_batch_counters`（WARMUP=20 step 後の
steady-state 1 step）で実測。

| 指標 | before（§4.2・#1099 適用前） | after（#1099 適用後・本実測） |
| --- | --- | --- |
| `encode()` 呼び出し総数 | 9 | **9**（不変） |
| コマンドバッファ生成数 | 9 | **8** |
| `waitUntilCompleted()` 呼び出し数 | 9 | **8** |

§4.2 が静的に見込んでいた「境界で 1 組統合され 9→8」という想定どおり
の結果になった（前 step の `sgd_step_f32` tracked encode が、次 step
先頭の dispatch と同一バッチへ合流する）。

**§4.4 の再実測**（`mnist_scale_train_fresh_vs_reuse_metal`。5 trial
中央値）:

| | fresh | reuse | reuse/fresh |
| --- | --- | --- | --- |
| #1099 適用前（§4.4 表） | 19.070 ms（19.043〜20.405 ms） | 9.485 ms（9.358〜9.533 ms） | 2.011 倍高速 |
| #1099 適用後（本実測） | 18.148 ms（18.078〜18.244 ms） | 8.862 ms（8.725〜8.870 ms） | 2.048 倍高速 |

コマンドバッファ・wait 回数の 1 step あたり 1 回減（9→8、約 11%
削減）に対し、reuse 中央値の短縮は 9.485 ms → 8.862 ms（約 6.6%）。
§4.2 が既に指摘したとおり、この MLP ワークロードの支配項は
`docs/perf/train-step-phase-breakdown.md` の backward（83.6〜97.3%）
であり、コマンドバッファ数の削減はホスト側の固定費（コマンドバッファ
生成・`waitUntilCompleted` の呼び出しオーバーヘッド）のみに効くため、
削減率が 1 step 全体の短縮率より小さいのは整合的である。

**新規追加テスト**（実機実行済み・全 green。`--ignored --test-threads=1`）:

- `crates/backend-metal/tests/command_batching.rs::
  pool_reuse_zero_fill_does_not_synchronize_open_batch`（本イシューの
  核心となる回帰テスト。open バッチが存在する状態でのプール再利用
  ゼロ埋めが `waitUntilCompleted` を発火させないこと・再利用バッファが
  全ゼロであること・SGD 更新結果が正しいことを検証）。
- `crates/backend-metal/tests/command_batching_bench.rs::
  pool_reuse_interleaved_with_tracked_steps_preserves_batching`
  （50 step の tracked SGD + プール再利用の混在投入で、コマンドバッファ
  生成数〈1〉が `encode()` 呼び出し数〈50〉より大幅に少ないことを確認。
  受入条件 2 のもう一方の確認先）。
- `crates/facade/tests/mnist_scale_train_reuse_bench.rs::
  mnist_scale_train_reuse_metal_batch_counters`（上表の 9/8/8 を assert
  する回帰テスト）。

**既存 parity・回帰テストの green 確認**: `cargo test -p
fandhe-ai-backend-metal --release -- --ignored --test-threads=1`
（`pool_real_device.rs` の再利用時全ゼロ契約テストを含む全ての実機
ignored テスト）・`cargo test -p fandhe-ai --release --test
device_param_store_backend_parity -- --ignored --nocapture
--test-threads=1`（`device_resident_matches_host_sgd_on_metal_across_
100_steps`）が green（CUDA 側ケースは本 Mac に CUDA 実機が無いため
`CudaUnavailable` で失敗するが、#1099 の変更と無関係な既知の環境制約）。
tolerance（相対誤差 1e-3 未満 または 絶対誤差 1e-5 未満）は変更していない。
`cargo fmt --all -- --check`／`cargo clippy -p fandhe-ai-backend-metal
--lib --tests --examples -- -D warnings` は 0 差分・0 warning
（`fandhe-ai-backend-cuda` の一部 dead-code warning は本 Mac に CUDA
toolkit 由来の `internal-diagnostics` feature 依存関数群が未使用に
なる既知の環境依存であり #1099 と無関係。`git stash` での前後比較で
本 PR の変更前から同一であることを確認済み）。

## 9. GPU タイムスタンプ診断オブザーバ（イシュー #1276）

`§3.5` の唯一の同期点である `MetalContext::synchronize` の契約
（ロック保持・エラー集約・`pending_pool_returns` 合流順序）はイシュー
#1276 でも不変。本体を「完了バッチごとに呼ばれるオブザーバ付き内部
関数」（`synchronize_observed`）へ切り出し、公開 `synchronize()` は
no-op オブザーバで呼ぶ薄いラッパーへ変更した。オブザーバは
`waitUntilCompleted()`・`status()` 判定の直後・`batch` drop 前に
`self.batch` のロックを保持したまま呼ばれるため、`Batch: Send` の
SAFETY コメントが要求する「`Mutex` 下でのみ `Batch` へ触れる」不変
条件は維持される。`#[cfg(test)] pub(crate) synchronize_with_gpu_
timestamps`（診断専用）が `MTLCommandBuffer::GPUStartTime`/
`GPUEndTime` を読むオブザーバの実装先。本番経路は追加の FFI 呼び出し
ゼロ（`docs/perf/metal-gemm-reuse-phase-breakdown.md` §2/§8 参照）。

## 10. bias 勾配 resident 化 vs upload_into 同期遅延の比較・採用決定（イシュー #1565）

### 10.1 背景

#1555 で `d_weight` GEMM（NT/TN）の同期境界を最適化した結果（§7.2・
`docs/perf/train-resident-grad-device-update.md` §5.2）、Metal reuse
学習 1 step のコマンドバッファ生成数・`waitUntilCompleted` 呼び出し回数は
`11 dispatch / 9 command_buffer / 9 wait` に収束したが、bias 勾配
（`Op::LinearResident` の `d_bias`。ホスト側 `reduce_to_shape` で計算後、
`MemoryOps::upload_into` でデバイスへ書き戻す経路）の `upload_into` が
`MetalContext::synchronize()` を防御的に 1 回呼ぶ点は残っている
（同 §5.2「bias 勾配 `upload_into` の防御的 synchronize 1 回に集約」）。
`docs/perf/train-resident-grad-device-update.md` §5.5 のフェーズ分解
実測は、この同期が `device_update` フェーズへ「同期点の移動」として
現れる（backward 内の GPU 完了待ちが bias `upload_into` の synchronize
先へ移動しただけで `step_total` 自体は 0.905 倍へ改善）ことを示した。
本節はこの残存同期を消す 2 案（案 A: bias 勾配 resident 化／案 B:
`upload_into` の同期遅延・条件付き省略）を比較し、採用案を記録する。
**本イシューはコード変更を行わない**（受け入れ条件）。

### 10.2 事前調査で確定した事実

1. **bias 勾配の縮約はホスト上の逐次 `f32` 加算という既存実装**である
   （事実の記述であり、この実装が規約上望ましいという主張ではない）。
   `crates/autodiff/src/grad.rs::reduce_to_shape` は
   `let mut reduced = vec![0f32; outer * inner];` に対して
   `reduced[o * inner + i] += data[src];` という単純な `+=` ループで
   縮約する（bias の場合、各出力列について行を昇順に加算）。
   `.claude/rules/coding-rust.md`「基盤方針」節の「勾配の長軸縮約
   （rmsnorm の `rstd` 二乗和・dw の行方向蓄積等）は `f64` アキュム
   レータで統一する」は一般原則として定義されており、汎用ホスト関数
   や bias 勾配を明示的な適用除外としていない。`reduce_to_shape` が
   現状 `f32` 逐次加算のままなのは、本イシュー（および先行する
   #1099〜#1564 系）が扱ってこなかった**既存実装の未整理点**であり、
   本規則の適用除外が確定している箇所ではない。
   このため、#1566 で「`reduce_to_shape` に bit 一致する Metal
   カーネル」を新規に書くという設計は、既存ホスト実装への追従を
   優先して数値契約の一般原則と整合しない縮約方式を GPU 側にも
   複製することになる。**この矛盾は本イシューでは解消しない**（本
   イシューの受け入れ条件は 2 案の比較・採用決定でありコード変更を
   行わない）。#1566 の実装着手前に、(a) `reduce_to_shape` を含む
   bias 勾配縮約の `f64` アキュムレータ化を数値契約に整合させる形で
   別途行うか、(b) 汎用ホスト関数・bias 勾配を対象外とする例外を
   `.claude/rules/coding-rust.md` 側へユーザー承認のうえ明示するか、
   いずれかを選択する必要がある。この選択自体は本イシューのスコープ
   外のため `.claude/rules/out-of-scope-tracking.md` の手順に従い
   Issue で追跡する（実機検証・bit 同一の狙いそのものは #1566 へ
   引き継ぐが、「見込み」の前提となるこの規約整合性の未決着を
   #1566 側の記録にも明記する）。
2. **`MetalMemory::upload_view`（`crates/backend-metal/src/memory.rs`）
   は `synchronize()` を呼ばない**（新規バッファへの書き込みのみで
   先行 GPU 書き込みを待つ必要がない）。
3. **`MetalContext::synchronize`（`synchronize_observed` 経由）は
   `slots.committed` を `mem::take` した結果が空なら
   `waitUntilCompleted` を 1 回も呼ばずに早期リターンする**。これが
   `11/9/9`（bias が複数あっても wait 増分が 1 のみ）の直接の原因:
   最初の `upload_into` が先行する resident 経路の encode-only
   dispatch を flush して待つが、2 個目以降の `upload_into` は
   `committed` が既に空のため実質 no-op。
4. **上記 3. は案 B（同期遅延・条件付き省略）の実効性を強く制約する**。
   `synchronize()` はバッチ単位（グローバル）で「何か pending か」しか
   判定しない。bias upload 時点では resident weight-grad の encode-only
   書き込みが実際に in-flight（同一 `GradStaging.buf` の別オフセット）
   であり、これは §3.6 の現行契約（GPU→ホストの可視性保証はコマンド
   バッファ `Completed` 到達後・「commit 後・完了前にホストが**同一
   バッファ**を読む/上書きすることは未定義動作」というバッファ粒度の
   fail-closed 判定）の下では synchronize が必要な正当なケースである。
   案 B を「オフセット単位で安全」と主張するには、(a) バッファ単位では
   なくオフセット/バイト範囲単位で衝突を判定する新しい追跡機構
   （`DeviceBuffer`／ハンドル単位の「最終書き込み世代」と「最終同期
   世代」の比較。`MetalContext::encode` 呼び出し箇所全て・`gemm.rs`／
   `sgd.rs`／`ops.rs` の書き込み系 dispatch 全てに影響する広範な変更）
   が必要、かつ (b) §3.6 の「バッファ粒度で fail-closed」という既存の
   保守的契約自体を「オフセット粒度でも安全」へ緩和する設計判断
   （Apple 側の保証根拠が必要／実証が難しい非決定的レースの領域）が
   必要になる。
5. **#1561/#1563（`d_input` GEMM の同期境界回収）との依存関係**:
   現在 `d_input` 側の `download` がまだ同期点を持っているため、案 B
   の「何もしなければ synchronize は no-op」という前提（今日の
   `11/9/9` の内訳）は #1563 が `d_input` の同期を削ると変わりうる。
   #1557 ツリーの終端状態（backward 開始〜step 終了間で host からの
   staging 書き込みをゼロにする）を基準に評価すべきであり、案 A
   （bias も resident 化しホスト書き込み自体をなくす）はこの終端状態と
   整合し #1561 と競合しない。
6. **実装量を正しく見積もる変種（案 A′）**: `gemm_fp32_strict_into`
   （NT/TN 分岐）はすでに `x_t`／`g` を device へアップロードして
   d_weight を書き込んでいる。bias 用に独立した新規カーネル呼び出しを
   作ると `g` を二重にアップロードすることになるため、実際に採用しうる
   形は「同じ `BackendOps` 呼び出し（非破壊の default メソッド拡張・
   `_tracked` 双子。#1555 と同じパターン）から d_weight と d_bias を
   1 回のアップロードで両方 encode し、同一ロック区間で failure_token
   を 1 箇所登録する」設計（案 A′）である。
7. **`ResidentResolver` トレイト（`crates/autodiff/src/tape.rs`）と
   `DeviceParamStore::fill_resident_weight_grad`
   （`crates/autodiff/src/optim/device_store.rs`）は非破壊 default
   メソッドとして追加された前例がある**。案 A′ でも同型の
   `fill_resident_bias_grad`（または既存メソッドのシグネチャ拡張で
   bias も同時に受け取る形）を同じパターンで追加でき、
   `host_grads_for_staging`（`device_store.rs` の `step()` 内で bias を
   集める箇所）を「resident 経由で埋まった bias は除外する」よう
   `resident_filled_slots` 相当の bias 版判定へ拡張する範囲も同型。
8. **`docs/device-memory-pool-design.md`（§3.3「Metal」・§3.5）との
   整合**: `GradStaging.buf` は `mem.alloc_zeroed` で確保される
   （プール経由になりうる）。案 A′（新たな encode-only writer が
   増える）は既存の「in-flight なら `pending_pool_returns` へ退避」
   不変条件（`record_pending_return`／`record_pending_merge` の
   `BatchSlots` クリティカルセクション内対応）でそのままカバーされる
   （新しい書き込み元が増えるだけで返却・合流順序は変わらない）。
   案 B（synchronize を省略する）は「返却・合流のタイミングが遅延する
   だけ」で `PoolStats` の不変条件自体は破らない。

### 10.3 比較表

| 比較軸 | 案 A′（bias 勾配 resident 化） | 案 B（`upload_into` 同期遅延・条件付き省略） |
|---|---|---|
| 実装量 | 新規 GPU 列縮約カーネル 1 本 + `BackendOps` 非破壊拡張 1 メソッド（`_tracked` 双子込み）+ `ResidentResolver` 拡張 + `device_store.rs` の bias 判定分岐（§10.2-6・7 の既存パターンに乗る） | 新規バッファ単位 dirty tracking 機構（`MetalBufferHandle` 世代カウンタ・全書き込み dispatch サイトへの計装）+ §3.6 契約緩和の設計変更（人間承認が要る独立の設計判断） |
| `StorageModeShared` 上の競合書き込み安全性 | host 書き込み自体が発生しないため §3.6 の懸念が構造的に消える | 既存のバッファ粒度 fail-closed 契約（§3.6）を緩和しない限り正当化できない。緩和には Apple 側の保証根拠が必要で `.claude/rules/security.md` の安全側文化と摩擦がある |
| 失敗トークン伝播（#1555 codex-review P0 契約） | 既存の `gemm_fp32_strict_into_tracked` と同一ロック区間・同一パターンに素直に乗る | 「同期を省略した」encode-only dispatch のエラーが `check_not_poisoned()` に伝播するタイミングがさらに遅延し得る |
| `DeviceParamStore` 側の変更範囲 | `host_grads_for_staging` から bias 除外判定を追加する程度 | 変更なしで済む可能性はあるが、実効的な synchronize 省略のためには結局「in-flight か」を `DeviceParamStore` 側が判定し `MemoryOps` 側へ伝える新しい引数／API が必要になり、結果的に変更範囲が同程度以上になりうる |
| #1564 の bit 同一要件との整合性 | §10.2-1 の `reduce_to_shape` が素朴な逐次 `f32` である事実を根拠に、bit 同一を狙える設計（実機検証は #1566 へ引き継ぎ） | 数値経路自体は変わらないため bit 同一に影響しないが、根本課題（同期の存在自体）は解消しない縮小策 |
| #1561/#1563 との依存関係 | 影響なし（ホスト書き込み自体をなくすため #1557 ツリー終端状態と整合） | #1563 が `d_input` 側同期を削った後は「bias upload 時点で他に pending が無い」という前提が崩れる暫定策になりうる（§10.2-5） |
| `docs/device-memory-pool-design.md` との整合 | 既存の pending 退避契約でそのままカバーされる（§10.2-8） | 返却・合流タイミングが遅延するのみで `PoolStats` 不変条件は破らない |

### 10.4 採用案の記録

**案 A′**（既存 `gemm_fp32_strict_into` と同一のアップロード・
failure-token 登録から d_weight・d_bias を同時に encode-only で書き込む
拡張）を採用候補として記録する。ただし本イシューはコード変更を行わない
ため、この「採用」は #1566 での実装着手を承認する設計判断としての記録
であり、bit 同一・非後退 A/B（#1564 の受け入れ条件）の確定は #1566 の
実機検証に委ねる。

### 10.5 却下理由

案 B（`upload_into` の synchronize 遅延・条件付き省略）は以下 2 点を
理由に不採用とする。

1. 実効性のある省略には `synchronize()` の粒度をバッファ単位から
   オフセット単位へ狭める新しい安全性保証が要り、これは §3.6 の既存
   fail-closed 契約の緩和に相当し独立の設計判断（人間承認）が必要になる。
2. #1561/#1563 が `d_input` 側の同期を削った後は前提（「bias upload
   時点で他に pending が無い」）が崩れる暫定策である。

### 10.6 #1566 への引き継ぎ

- 実装: `fill_resident_bias_grad` 相当の Metal 列縮約カーネル・
  `BackendOps` 拡張・`device_store.rs` 結線。
- bit 同一回帰テスト: 重み・bias 双方のホスト読み出し値が結線前と
  bit 同一であることの確認。
- 失敗トークン `_tracked` 経路のテスト。
- `command_batching_bench.rs` のカウンタ更新（現在の `11/9/9` からの
  変化予測と実測）。
- train reuse A/B（事前登録 `step_total` ≤ 1.00・5 run 中央値・
  checksum 一致）の実施。
- 案 A′ は既存 `gemm_fp32_strict_into`（`buffer.rs::write_slice_at` 等、
  既存 unsafe の枠内）の延長であり新規 `unsafe` を増やさない設計を
  意図している。#1566 実装時に unsafe が増える場合は security-auditor
  レビュー必須とする。
- tolerance／ガードレール閾値の変更は行わない。#1566 で bit 同一の
  実機確認が不成立でも、tolerance を緩和する方向ではなく実装を
  見直す方針とする。
- **§10.2-1 で記録した数値契約の未決着事項**: `reduce_to_shape` に
  bit 一致させる設計は `.claude/rules/coding-rust.md` の「勾配の長軸
  縮約は `f64` アキュムレータで統一する」一般原則との整合が未確認
  のまま。#1566 では (a) `f64` アキュムレータ化を数値契約に整合させて
  実装するか、(b) 例外を一次規約側にユーザー承認のうえ明示するかを
  決めたうえで着手する（`.claude/rules/out-of-scope-tracking.md` に
  従い別 Issue で追跡）。「bit 同一」を無条件の受け入れ基準として
  固定しない。

### 10.7 #1566 実装記録（Linux セッション。実機実測は Mac セッションへ引き継ぐ）

**§10.2-1 の判断（(a) か (b) か）**: 自動運転（ユーザー承認を得られない
セッション）のため安全側に倒し **(a)（`f64` アキュムレータ化による
新しい数値挙動の導入）は選ばない**。新設した GPU カーネル
（`gemm_bias_grad_reduce_f32`）・ホストフォールバック（`layout::
reduce_bias_grad_rows_host`）はいずれも `reduce_to_shape` の現行
アルゴリズム（行 0..M 昇順・`f32` 逐次 `+=`・初期値 `0.0f`）をそのまま
複製し bit 完全一致を狙う設計とした。(b)（例外の明示）についても、
本セッションはユーザー承認を経て一次規約（`.claude/rules/coding-
rust.md`）を書き換える権限がないため見送り、**未解決事項として引き継ぐ**
（一次規約は無変更のまま）。`reduce_to_shape` 全体（本イシューが触れない
`Op::Add`／`Op::Mul` の VJP・`Op::LinearAct` の bias 等、他の呼び出し
箇所）の `f64` アキュムレータ化可否も同様に未解決のまま。

**実装した内容**:

- `tensor-core::BackendOps::gemm_fp32_strict_into_with_bias_reduce_
  tracked`（非破壊拡張。既定は `bias` を無視して既存
  `gemm_fp32_strict_into_tracked` へ委譲し `Ok(false)`。CPU・CUDA は
  オーバーライドなし＝挙動変更ゼロ）。
- `backend-metal::gemm::MetalGemm::encode_weight_and_bias_grad_with_
  offsets`（NT/TN encode-only 経路。d_weight のディスパッチと同一
  `ctx.encode` 呼び出し内で `encode_dispatch_bias_grad_reduce`
  〈新設〉を追加ディスパッチする。`encode_calls` は増えない設計）・
  新規カーネル `gemm_bias_grad_reduce_f32`（`shaders/gemm.metal`）。
- `backend-metal::ops::MetalBackendOps::gemm_fp32_strict_into_with_
  bias_reduce_tracked`（トレイトオーバーライド。NN/TT・分類不能形状は
  ホスト経由〈`gemm_fp32_strict` → `upload_into` に続けて bias も
  `layout::reduce_bias_grad_rows_host` → `upload_into`〉で常に成功する
  ——既存 `gemm_fp32_strict_into_impl` と同じ「`Unsupported` を返さない
  理由」を踏襲）。
- `autodiff::tape::ResidentResolver::fill_resident_weight_grad` の
  シグネチャ拡張（`bias: Option<ResidentBiasTarget>` 追加・戻り値を
  `ResidentFillOutcome { weight_filled, bias_filled }` へ変更。
  `pub(crate)` トレイトのため呼び出し元・実装を同一 PR 内で揃えて
  更新）。
- `autodiff::optim::device_store::DeviceParamStore::
  fill_resident_weight_grad`: fresh 経路は上記の結合 API を 1 回だけ
  呼ぶ（weight・bias 同時）。weight tying（同一 backward 内で同一
  weight slot への 2 回目以降の寄与）分岐では、**bias 自身の slot に
  ついても独立に tie 判定・累積を行う**（`fill_bias_slot_via_host_
  reduce` 新設。理由は下記「発見した正当性の落とし穴」参照）。
- `autodiff::grad::vjp`（`Op::LinearResident` 分岐）: bias の
  `Op::ResidentLeaf` 解決を `fill_resident_weight_grad` 呼び出しより
  前へ移動し、`outcome.bias_filled` に応じて `reduce_to_shape` の
  ホスト計算をスキップする（weight の既存最適化と対称）。

**実装中に発見した正当性の落とし穴（当初計画からの設計変更）**: 当初の
計画は「weight tying が起きた場合、2 回目以降の呼び出しでは bias の
resident 化を試みず常に `bias_filled: false` を返す」という単純化を
想定していたが、これは以下の理由で誤りだと判明した——weight が tie
する（同一 `Op::LinearResident` weight leaf を複数回参照する）モデルは
通常 bias の `Var` も同時に再利用するため、1 回目（fresh）で bias が
resident 充填され `staging.filled[bias_slot]` に記録された後、2 回目
（weight tie）で `bias_filled: false` を返すと、grad.rs は 2 回目の
寄与だけを通常の `Gradients` へ push するが、`resident_filled_slots`
（`step()` 側の判定）は 1 回目の resident 充填を「新鮮」と判定して
デバイス側の値のみを信頼し、2 回目の寄与が silently に失われる
（`device_store.rs::resident_filled_slots` doc 参照）。この落とし穴は
`resident_bias_shared_grad_accumulates_matches_host_only_grad_path`
（新規テスト。修正前のコードで実際に FAIL することを確認済み——
`fill_bias_slot_via_host_reduce` を呼ばないよう一時的に patch した
状態で実行し、host-only 経路と食い違う〈`[0.9, 0.6]` vs `[0.15,
-0.15]`〉ことを実測確認した）で検出・修正した。

**Linux セッションでの検証**: `cargo test --workspace`（Linux で
実行可能な全クレート）全 green。`cargo check`／`cargo clippy -D
warnings` を `--target aarch64-apple-darwin`（`cfg(target_os =
"macos")` 限定コードの型検査。MSL 自体はコンパイルできない）で実行し
`fandhe-ai-backend-metal`（lib・`--tests`・対象テストファイル単体）が
いずれも警告ゼロで通ることを確認した。

**Mac 実機セッションへの申し送り（本セッションでは実施不可）**:

- `cargo test -p fandhe-ai-backend-metal --release --test gemm_fp32_
  strict_into_parity -- --ignored --nocapture`（新規 4 テスト・既存
  テストの非後退確認）。
- `crates/facade/tests/mnist_scale_train_reuse_bench.rs::mnist_scale_
  train_reuse_metal_batch_counters` の実測・アサーション値
  （現在の `11/9/9`）の更新（本ファイル §10.6 の想定どおり）。
- `metal_reuse_step_grad_bit_dump`（main/branch 比較。weight・bias
  とも bit 完全一致を確認）・`device_param_store_backend_parity`
  （Metal）の非後退確認。
- train reuse A/B（5 run 中央値・record_only・事前登録 `step_total ≤
  1.00`・checksum 一致・`--phases` の `device_update` 内訳）。
- `docs/perf/train-resident-grad-device-update.md` §8 として上記実測
  結果を追記する（本ドキュメントは実装記録のみで実測値は含まない）。

### 10.8 #1659 追記（2026-09-12 ユーザー承認 A・codex-review P1 是正）

§10.7 は自動運転セッションの判断として「(a)（`f64` アキュムレータ化）
は選ばない」を記録したが、PR #1659 の codex-review 指摘（新設した bias
勾配縮約が補償なしの `f32` 逐次和のままで `.claude/rules/coding-rust.md`
の勾配長軸縮約 `f64` アキュムレータ規約に反し、`[1e8, 1.0, -1e8]` の
ような相殺入力で寄与が失われる）を受け、ユーザーが **2026-09-12 に
選択肢 A「規約どおり `f64` 相当へ統一する」を承認した**。これにより
§10.2-1・§10.6・§10.7 が「未解決事項」として引き継いだ論点は解消済み。

**実装した数値方式**（`.claude/rules/coding-rust.md` の勾配長軸縮約
節と同型の使い分け）:

- ホスト経路（`crates/autodiff/src/eval.rs::reduce_bias_grad_rows`・
  `crates/backend-metal/src/layout.rs::reduce_bias_grad_rows_host`）:
  各列を `f64` アキュムレータへ蓄積し、最後に 1 回だけ `f32` へ
  downcast する。
- GPU カーネル（`shaders/gemm.metal::gemm_bias_grad_reduce_f32`。
  Metal は `double` 型非対応）: Neumaier 改良版 Kahan 補償和
  （`gemm_splitk_reduce` と同型。非有限入力では補正を適用しない）。
  **この実装形は §10.10 で scale 方式併用へ精密化済み**（当初版は
  有限入力の中間 overflow を防げないという codex-review 追加指摘を
  受けた是正。契約自体〈f64 相当への統一・REQ-2 判定〉は不変）。
- `m == 1`／`rows == 1` の直接コピー特殊扱い（符号付きゼロ保持。PR
  #1659 codex-review P2 是正）は不変（コピーのみで蓄積を経由しない
  ため f64/Neumaier 化の対象外）。

この結果、ホスト（`f64`）と GPU カーネル（Neumaier `f32`）は蓄積方式
が異なるため bit 完全一致しない。`crates/backend-metal/tests/gemm_
fp32_strict_into_parity.rs` の NT/TN テスト（GPU カーネル経路）は bias
部分の判定を `assert_bits_eq` から `fandhe_ai_backend_cpu::
assert_parity`（REQ-2 統一複合判定。相対誤差 1e-3 未満 または 絶対
誤差 1e-5 未満）へ切り替えた。NN/TT フォールバックテスト（ホスト
`reduce_bias_grad_rows_host` のみで完結）・weight 部分の判定は
bit 完全一致契約のまま不変。

`autodiff::grad::reduce_to_shape`（汎用縮約パス。weight 勾配・他の
呼び出し箇所）自体は本イシューでは変更しない（§10.2-1 が指摘した
`reduce_to_shape` 自体の `f32` 逐次和は既存の未整理点のまま残る）。

**Mac 実機セッションへの申し送りの更新**: §10.7 末尾の TODO リストの
うち bias に関する bit 完全一致確認は REQ-2 複合判定確認へ読み替える。

**訂正（PR #1659 codex-review 追加指摘）**: 上記初版は
`metal_reuse_step_grad_bit_dump` を「weight 勾配限定〈#1555 の受け入れ
確認〉のため対象外・変更不要」としていたが、これは誤りだった。同
テストは `Tape::param_grads_to_host`（統合版。weight・bias 双方を含む）
の戻り値を 10 step 分ダンプし main/branch の bit 表現を突合する
（`metal_reuse_step_grad_bit_dump.rs` doc「本テストが検証したいのは
`param_grads_to_host`（統合版）の戻り値が変更前後で bit 同一という
事実」参照）。本 PR の bias 数値方式変更（f32 逐次和 → f64 相当）に
より、bias を含む step の `grad[p][j]` は main（f32）と branch（f64
相当）で **bit 同一にならない**。さらに `step_device_param_store` が
この bias 勾配で SGD 更新した param を次 step の forward 入力にする
ため、この乖離は **step 0 以降のすべての step**（`grad`・`param`・
`loss`）へ伝播する（`param_grads_to_host_matches_host_only_path_two_
layer`〈`crates/facade/tests/device_param_store_grad_readout.rs`〉の
Linux 回帰で同型の乖離を確認済み。m ≥ 2 の bias 行で 1 ulp 差が生じ、
SGD 更新後のパラメータ・以降の forward/backward 全体に伝播する）。
このため Mac 実機セッションでの `metal_reuse_step_grad_bit_dump` の
main/branch 比較は、**bit 完全一致ではなく REQ-2 統一複合判定**（各
step の `grad`／`param`／`loss` 値を許容誤差内で突合）で行う。weight
のみの `resident_grads_to_host`（strict 版。本テストの比較対象外）は
影響を受けない。

### 10.9 #1659 codex-review 追加指摘の是正（2026-09-12・同一ユーザー承認 A の横展開）

§10.8 は `backend-metal` の bias 縮約（GPU カーネル・ホスト参照実装）
のみを f64 相当へ統一したが、`crates/autodiff/src/grad.rs` の
`Op::LinearResident`（resident 非対応バックエンドのフォールバック。
CPU／CUDA が常時到達）・`Op::LinearAct` の bias 縮約は `reduce_to_shape`
（汎用 `f32` 逐次和）のままだった。同一の `Op::LinearResident` が
実行環境（Metal resident 成功時は f64 相当／CPU・CUDA・Metal 非対応
形状のフォールバック時は f32）によって異なる縮約方式を使うという
不整合が残っており、`[1e8, 1.0, -1e8]` のような相殺入力で Metal
resident 経路とホストフォールバックが食い違うことが codex-review で
追加指摘された。

**是正内容**:

- `crates/autodiff/src/grad.rs` に `reduce_bias_grad(g, target_shape)`
  を新設: `g` が rank-2 かつ `target_shape` の総要素数が `g` の列数と
  一致する（典型的な bias `[n]` 縮約。`nn::Linear` の bias を含む）
  場合は `eval::reduce_bias_grad_rows`（f64 アキュムレータ）を使い、
  それ以外の broadcast 形状（`linear_act` が許容する `[1, n]` 等。
  `pub(crate)` 経由でのみ到達し `nn::Linear` からは到達しない）は
  既存の `reduce_to_shape`（f32 逐次和・任意 rank 対応）のまま維持する
  （安全側。汎用 `reduce_to_shape` 関数自体・`Op::Add`／`Op::Mul` 等
  bias 以外の呼び出しは変更しない）。
- `Op::LinearResident` のフォールバック（`!outcome.bias_filled`）・
  `Op::LinearAct` の bias 縮約の 2 箇所を `reduce_bias_grad` へ統一。
- `tensor-core::BackendOps::gemm_fp32_strict_into_with_bias_reduce_
  tracked` の doc（「走査順は行 `0..m` 昇順・初期値 `0.0f32`・単純な
  `+=`」という記述）を実装（ホスト `f64`・Metal Neumaier・REQ-2 複合
  判定）に合わせて修正。

**新たに顕在化した既存テストの前提崩れ（是正）**: `crates/facade/
tests/device_param_store_grad_readout.rs::param_grads_to_host_matches_
host_only_path_two_layer` が bias slot（出力層）で bit 不一致になった。
原因は `SequentialVars::forward`（host_model 側。`bound.forward`）が
次層が `ReLU` の場合のみ `Op::LinearAct` へ融合し、出力層（次層なし）
は非融合の `LinearVars::forward`（`Var::add` = `Op::Add`。汎用
`reduce_to_shape` のまま——ユーザー承認 A の対象外）を使う一方、
`forward_resident`（device_model 側）は常に `linear_forward_with_
activation`（`Op::LinearResident`。`act: None` でも同一 Op）を使う
という**既存の非対称**（今回のスコープ外）が、bias 縮約の数値方式
統一によって初めて可視化されたため。`Op::Add` の `reduce_to_shape` は
汎用パスのため変更対象外（コーディネータ指示）であり、代わりに当該
テストの判定を修正した: weight slot（rank-2）は bit 完全一致の
`assert_eq!` のまま、bias slot（rank-1）は `fandhe_ai_backend_cpu::
assert_parity`（REQ-2 統一複合判定）へ切り替えた。同型の理由で
`crates/autodiff/src/optim/device_store.rs` の
`param_grads_to_host_matches_host_only_path_bit_exact`（`MockDeviceOps`
経由）のコメントも「`m == 1`（本テストの入力）に限り bit 完全一致が
成立する」旨へ訂正した（同テスト自体は `x` が単一行のため実害なし）。

**§10.8 の訂正**: `metal_reuse_step_grad_bit_dump` を bias 変更の影響
対象外としていたのは誤りだった。§10.8 末尾に訂正を追記済み
（本節参照）。

### 10.10 #1659 codex-review 追加指摘の是正（2026-09-12・Metal 実装形の精密化）

§10.8・§10.9 が適用した Metal GPU カーネル側の実装形（単純な Neumaier
改良版 Kahan 補償和のみ。`isfinite(t)` で非有限を検知したら補正を
止める版）は、**有限入力の中間 overflow** を防げないと codex-review
から追加指摘された。契約自体（`.claude/rules/coding-rust.md` の
「勾配の長軸縮約は `f64` アキュムレータで統一する」・両実装間の一致は
REQ-2 統一複合判定）は不変で、Metal 側の実装形のみを精密化する。

**問題の再現**: 列 `[f32::MAX, f32::MAX, -f32::MAX, -f32::MAX]`（真値
は `0`）を単純な Neumaier 補償和で逐次加算すると、1 項目・2 項目の
加算時点で `f32::MAX + f32::MAX` が `+inf` へ overflow する。以降
`isfinite(t)` が常に偽になり補正が効かない単純加算（`+inf` のまま）へ
縮退するため、カーネルは `+inf` を返す。一方ホスト `f64` アキュムレータ
（`reduce_bias_grad_rows`）は `f64` の表現範囲内に収まるため正しく
`0` を返す。`+inf` 対 `0` は REQ-2 統一複合判定でも不一致になり、
codex ジョブが `block-priorities: P0,P1` で fail する状態が続いた。

**是正内容**: `crates/backend-metal/src/shaders/gemm.metal` に
`rmsnorm.metal::rmsnorm_ssq_add`（LAPACK SLASSQ 系 scale/ssq 方式）の
**線形和版**（二乗和ではなく符号付き単純和が対象）である
`bias_scale_sum_add` を新設し、`gemm_bias_grad_reduce_f32`（`m >= 2`
経路）の蓄積方式をこれへ差し替えた。各項を列内の最大絶対値
`scale` で正規化してから `[-1, 1]` の範囲で Neumaier 補償和
（`bias_kahan_add`。`rmsnorm.metal::rmsnorm_kahan_add` と同一ロジックの
自己完結複製——各 `.metal` ファイルは独立した `MTLLibrary` としてコン
パイルされるため直接呼べない）へ蓄積するため、部分和が行数 `m` で
有界になり中間 overflow が構造的に起きない。最終読み出しは
`scale * (acc + comp)` の 1 式のみで、`scale == 0`（全ゼロ列）→ `0`・
`scale == +inf`（符号付き無限大が確定）→ `±inf`／`NaN`・通常の有限列
→ 正しい和、のいずれも追加分岐なしに成立する（`gemm.metal` の
`bias_scale_sum_add` doc 参照）。`NaN`・符号付き `±inf`（`inf + -inf
== NaN`・同符号は `inf + inf == inf`）の伝播も明示的に扱い、ホスト
`f64` の逐次加算と同じ意味論に揃える。REQ-8 の手動境界チェック
（`if (gid >= p.n) { return; }`）は変更しない。`m == 1` の直接コピー
特殊扱い・resident/host の bias 比較（`assert_parity`。REQ-2 統一
複合判定）は不変。

数値契約自体（f64 相当への統一・Metal は Neumaier＋scale 方式・両者の
一致は REQ-2 判定）は変わらないため、`.claude/rules/coding-rust.md`
には実装形の精密化を追記するに留め、契約の記述は変更しない。

### 10.11 #1665 取り込み後の codex-review 追加指摘の是正（2026-09-12・scale を 2 のべき乗へ限定）

§10.10 が適用した scale 方式（列内の最大絶対値そのものを `scale` に
採用する版）は、**相殺入力での丸め誤差**を防げないと codex-review から
追加指摘された。`x / scale`・`acc *= ratio` の `scale`／`ratio` が
一般の実数（2 のべき乗とは限らない）であるため、これらの除算・乗算が
丸めを伴い、真値がちょうど相殺してゼロになる入力でも誤差が残る。契約
自体（f64 相当への統一・両実装間の一致は REQ-2 統一複合判定）は不変で、
Metal 側の実装形のみをさらに精密化する。

**問題の再現**: 列 `[1e8, -100000008.0, 8.0]`（真値は `0`）を旧 scale
方式で処理すると、1 項目 `x1=1e8` の時点で `scale=1e8` が確定し
`x1/scale=1.0`（exact）だが、2 項目 `x2=-100000008.0` は
`ax=100000008.0 > scale(1e8)` のため `scale` を `100000008.0` へ
更新する際の `ratio = 1e8 / 100000008.0` が `f32` で丸められる。この
丸め誤差が既存の `acc`（`1.0`）へそのまま乗算で伝播し、最終結果は
真値 `0` に対し `f32` で約 `2.04` という REQ-2（相対誤差 1e-3 未満
または 絶対誤差 1e-5 未満）に違反する誤差になる。

**是正内容**: `scale` を「列内で見た最大絶対値以下の最大の 2 のべき
乗」に限定する `bias_pow2_floor(ax)` を新設し、`bias_scale_sum_add` の
再スケール分岐（`ax > scale` の場合）を `scale = ax` から
`scale = bias_pow2_floor(ax)` へ変更した。`bias_pow2_floor` は `ax` の
IEEE754 ビットパターンから仮数部（下位 23 bit）をゼロクリアするだけ
（乗除算・超越関数を経由しない）で「`ax` 以下の最大の 2 のべき乗」を
exact に求める。2 のべき乗による除算（`x / scale`）は仮数部を変えず
指数部をずらすだけのため常に exact、2 のべき乗同士の比
（`old_scale / new_scale`）も常に 2 のべき乗になるため exact——両方の
丸め源が構造的に消える。

**`ceil` ではなく `floor` を採用する理由**: コーディネータの当初提案は
`scale = exp2(ceil(log2(ax)))`（`ax` 以上の最小の 2 のべき乗）だったが、
`ax` が `f32::MAX` 付近の場合これは `f32` で表現できない
（`f32::MAX` 自身の指数は 127 だが `ceil` 版は指数 128 を要求し、
`f32` の最大指数 127 を超えて `+inf` へ overflow する）。`floor`
（`ax` 以下の最大の 2 のべき乗）は `ax` 自身の指数をそのまま使うため
overflow せず、かつ exactness の要件（除算・比が exact になること）は
`floor` でも `ceil` と同様に満たされる（2 のべき乗であることが本質で
あり、`ax` 以上か以下かは無関係）ため、`floor` へ変更した（元の
提案からの逸脱。理由は本節に明記）。

subnormal（非正規化数）域まで `ax` が落ち込む極端なケースは
`bias_pow2_floor` が `0.0f` を返しうるため本方式の対象外とする
（REQ-2 の適用外。実務上の bias 勾配の値域では到達しない）。

**検証**: Linux で実行可能な Rust ホスト参照モデル
（`crates/backend-metal/tests/gemm_bias_scale_sum_host_model.rs`。
`gemm.metal` の `bias_scale_sum_add`／`bias_pow2_floor`／
`bias_kahan_add` を逐語移植）を新設し、以下を確認した:

- `preserves_cancelling_contribution_with_rounding_prone_values`:
  `[1e8, -100000008.0, 8.0]` → 真値 `0` と REQ-2 複合判定で一致
  （codex-review 指摘の直接再現・是正確認）。
- `avoids_intermediate_overflow_for_finite_max_magnitude_inputs`:
  `[f32::MAX, f32::MAX, -f32::MAX, -f32::MAX]` → 有限値・真値 `0` と
  REQ-2 複合判定で一致（§10.10 の中間 overflow 回避が本是正でも
  維持されていることの確認）。
- `preserves_non_cancelling_residual_contribution`:
  `[1e8, 1.0, -1e8]` → 真値 `1.0` と REQ-2 複合判定で一致。
- `matches_f64_reference_sum_for_mixed_magnitude_random_sequence`:
  桁の異なる値（`1e-3`〜`1e8` のスケールを乱数選択）が混在する 200
  要素の決定的乱数列で `f64` 逐次和（真値の近似参照）と REQ-2 複合
  判定で一致。
- `pow2_floor_is_exact_and_never_overflows_for_finite_input`:
  `bias_pow2_floor` 単体の性質（2 のべき乗の不動点・`f32::MAX` でも
  有限値を返す）を確認。

5 件すべて Linux 実行で green（`cargo test -p fandhe-ai-backend-metal
--test gemm_bias_scale_sum_host_model`）。gemm.metal のコメント・本節
を上記へ整合させ、`.claude/rules/coding-rust.md` の実装形記述も
「Neumaier + 2 のべき乗 scale」へ更新した（契約自体は不変のため
regression には当たらない）。実機（Apple Silicon）での MSL カーネル
本体の実行確認は Mac セッションへ申し送る（`gemm_fp32_strict_into_
parity.rs` の NT/TN テスト・NN フォールバックテストの非後退確認を含む）。

### 10.12 #1666 取り込み後の codex-review 追加指摘の是正（2026-09-12・`Op::Add` への横展開）

§10.9 は `Op::LinearResident` のフォールバック・`Op::LinearAct` の bias
縮約を `reduce_bias_grad`（f64 相当）へ統一したが、`nn::Linear` の
**既定 forward 経路**（`LinearVars::forward`。`matmul → add` の非融合
合成。`nn/linear.rs` doc「bias 加算は `Var::add` の broadcast に委ねる」
参照）は `Op::Add` の VJP を経由するため対象外のままだった。この結果、
同一の `Linear` 層でも forward 方式（`LinearVars::forward` か
`forward_with_activation`〈`Op::LinearAct`〉か、resident 経由か）に
よって bias 勾配の数値方式（`f32` 逐次和 vs `f64` 相当）が食い違う
不整合が残っており、`[1e8, 1.0, -1e8]` のような相殺入力で結果が変わる
ことが codex-review から追加指摘された。契約自体（f64 相当への統一・
REQ-2 統一複合判定）は不変で、適用範囲を横展開する。

**2026-09-12 ユーザー承認**: `Op::Add` VJP の broadcast 縮約のうち
**bias パターン**（`upstream: [m, n]` → `[n]`／`[1, n]` の行方向縮約。
既存 `reduce_bias_grad` の shape 構造判定と同一条件）に限り、共通の
`f64` ヘルパ（`reduce_bias_grad`）へ委譲する。それ以外の `Op::Add`
（bias パターンに一致しない一般的な broadcast）・汎用 `reduce_to_shape`
本体は不変。

**実装内容**: `crates/autodiff/src/grad.rs` の `Op::Add(a, b)` 分岐で、
`da`／`db` の計算を `reduce_to_shape(upstream, ...)` から
`reduce_bias_grad(upstream, ...)` へ変更した（`Op::Add` は可換なので
`a`／`b` どちらが bias でも対称に扱える。bias パターンに一致しない
呼び出しは `reduce_bias_grad` の内部で既存の `reduce_to_shape` へ
そのまま委譲されるため挙動を変えない）。

**新規回帰テスト**（`crates/autodiff/src/nn/linear.rs` の `LinearVars`
テストモジュール。ホスト同士の比較のため bit 完全一致で書ける）:

- `linear_vars_forward_bias_grad_preserves_cancelling_contribution`:
  `x` を全 `0` に固定して `pred = 0 + bias`（`Op::Add` の broadcast の
  みで決まる）とし、重み付き和 `L = sum(pred ⊙ s)`（`s = [1e8, 1.0,
  -1e8]`）の `dL/dbias` が `f32` 逐次和なら失われる寄与（真値 `1.0`）を
  保持することを確認する（`LinearVars::forward` 経由の直接的な相殺
  入力回帰テスト）。
- `add_path_bias_grad_matches_linear_act_bias_grad_bit_exact`:
  同一の `x`／`weight`／`bias`／`target` に対し `LinearVars::forward`
  （`Op::Add` 経由）と `forward_with_activation`（`Op::LinearAct` 経由。
  `Activation::None`）の bias 勾配が bit 完全一致することを確認する
  （fresh〈非融合〉と fused の数値方式統一。resident 側の一致は
  `crates/facade/tests/device_param_store_grad_readout.rs::param_grads_
  to_host_matches_host_only_path_two_layer` が既存でカバーする——この
  横展開により同テストの bias slot も理論上は bit 完全一致に戻る
  はずだが、判定を `assert_parity` から `assert_eq!` へ戻す変更は
  本イシューのスコープ外として見送り、既存の REQ-2 判定のまま維持する
  ——安全側かつユーザー指示に含まれないコード変更を避けるため）。

いずれも Linux 実行で green（`cargo test -p fandhe-ai-autodiff --lib
nn::linear::`）。`.claude/rules/coding-rust.md`・`docs/perf/train-
resident-grad-device-update.md` の bias 追記も本節の内容へ整合させた。
実機（Apple Silicon・CUDA）での forward/backward 経路混在時の非後退
確認は Mac／GB10 実機セッションへ申し送る。

### 10.13 #1666 codex-review 指摘を受けた判定契約の 2 層構造化（2026-09-12。§10.14 で置換済み・経緯のみ）

§10.8〜§10.12 が繰り返し使ってきた「REQ-2 統一複合判定」（bias 勾配の
Metal カーネル・ホスト `f64` 参照実装間の一致判定）は、契約 PR #1666
（bias 縮約判定方式そのものを扱う別 PR）への codex-review 指摘
（P1「除外範囲を事前判定できる検証可能な契約にせよ」・追加 P1「`O(n·ε²)`
が計算不能」・P2「`f64` 逐次和と厳密和の混同」）を受け、以後 **2 層
構造**へ改める（初版は `O` 記法・「真値」表現を含んでいたため本節で
明示式・用語へ確定させた）:

- **参照値**: `S_ref` は入力列 `xs` をホスト `f64` で **index 順に
  逐次加算**した和（`reduce_bias_grad_rows_host`／`eval::reduce_bias_
  grad_rows` と同じ縮約順序。「厳密和」「真値」という語は使わない
  ——`S_ref` はあくまで参照実装が計算する具体的な値）。`y_ref` は
  `S_ref` を 1 回 downcast した `f32`。
- **Tier A（全入力に常に適用）**: Metal bias 勾配 `y_metal` と `y_ref`
  の差が、明示式の理論上界
  `|y_metal − y_ref| ≤ (3 + n·ε32) · ε32 · Σ|x_i|`
  （`ε32 = 2^-24`・`n` は縮約要素数〈行数 `m`〉・有効範囲
  `n < 2^24`。`O` 記法は使わない）を満たす。`Σ|x_i|` はホスト `f64`
  で index 順に累積する。導出・Rust ホストモデルでの実測
  （`crates/backend-metal/tests/gemm_bias_scale_sum_host_model.rs::
  {tier_a_holds_for_cancelling_extreme_magnitude_sequence,
  tier_a_holds_for_existing_rounding_prone_and_overflow_cases,
  tier_a_holds_for_high_kappa_random_columns,
  tier_b_predicate_selects_expected_cases_and_matches_assert_parity}`）
  は同ファイルのコメントを正とする（観測最大比 ≈ 3×10⁻⁸ で加法定数
  `3` に対し十分な安全マージンを確認済み）。
- **Tier B（REQ-2 複合判定）**: `(3 + n·ε32)·ε32·Σ|x_i| ≤
  max(1e-3·|S_ref|, 1e-5)` が入力から事前に成立する列（条件数
  `κ = Σ|x_i| / |S_ref|` の上限と等価）にのみ、従来どおりの相対誤差
  1e-3 未満 または 絶対誤差 1e-5 未満（`assert_parity`）を適用する。
  不成立列（例: `[2^48, 2^24, 1, -2^48, -2^24]`。`κ` が極端に高い）は
  Tier A のみで検証する。逆に、条件数の低い列（例: `[3.0, 4.0,
  -2.0]`）は Tier B が成立し `assert_parity` を実際に適用できる
  （両者の機械検査は `tier_b_predicate_selects_expected_cases_and_
  matches_assert_parity` 参照）。

**§10.8〜§10.12 の「REQ-2 統一複合判定」という表現は、この 2 層構造の
うち Tier B を指すものとして読み替える**（過去の記述自体は変更せず、
本節を追記することで用語を整合させる）。契約の正本・詳細な導出・
実測記録は `docs/metal-grad-reduction-parity-judgment-decision.md`
（予定。契約 PR #1666 側）に置き、本 doc では重複記載しない。

本節自体はドキュメント整合のみでコード変更を伴わない
（`crates/backend-metal/src/shaders/gemm.metal::bias_scale_sum_add`・
`bias_pow2_floor`・`bias_kahan_add` は §10.11 の実装のまま不変）。

### 10.14 判定契約の緩和を撤回し Metal カーネルを binary64 加算のソフトウェアエミュレーションへ置換（2026-09-12。最終形）

§10.10〜§10.13 は「Metal は `double` 非対応」を前提に f32 のみの補償和
（Neumaier + 2 のべき乗 scale）で「`f64` 相当」を狙い、ホスト `f64` 逐次和と
一致しない相殺列（`[2^48, 2^24, 1, -2^48, -2^24]` 等）を判定契約側
（Tier A 理論上界／Tier B 条件付き REQ-2 判定・`n < 2^24` 上限・非有限値
クラス一致）で吸収しようとしていたが、契約 PR #1666 への codex-review は
「補償項自身の丸めで寄与が失われる」「subnormal で scale がゼロになる」
「REQ-2 の適用範囲を承認なしに狭める」等の P1 を繰り返し指摘し、判定契約の
緩和では収束しなかった。本節で方針を転換し、**契約は緩めず実装側を
ホストと同一の演算列にする**:

- `gemm.metal::gemm_bias_grad_reduce_f32` の `m >= 2` 経路を、**IEEE 754
  binary64 の逐次加算（最近接偶数丸め）を 64bit 整数（`ulong`／`long`）
  演算で忠実に再現する**ソフトウェアエミュレーション（`bias_f64_widen`／
  `bias_f64_add`／`bias_f64_narrow`／`bias_clz64`）へ置き換えた。演算列は
  ホスト参照実装（`eval::reduce_bias_grad_rows`／`layout::
  reduce_bias_grad_rows_host`。`acc: f64 = 0.0` から index 順に加算し最後に
  1 回 `as f32`）と同一であり、**結果は bit 完全一致**する（NaN のみ payload
  がハードウェア依存のため quiet NaN へ正規化し、クラス一致で比較する）
- ホスト側の逐語モデル `crates/backend-metal/src/soft_f64.rs`
  （`widen_f32_bits`／`add_f64_bits`／`narrow_f64_bits`／`sequential_sum_f32`）
  を新設し、Rust の `f64` 実演算と `to_bits` で一致することを Linux 実行
  可能なユニットテストで検証する（ランダム 400 万組・指数差 0〜70 の総当たり
  ・全 f32 subnormal・f32 指数境界〈overflow／subnormal／underflow〉・
  codex-review の名指しケース）。`bias_scale_sum_add`／`bias_pow2_floor`／
  `bias_kahan_add` と旧ホストモデル `tests/gemm_bias_scale_sum_host_model.rs`
  は撤去
- 実機テスト `tests/gemm_bias_grad_reduce_bit_match.rs`（`#[ignore]`）で
  GPU カーネル・ホスト参照実装・逐語モデルの 3 者 bit 一致を名指しケース
  （相殺・中間 overflow・subnormal・非有限値・符号付きゼロ）込みで確認し、
  `tests/gemm_fp32_strict_into_parity.rs` の bias 比較を `assert_parity`
  から `assert_bits_eq` へ、`crates/facade/tests/device_param_store_grad_
  readout.rs` の bias slot を `assert_parity` から bit 比較へそれぞれ戻した
  （M4 Max 実機で全 pass・2026-09-12）
- これにより §10.13 の Tier A/B・`n < 2^24` の `InvalidArgument` 要件・
  非有限値クラス一致規則はいずれも不要になり、**bias 勾配は weight 勾配と
  同じ bit 完全一致契約**へ揃う。tolerance 定数（`RELATIVE_TOLERANCE`／
  `ABSOLUTE_RESCUE_THRESHOLD`）・`docs/spec/`・REQ-2 の適用範囲はいずれも
  不変であり、契約 PR #1666（Tier A/B の明文化）はマージ不要（superseded）
- 64bit 整数はループ添字用途で既に他シェーダ（`mse.metal`・`rmsnorm.metal`
  ・`softmax.metal`）が使用しており、M4 Max（Apple9 ファミリ）で実行時
  コンパイル可能なことを確認済み。64 以上のシフトは MSL・Rust とも未定義
  動作／panic のため、桁合わせ・subnormal 化の経路は分岐で除外してから
  shift する。1 出力列あたり `m` 回の整数演算（各数十命令）であり、
  GEMM 本体に対して無視できる規模だが、reuse `step_total` の再計測は
  本節時点では未実施（並走ビルド中はベンチを行わない規約のため。必要なら
  `docs/perf/train-resident-grad-device-update.md` §9 の手順で再計測する）

