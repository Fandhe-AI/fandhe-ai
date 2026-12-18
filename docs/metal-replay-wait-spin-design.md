# Metal 再生の cb 完了を spin で見つける設計（設計記録）

## 0. 位置づけ・承認根拠・境界・推奨

- **承認根拠: なし**。本記録はコード・既存の記録・設計調査の試作値を読んだ設計の記録までで、得ていない承認は書かない。`crates/`・`docs/spec/`・公開面・依存・許容誤差・数値の契約は変えない。Mac での新しい計測はしていない
- イシュー #5264、親 #5263（Phase 11）。書式は [`decision-record-template.md`](decision-record-template.md)、兄弟の記録は [`metal-replay-next-step-prefetch-design.md`](metal-replay-next-step-prefetch-design.md)・[`metal-replay-nonfinite-gpu-check-design.md`](metal-replay-nonfinite-gpu-check-design.md)。#5232 の所有者判断（CE はホストのまま・待ちは 2 回のまま）は設計の範囲を決める根拠としてだけ引く
- 所有者の決定（2026-12-18、#5264 本文）: 失敗契約は本記録で詰め、**契約の変更になるなら所有者が再承認する**。spin は opt-in（既定は wait）
- 行番号は main `6d75a249d` で `grep -n` し直した。試作の値は**診断値**（使い捨ての合成カーネル試作。リポジトリに含まれない）で、判定にも baseline にも使わない。測定条件は §1.2
- 対象は再生ループ（`crates/autodiff/src/replay/run.rs`）の待ち 2 回（Metal）。MLX `step_compile` との差 333.4 µs（`perf/train-c3-step-breakdown.md` §42）のうち、cb の境界ごとの「完了通知」の遅れを削る

### 0.1 推奨

**形 (ii)「event の時点で読み、status 確認は読みの後ろへ回すが、`commit_adamw` と外から見える結果の確定は確認の後」を目標形にし、段階 1（形 (i)）から入れる。**

| 点 | 内容 |
|----|------|
| 今の契約（commit の前に cb の成功を確認する）を変えるか | **(ii) は変えない**。変えるのは (iii) だけ |
| ただし (ii) で変わること | wait 1 で cb1 の出力を、cb1 の成功確認の**前**にホストが読む（読んだ値は確認の後でしか durable に使わない）。段階 2 に入る前に所有者の承認が要る（§7 の 1） |
| 段階 1 | 形 (i)。status を spin で待つだけ。event・読み順の変更なし。契約不変。承認は spin の CPU 費用の opt-in（§7 の 2）だけ |
| (iii) | 推奨しない。入れるなら失敗契約の変更として**実装の前に所有者の承認が要る**（§7 の 3） |

見込みは診断値からの読み替えで未測定（§2.2）。(ii) は (i) より約 65 µs（約 1.2%）の上積み。段階 2 は、段階 1 の実測で上積みが残るときだけ起こす。

## 1. 今の待ちと確認の流れ

### 1.1 コードの位置（main `6d75a249d`）

| 段 | 場所 | 内容 |
|----|------|------|
| 待ち | `run.rs:1412`（`wait`）・`:1418`（`wait_uncounted`） | `ops.synchronize_device()` → 失敗トークンの `take()`・poisoned 検査。**待ちと確認が 1 呼び出し** |
| 待ち 1 | `run.rs:1544`（`run_first`） | cb1 は待ちの中で commit される。続いて `host_phase`（`:1546`・定義 `:1895`）: `download_many` → CE → dlogits の upload |
| cb2 の準備 | `encode_update`（`:2237`）の `snapshot_reserve`（`:2248`）→ `Stage::StateDirty`（`:2249`） | 以後の失敗は状態も poison（`fail`。`:1376`） |
| 待ち 2 | `run.rs:1576`（`run_second`）→ 非有限の検査（GPU は `:1579`）→ Diverged は `restore_reserve`（`:1585`）＋待ち 3（`:1587`）→ `commit_adamw`（`:1590`） | 待ち・トークン・検査がすべて通った後にだけ `commit_adamw`（`run.rs` 冒頭の不変条件・`state.rs:619`） |
| Metal の同期 | `ops.rs:4403`（`synchronize_device`）→ `context.rs:857`（`synchronize`）→ `:889`（`synchronize_observed`。`waitUntilCompleted` は `:905`・`:923`）。`flush_locked`（`:814`）が `endEncoding`＋`commit` | ロックを持ったまま待つ。待ちの後に同じ関数が status（`:930`）・`error()`・status の束（#4365）・失敗トークン・`pending_pool_returns` の合流を行う |
| 読み書きの同期点 | `memory.rs:409`（`download_many`。同期は `:424`）・`:448`（`upload_into`。同期は `:480`）・読み `:349`（`read_synchronized`。内部の `unsafe` は `buffer.rs:299-308`・`memory.rs:525`） | どちらも全 committed を待つ |

- 再生の定常では `host_phase` の `download_many`・`upload_into`（`run.rs:1994-1995`）の時点で committed は空なので、memory.rs の同期点は実質 no-op。効くのは (ii) の「未確認の cb が残る間の読み」と、再生の外から同じ context に入る呼び出し（§4.4）

### 1.2 診断値（設計調査の試作。合成の 2 cb 構成・cb1 約 2.2 ms・cb2 約 2.6 ms・ホスト処理は busy。`<metal-node>`（Mac mini M4）・release・5 round × 300 step の中央値・実機の C3 ではない）

| 項目 | 値 |
|------|-----|
| GPU 終了 → ホストが気づく | `waitUntilCompleted` 約 141 µs／別スレッドで core を温めて wait 約 103 µs／event の spin 約 41 µs／status が Completed になるのを spin 約 110 µs（1 round・ゲートなしの probe） |
| step（基準 5424〜5451 µs）との差 | core を温めるだけ −121／event の spin −255〜−274（確認は最後にまとめて待つ測り方） |
| 切り分け | 差のうち約 120 µs は core が起きたままになる効果、約 135 µs（2 cb 分）が event の経路の効果 |
| event の時点で読んだ出力 | 完了後の値と全件一致（3000 step × 16384 要素。合成カーネル 1〜2 個・encoder 1 個の cb） |
| CPU | spin の間 1 core をほぼ使い切る（約 101%） |

- event の時点は status が Completed になる約 70 µs 前（41 vs 110 µs）。**この 70 µs が event の利得の正体**で、完了を確認してから読む形では残らない

## 2. 失敗契約（中心）

### 2.1 今の契約（守るもの）

1. **C1**: `commit_adamw` は、待ち・失敗トークン・非有限の検査がすべて通った後にだけ呼ぶ
2. **C2**: cb の失敗（`status == Error`・失敗トークン・status の束の非 0）は `Err` になり、段階（`Stage`）で `NotRun`／`Poisoned` へ分類される。**Diverged として返さない**（A08。失敗を非有限の正常な経路に化けさせない）
3. **C3**: cb1 の失敗は `Stage::Active`（計画だけ poison・状態は無傷）。cb2 の失敗は `StateDirty`（状態も poison）
4. **C4**: `Applied` を返した時点で、その step の全 cb は成功確認済み。呼び出し元・`export`・`try_record` が見る結果は確認済みの状態だけ
5. **C5**: タイムアウトで成功を推定しない。待ちが長引いても今は Metal が cb を Error で終えるまで待つ（有限の上限は無い）

### 2.2 3 形の比較

見込みは §1.2 の 1 cb あたりの値から読み替えた**未測定**の目安（基準は C3 の allin 5555.9 µs。§42）。

| | (i) 確認してから読む | (ii) event の時点で読み、確認は読みの後ろ。commit は確認の後 | (iii) 確認を次の cb の launch の後ろへ回し、commit もその前に起きうる |
|---|---|---|---|
| 内容 | spin は完了の検出だけ。status の Completed／Error を spin で待つ。event 不要 | wait 1 だけ event の時点で cb1 の出力を読み、確認は CE の後・dlogits の upload の前。wait 2 は確認してから読む | wait 2 の event で非有限フラグを読み `commit_adamw` して返し、確認は次 step の cb1 を commit した後 |
| C1 | 保つ | 保つ（wait 2 は確認の後に commit） | **変える**（commit が cb2 の確認より前） |
| C2・C3 | 保つ | 保つ（確認は cb2 の commit より前・状態を書く前。§2.4 の位置） | 失敗の分類が遅れる（cb2 の失敗が次 step の呼び出しで表に出る） |
| C4 | 保つ | 保つ | **変える**（`Applied` を返しても cb2 は未確認。`finish` の後の `export`・`try_record` は確認の同期を強制する必要） |
| 見込み | 約 −120 µs（core を温める効果。同一スレッドの spin 形は未測定）。約 2.2% | (i) に wait 1 の約 65〜70 µs を上積みし約 −185 µs。約 3.3%。確認が CE の後までに終わる（status が約 70 µs 遅れて Completed になる）ことが条件で、未測定 | 試作の上限 −255〜−274 µs。約 4.8%。(ii) に wait 2 の約 70 µs を上積み |
| wait 2 の利得 | core の分だけ | なし（flag の読みは小さく、`commit_adamw` が確認の後。完了検出が約 110 µs で頭打ち） | あり（確認が次 step の launch の裏に隠れる） |
| 危険 | CPU 約 100%/core のみ | event の時点の読みが CPU から見えること（文書は signal の順序までしか保証しない。§5）。確認前の読みの値が確認後にしか durable にならない配線の誤り | 失敗の検出遅れ（最大で次の cb1 の encode〜commit の分。その間の cb は無駄）・`reserve` が `commit_adamw` で捨てられた後に cb2 の失敗が分かる（今も失敗時は `restore_reserve` を呼ばず poison するが、将来 reserve から戻す余地を塞ぐ）・Applied の誤認・失敗の step への帰属がずれる |

**選択**: (ii) を目標形にし、(i) を段階 1 とする。理由は、(iii) の上積み約 70 µs（約 1.3%）が C1・C2・C4 を同時に変える代償に見合わないこと（A08・`security.md`）、(ii) は C1〜C4 を保ったまま wait 1 の約 70 µs を取れる唯一の形であること、(i) は event・可視性・読み順の変更を要さず最小の承認で入ること。**(ii) の wait 2 に event を使わない**（利得が無く、使うと確認前の読みが増えるだけ）。

### 2.3 失敗の検出と扱い（(i)・(ii) 共通）

| 事象 | 検出 | 扱い |
|------|------|------|
| cb が Error | spin のループが一定回数ごとに status を読み、`Error` を見たら spin を抜けて既存の確認（`synchronize_observed` の status・`error()`・失敗トークンの伝播）へ入る | 今と同じ `Err`（C2）。event は Error の cb では signal されない見込みだが**試験していない**ので、検出を event の到着に依存させない |
| event 不着（signal が来ない・signal を積み忘れ） | spin に上限（予算）を置く。超えたら spin を捨てて今の `waitUntilCompleted` へ落とし、完了を確認する | **失敗ではなくフォールバック**（今と同じ待ち。C5）。落ちた回数は診断カウンタで数える。**status が Completed なのに event が未到着**は食い違いなので `Err`（fail-closed）。status の Completed（フォールバックの待ちの後も）を見た後に `signaledValue` を読み直し、なお届かないときだけ `Err`（読みの間の競合で誤検出しない） |
| タイムアウト | 上の予算超過。値は実装で決め測定で確かめる（CPU を燃やす上限であり、成否の判定には使わない） | フォールバック。成功と推定しない |
| 失敗トークン・status の束（#4365） | 確認（reap）の側でだけ読む。status の束は cb が成功したときだけ有効なので event の時点では読まない | 今と同じ。確認の位置が変わるだけ |
| 非有限（Diverged） | flag の読みは `commit_adamw` の前（今と同じ） | Diverged の返却・`restore_reserve`・待ち 3 は**すべて確認の後**。確認が `Err` なら Diverged でなく `Err`（`host_phase` が `HostCe`・`AfterWait1Pooled` を `Launched::Done(Diverged)` で返す経路にも確認を入れる） |
| `pending_pool_returns` の合流 | 確認の側（今と同じ。event の時点では合流しない） | 確認前に解放されたバッファは保留のまま |

### 2.4 (ii) の確認の位置（実装で動かさない）

- **wait 1**: event を観測 → `host_phase` が cb1 の出力を読み（確認なし）→ CE・dlogits をホストで計算 → **dlogits・bias 勾配の upload の前に cb1 を確認**（status が Completed になるまで spin。多くは既に Completed）→ upload → `encode_backward`・`encode_update`（`snapshot_reserve`・`StateDirty` はこれより後）。確認が `host_phase` の中・状態へ書く前にあるので、cb1 の失敗は今と同じ C3（`Stage::Active`）のまま。`host_phase` が Diverged で早期に返る前にも確認する
  - 候補としたもう 1 つの位置「cb2 の commit の前」は採らない: `encode_update` の後なので cb1 の失敗が `StateDirty` に変わり C3 を崩す。`upload_into` の同期を通せば確認済みで no-op になるので、upload 用の「未確認で書く」変種も要らない
- **不変条件 I（backend-metal）**: `observe_event` で読みを許し status を未確認のバッチが残る間は、次の commit（`flush_locked`。自動 flush を含む）の前にそのバッチを確認する。対象はこのバッチだけで committed 全般ではない（`synchronize_coalesced` の待ち 1 回の契約と衝突させない）。呼び出し側の配線の誤りがあっても cb2 の一部が cb1 の確認前に走らない。`flush_locked` が `Result` を返す形へ変わる
- **wait 2**: event を使わず、status を spin で待って確認 → 非有限 flag の読み → `commit_adamw`（(i) と同じ）

### 2.5 AdamW 状態・StateDirty との整合（まとめ）

- `commit_adamw` は host のスカラー（`scalars`・`reserve` の破棄）だけを動かす。params・m・v はデバイス上で cb2 が書く。(i)・(ii) は C1 により、cb2 が失敗した step ではスカラーが進まず、`StateDirty` として状態ごと poison される（今と同じ）
- (iii) で cb2 が失敗した場合: スカラーは進み `reserve` は捨てられ、次 step の cb1（forward のみ・params を書かない）が走った後に確認が `Err` を返し poison する。呼び出し元には既に step N の `Applied` が返っている
- 失敗の最大の影響は (i)・(ii) とも今と同じで、params・m・v の世代を信用しない（poison）ことに帰着する

## 3. CPU 費用・A'・スイッチ

- **費用**: spin の間 1 core を使い切る（試作 約 101%）。1 step の約 9 割が待ちなので、プロセスの CPU 時間はほぼ 1 core 分。電力・発熱・ほかのプロセスとの競合（SoC の電力予算を GPU と共有する）は**測っていない**。ロックを持ったまま spin するので、同じ context に入る別スレッドは待たされる（今の待ちと同じ）
- **A'（sleep してから最後だけ spin）**: 前 step の待ち時間から次の待ちの終わりを推定して sleep し、残りの 100〜300 µs だけ spin する。CPU を減らせるが、core が眠ると「core を温める」効果（約 120 µs）が減る。cb の GPU 時間が揺れると外れる（G1・G2 は 5 round で ±数十 µs）。**本記録では実装しない**。(i)・(ii) の実測後、CPU 費用が問題になったときの調整として別イシューにする
- **スイッチ**: プロセス全体の診断用スイッチ。`replay/wait_switch.rs`（`prefetch_switch.rs` と同形の `AtomicBool`。既定 false）・`diag.rs` に `#[doc(hidden)] pub fn __set_replay_wait(spin: bool)`・`__replay_wait()`（前例 `__set_replay_prefetch`・`diag.rs:57`）。**読むのは `ReplaySet` の構築時だけ**で（`set.rs:301` の `prefetch` と同じ）、これから作る集合にだけ効く。環境変数は読まない
- **CLI**: `crates/facade/examples/c3_train_breakdown.rs` に `--replay-wait wait|spin`（既定 wait。`--replay on` と併用・`--device metal` 専用。検査は `--replay-nonfinite`・`--replay-prefetch` の引数検査と同じ位置）。出力の JSON には `replay_wait` と spin の診断カウンタ（spin 回数・フォールバック回数）を足す（wait のときは出力不変）
- 段階 2 の追加条件: `spin` は `NonFiniteMode::Gpu` のときだけ許す（検査部品の「走った」ビット〔`NONFINITE_RAN_BIT`〕は step の先頭でリセットされ、cb の最後の検査 dispatch が立てる。event の時点で読んだ flag にそれが無ければ `Err`＝古い値を読んだ検知。**同じバッファの可視性の証明にはならない補助の検知**）

## 4. ファイル単位の設計

### 4.1 backend-metal

| ファイル | 変更 |
|----------|------|
| `context.rs` | **段階 1**: `synchronize_observed` の待ちの primitive を差し替え可能にし、spin 版（`status()` が `Completed`／`Error` になるまで `spin_loop`。N 回ごとに経過を見て予算超過なら `waitUntilCompleted` へ落とす）を足す。確認の尾（status・`error()`・status の束・トークン・プール合流）は**そのまま**。呼び出し口は `synchronize_spin`（ロックを持ったまま）。spin 用の診断カウンタ（回数・フォールバック）を `AtomicUsize` で足す。**段階 2**: `MTLSharedEvent`（`device.newSharedEvent()`）を context が 1 個持ち、`BatchSlots` のロック下で単調増加の値を割り当て、`flush_locked` が `endEncoding` の後・`commit` の前に `encodeSignalEvent_value` する（encoder が開いたままだと積めない。出典 §9）。自動 flush（256 dispatch）の cb にも積む。`Batch` に signal の値を持たせる。`observe_event`（event の値が届くまで spin。status を N 回ごとに見て Error なら抜ける。予算超過は §2.3 のフォールバック）と、確認だけを行う `confirm_committed` を足す。不変条件 I（§2.4）を `flush_locked` の先頭に入れる |
| `ops.rs` | `synchronize_device_spin`（段階 1）・`wait_device_event`・`confirm_device_wait`（段階 2）を `BackendOps` の Metal 実装として足す（`ops.rs:4403` の `synchronize_device` と並べる） |
| `memory.rs` | `download_many`（`:409`）に並べて**未確認で読む変種**（段階 2。`MemoryOps` の既定実装つきメソッド。Metal は同期を省いて `read_synchronized`〔`:349`〕を呼ぶ）。**前提を実装で検査**: 全 committed の signal 値が観測済みで open な batch が無いときだけ同期を省き、そうでなければ今の `synchronize_coalesced` に落ちる（fail-safe）。既存の `download_many`・`upload_into`・`zero_fill` は同期を省かない（再生の外の呼び出し元が確認なしで読む経路を作らない） |
| `buffer.rs` | `read_to_vec` の SAFETY 文（`:300-308`。「書き込み完了の同期は呼び出し元契約」）に、段階 2 の条件（event の観測済み）を足す書き換えが要る（`unsafe` ブロックは増えない） |

### 4.2 tensor-core（内部クレート。`BackendOps`・`MemoryOps` に既定実装つきを足す）

| メソッド | 既定実装 | 理由 |
|----------|----------|------|
| `BackendOps::synchronize_device_spin` | `synchronize_device()` を呼ぶ | CPU・CUDA・ROCm では spin に意味が無く、待ちの結果は同じ。`synchronize_device` の既定（`Unsupported`。`backend_ops.rs:4857`）と違い fail-closed にしないのは、委譲で成否が変わらないため（`submit_device_work` が no-op の `Ok` なのと同じ判断。`:4873`）。ただし CLI は Metal 以外の `spin` を拒否する |
| `BackendOps::wait_device_event`・`confirm_device_wait`（段階 2） | 前者は `synchronize_device()` ＋ 「確認済み」を返す／後者は `Ok(())` | 既定は今と同じ待ち＋確認を前者が済ませる |
| `MemoryOps::download_many_unconfirmed`（段階 2） | `download_many` | 既定は今と同じ（待って確認してから読む） |

- 公開面: `tensor-core` は内部クレート（`docs/compat-api-scope.md` §0）で、facade は変えない。`crates/facade/tests/api_surface.rs` の否定ガードも変えない。既存の実装を壊さない非破壊拡張（前例 `submit_device_work`〔#5007〕）。`__set_replay_wait` は `autodiff` の `#[doc(hidden)] pub` で facade では再公開しない（前例 `__set_replay_prefetch`）

### 4.3 autodiff（再生）

- `run.rs` の `wait`・`wait_uncounted`（`:1412`・`:1418`）が、計画が持つ待ち方（構築時に確定）で `synchronize_device` と `synchronize_device_spin` を呼び分ける。失敗トークンの検査は今のまま確認の側に置く
- 段階 2: `run_first` の待ち 1 を `wait_device_event`、`host_phase`（`:1895`）の読みを `download_many_unconfirmed`、確認（`confirm_device_wait`＋トークン）を §2.4 の位置に置く。`host_phase` の戻りの Diverged 経路にも確認を入れる。待ち 2（`run_second`・`:1576`）は `wait` のまま
- `counters.waits_last_step` は 2（復元で 3）のまま。待ちの回数の契約は変えない
- `submit`/`finish`（`:1311`・`:1350`）・前倒し（#5258）とは独立。spin と前倒しは併用できる

### 4.4 再生の外から同じ context に入る呼び出し

プロセス共有の context（`context_cache`）なので、再生の外（eager・別スレッド）の `synchronize`・`download_many`・`upload_into` は従来どおり `waitUntilCompleted` で待つ（spin しない・未確認で読まない）。spin と未確認の読みは再生が**明示的に**呼ぶ入口だけで有効にし、context の暗黙の状態（「event 観測済みなら同期を省く」）にはしない。不変条件 I は、再生の外から event 観測済み・未確認のバッチが見えたときの安全網でもある。

## 5. unsafe・依存・公開 API・数値契約の確認

| 項目 | 確認 | 結論 |
|------|------|------|
| objc2-metal の API | `Cargo.toml` の `objc2-metal = "=0.3.2"`（feature 指定なし＝既定。`MTLEvent` は既定 feature に含まれる）。0.3.2 の生成コードで `MTLDevice::newSharedEvent`・`MTLCommandBuffer::encodeSignalEvent_value`・`MTLSharedEvent::signaledValue`・`waitUntilSignaledValue_timeoutMS` は `unsafe` なしのメソッド。`MTLEvent: NSObjectProtocol + Send + Sync` | feature・依存の追加なし。`MetalContext` が event を持つときの `Send + Sync` は `context_cache.rs` の `assert_send_sync` で実装時に確かめる（`unsafe impl` を足さない） |
| 依存 | `block2` が要るのは `notifyListener`・`addCompletedHandler` だけで使わない（設計調査で見込みなしと判断） | **追加なし** |
| 新しい `unsafe` | event の経路・spin は safe。既存の `unsafe`（`buffer.rs` の `as_host_slice`）は増やさず、SAFETY 文の前提を段階 2 で書き換える（§4.1） | 新規ブロック 0。ただし**既存の `unsafe` の前提の変更**なので security-auditor の監査が要る（§7 の 1） |
| 公開 API | §4.2 | facade 不変。`tensor-core` の内部トレイトに既定実装つきメソッド |
| 数値契約 | カーネル・dispatch の順序・読む値は変えない。許容誤差・ガードレール閾値・baseline は変えない | 変更なし。`--verify-replay` と eager との bit 一致で確かめる（§6） |
| event の時点の読み | Apple の文書は「signal の前の仕事が終わった後に event を更新する」までを述べ、CPU からの見え方・cb が Error のときの signal は明示しない（§9）。試作は 3000 step × 16384 要素で不一致 0 | **段階 2 の前提として所有者の承認と実 cb での再検査が要る** |

## 6. テスト案（実装の issue へ申し送る）

1. 合成バックエンド（fake `BackendOps`）で (ii) の呼び出し順を検査: 確認が upload の前・`snapshot_reserve` の前・`commit_adamw` の前・Diverged の返却の前にあること。確認が `Err` のとき Diverged でなく `Err`、cb1 の失敗が `Stage::Active`・cb2 の失敗が `StateDirty`（`run_tests.rs`）
2. Metal 実機（`#[ignore]`）: spin ありなし（wait／(i)／(ii)）で loss・params・m・v・スカラーが `to_bits` で一致。C3 の実 cb で、event の時点で読んだ全バッファを確認後の値と step ごとに突き合わせる
3. 失敗系（実機）: cb をエラーで終わらせる（不正 id の status・範囲外の書き込みなど。status の束の既存試験に合わせる）と、spin が Error を検出して今と同じ `Err` になる／signal を意図的に省いた cb で予算超過 → フォールバックが成功し、status が Completed で event が未到着なら `Err`
4. 不変条件 I（未確認の batch があるときの自動 flush が先に確認する）。再生の外の `download_many`・`upload_into` が従来どおり同期する
5. `waits_last_step`（2・復元 3）が不変。`diag_wait_until_completed` が spin 中はフォールバック以外で増えない
6. CLI の引数検査（`--replay on`・Metal 専用・値）

## 7. 所有者へ戻す論点

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|----|--------|------|----------------------|
| 1. event の時点で GPU の出力を読む（段階 2）。`buffer.rs` の SAFETY 前提の変更を伴う | 承認する（実 cb での再検査・security-auditor の監査・`NONFINITE_RAN_BIT` の条件つき）／しない | 段階 1 の実測で上積みが残るときだけ承認 | 段階 2 は実装しない（段階 1 のみ） |
| 2. spin の CPU 費用（1 core・電力・発熱）の opt-in | 承認する（既定 wait・明示 opt-in）／しない | 承認 | 実装しない |
| 3. 形 (iii)（C1・C2・C4 の変更）。失敗の検出遅れと `Applied` の誤認を受け入れるか | 採る／採らない | **採らない**。採るなら実装の issue に入る前に再承認（#5264 の決定） | 採らない |
| 4. `BackendOps`・`MemoryOps` への既定実装つきメソッドの追加 | 足す／足さない | 足す（内部クレート・非破壊） | 足さない |
| 5. A'（sleep してから spin） | 別イシュー／対象外 | 段階 1 の実測で CPU が問題のときだけ別イシュー | 実装しない |

実際に得た承認は無い（承認: なし）。

## 8. 保守・運用チェックリスト（イシュー #5264）

- 8.1 公開形: 設計の記録のみ。実装時も facade 不変（§4.2）
- 8.2 rustdoc・doctest: 該当なし（公開 API なし）。実装時は spin の契約（確認の位置・フォールバック・不変条件 I）を `context.rs` の doc に書く
- 8.3 エラー型: 公開型は足さない。event 不着の食い違いは内部の `MetalError` の既存の失敗系へ載せ、`map_metal_error` が `KernelLaunchFailed` にする
- 8.4 テスト計画: §6。8.5 数値契約: 変えない（§5）。8.6 互換: 既定は wait で挙動不変

- 8.7 適用記録・索引・追跡表: `docs/README.md` の索引を更新した。追跡表 `compat-matrix-ari-tracker.md` は対象外（互換 API の変更ではない）
- 8.8 ベンチ: 本記録は既定経路を変えない。実測は実装後（5 round の中央値・判定規則は測る前に固定・ps ゲートが静かなときだけ有効）。§2.2 は未測定
- 8.9 依存: 追加なし。新規 `unsafe` なし（既存の SAFETY 前提の変更のみ。§5）

## 9. 制約・セキュリティ・出典

- **制約**: 試作は合成カーネル 2 個の 2 cb 構成で、実機の C3 の cb（多数の dispatch・複数 encoder）・失敗系（cb エラー・signal 不着）・電力・発熱は未検証。約 110 µs は 1 round のゲートなしの probe。(ii) の「確認が CE の後までに終わる」・同一スレッドの status spin の値は未測定。MLX の GPU 側 spin 機構は一次確認しておらず根拠にしない
- **OWASP**: A08（整合性）— cb の成功確認の前に結果を durable にしない（C1〜C4）・Diverged に失敗を化けさせない・不変条件 I・タイムアウトで成功を推定しない。A04 — event 不着は fail-closed（Completed で未到着は `Err`）／予算超過は今の待ちへ落とす。A06 — 依存を足さない
- **出典（Apple）**: [`encodeSignalEvent(_:value:)`](https://developer.apple.com/documentation/metal/mtlcommandbuffer/encodesignalevent(_:value:))（signal は encoder の外でだけ積める。「GPU が cb の先行する commands を終えた後に event を更新する」）・[`MTLSharedEvent.signaledValue`](https://developer.apple.com/documentation/metal/mtlsharedevent/signaledvalue)（現在の signal 値。大きい値でだけ更新される）・[`MTLCommandBuffer.status`](https://developer.apple.com/documentation/metal/mtlcommandbuffer/status)・[`MTLCommandBuffer.error`](https://developer.apple.com/documentation/metal/mtlcommandbuffer/error)（`Completed`／`Error` が終端。`error` は GPU が cb を実行できなかったときだけ非 nil）・[`MTLSharedEvent`](https://developer.apple.com/documentation/metal/mtlsharedevent)・[About synchronization events](https://developer.apple.com/documentation/metal/about-synchronization-events)（`MTLSharedEvent` は `MTLEvent` より overhead が高い。CPU からの signal・観測には `MTLSharedEvent` が要る）
- **スコープ外**: GPU 側の spin カーネル・cb 構造の変更・CE の GPU 化は扱わない（#5232 の判断・設計調査の見込みなし）。実装・実測は本記録の承認後に別イシュー
