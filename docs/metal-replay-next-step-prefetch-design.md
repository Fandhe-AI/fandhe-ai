# Metal 再生の次 step の準備を GPU 実行中に前倒しする設計（設計記録）

## 0. 位置づけ・承認根拠・境界・推奨

- **承認根拠: なし**。本記録はコードと既存の記録を読んだ設計の記録までで、実際に得ていない承認は書かない。`crates/`・`docs/spec/`・公開面・依存・許容誤差（`RELATIVE_TOLERANCE`・`ABSOLUTE_RESCUE_THRESHOLD`）・baseline・数値の契約は変えない。Mac での新しい計測はしていない
- イシュー #5246、親 #5232（Phase 10）。実装は #5247、Mac mini での測定は #5248、3 候補をまとめた測り直しは #5249。書式は [`decision-record-template.md`](decision-record-template.md)。兄弟の記録は [`metal-replay-nonfinite-gpu-check-design.md`](metal-replay-nonfinite-gpu-check-design.md)・[`metal-replay-ce-gpu-single-wait-design.md`](metal-replay-ce-gpu-single-wait-design.md)・[`metal-replay-encode-reduction-design.md`](metal-replay-encode-reduction-design.md)
- 所有者は 2026-12-17 に #5232 で「CE はホストのまま・待ちは 2 回のまま」と判断した。この判断は**設計の範囲（待ち 2 回の流れの上で考える）を決める根拠としてだけ**引く。本設計そのものの承認ではない
- コードの行番号は main `5acdcaa21` で確かめた。計時の出典は [`perf/train-c3-step-breakdown.md`](perf/train-c3-step-breakdown.md) §39.4・§39.5・§39.7（#5228）。数値は B（Metal の既定。#5227）・trace なしの値
- 対象は下ろし方 B の再生ループ（`crates/autodiff/src/replay/run.rs` の `run`）。残る GPU の空き約 0.85 ms のうち、cb2 の後から cb1 の encode までのホストの仕事（前 step の S15 → S3 の step ごとの和 97.3 µs）を、前 step の cb2 の GPU 実行中へ重ねる

### 0.1 案と推奨

| 案 | 内容 | 前倒しできる処理 | 承認 |
|---|---|---|---|
| L0 | 何もしない | なし | 不要 |
| L1 | `step` に次の入力（lookahead）を渡す | N+1 の `check_inputs` を、cb2 の commit の後・待ち 2 の前に回す | 呼び出し形の変更（§6 の 1） |
| L2 | step を submit と finish に分ける | L1 に加え、呼び出し元のバッチ準備・シード設定も cb2 と重ねる | 呼び出し形の変更（§6 の 1） |
| L3 | L1／L2 に加え、デバイスの入力バッファを二重化し cb2 の間にアップロードする | アップロードまで | 同期しない書き込み部品（tensor-core／backend）が要る。**採るにはユーザーの承認が要る** |
| L4 | L1〜L3 に加え、dropout マスクも前倒しする | マスクの生成まで | RNG の契約（消費順）の変更か、呼び出し元がマスクを渡す形。**採るにはユーザーの承認が要る** |

- **推奨**: L1 を最小形とし、L2 まで（どちらもホストの純粋計算だけを重ねる。デバイス・状態・RNG に副作用がない）。L3・L4 は §39.7 の 80〜100 µs に届くには必要だが、いずれも承認が要るので推奨に含めない。L1 と L2 のどちらにするかは、呼び出し形の変更の可否と合わせて所有者の判断（§6）
- 見込みは未測定の上限の目安で、正味は #5248 で測る（§4）

## 1. ホスト処理の分類（受け入れ条件 1）

1 step の流れ（`run`。`run.rs:1241-1280`）は、`begin`（`:1282`）→ `prepare_adamw`（`:1249`）→ `dropout_mask`（`:1252`）→ `upload_inputs`（`:1253`・`:1295`）→ `encode_cb1` → 待ち 1 → `host_phase` → `encode_backward`・`encode_update` → 待ち 2（`:1268`）→ `check_after_wait2`（`:1270`）→ `commit_adamw`（`:1277`）。

| 区間（§39.4・§39.5） | 前倒し | 理由・依存 |
|---|---|---|
| 入力の検査・マスク変換・CSR・ids の f32 化（`check_inputs`。`run.rs:1153`。begin の約 33 µs） | できる | 入力とレイアウトだけを読む純粋関数で、デバイスに触れない。前 step の結果に依存しない |
| `bufs.validate(state)`・デバイスの照合（`begin` の前半） | しない（N+1 の入口に残す） | 前 step の poison・import で結果が変わる。数 µs |
| `prepare_adamw`（`state.rs:542`） | 今の位置に残す（推奨。下の (a)・(b)） | `scalars` を読む。前 step の `commit_adamw`（`state.rs:619`）の後でなければならない |
| dropout マスク（`grad.rs:4069`） | 承認なしではできない | グローバル RNG を numel 回引く。呼び出し元の `manual_seed`（例 `c3_train_breakdown.rs` の `replay_train_step`）の後の消費順が契約（[`rng-global-contract-design.md`](rng-global-contract-design.md)）。step N の cb2 の間に引くと N のシード列から出て、`--verify-replay` が不一致になる |
| アップロード（`upload_inputs`。約 5 µs） | 承認なしではできない | Metal の `upload_into`（`memory.rs:448`）は書き込み前に `context.synchronize()` を呼ぶので、cb2 の実行中に別のバッファへ書いても cb2 の完了まで止まる。書くバッファも cb2 が読む（§2）。L3 にだけ置く |
| cb1 の encode・commit | しない | 非有限の検査（`check_after_wait2`）の前に cb1 を commit しない。Diverged のときの復元の契約を保つ |
| step 間（呼び出し元のバッチ準備・シード設定・stamp。17 µs） | L2 のときだけ一部できる | 呼び出し元の処理で、`step` の外にある |

**重ねる手順の前提**: 今の `run` は cb2 を commit する処理と待ち 2 が 1 つの `wait`（`synchronize`）の中にある。重ねるには、cb2 を待たずに commit し（`BackendOps::submit_device_work`。`backend_ops.rs:4873`。Metal は `commit_open_batch`。既定は no-op）、その後に前倒しの仕事をしてから待つ。後続の `synchronize` は commit 済みの batch も待つので、待ちの回数は変わらない（2 回・復元で 3 回）。今 autodiff でこれを呼ぶのは `backward.rs:424` だけ。

**前倒しの仕事が隠れる条件**: 仕事の長さが cb2 の GPU 時間（2683.6 µs）より短いこと。L1 の約 33 µs は満たす。

### 1.1 `prepare_adamw` の扱い（(a)・(b) の比較）

`prepare_adamw` は `scalars`（`step_count`・`beta*_pow_t`）と lr・wd だけから `PendingAdamW` を作り、状態を変えない。`encode_adamw` は `check_pending`（`state.rs:250`）で `base_step == scalars.step_count` と状態 ID・`import_rev` を照合する。

- **(a) 今の位置に残す（推奨）**: `commit_adamw` の後に呼ぶので、`base_step` の照合がそのまま効く。前倒しの対象から外れるが、§39.7 の「AdamW 準備と dropout マスク」41 µs（trace なし・区間ごとの中央値）のうち準備の分は小さい見込み（**分けて測っていない**）
- **(b) 推測で先に求める**: N の `pending.next` から N+1 の pending を先に作り、N の `commit_adamw` の後に `check_pending` で確かめる。Diverged のときは `base_step` がずれて弾かれるので作り直す。同じスカラーと同じ lr・wd からの純粋計算なので bit は変わらない。ただし lr・wd は N+1 の入力から取るので L1・L2 でしか作れず、利得は小さい見込みで複雑さが増す

41 µs を準備とマスクに割り振らない。分けて測ることを #5248 に申し送る（§6 の 5）。

## 2. 二重バッファ・切り替えの規則・巻き戻し（受け入れ条件 2）

### 2.1 各 cb が読む入力バッファ

| cb | 読む入力 |
|---|---|
| cb1 | `step.ids`（embedding の順伝播）、`step.masks[mask_ix]`（pool）、`drop_mask` スロット |
| cb2（逆伝播） | `drop_mask` スロット、`step.ids`（B の融合逆伝播・embedding の逆伝播）、`step.masks`（A の枝ごとの逆伝播）、CSR（`prep.offsets`・`prep.perm` をホストのスライスのまま `EmbeddingCsr` に渡す） |

`bias_stage` は cb1 が書き待ち 1 の後にホストが読むので入力ではなく対象外。cb2 が `ids`・`masks`・`drop_mask` と CSR のホスト側の配列を読むので、cb2 の実行中にこれらを上書きしてはならない。

### 2.2 ホスト側の段階置き場（L1・L2）

- 前倒しした `Prepared`（`check_inputs` の結果）を、`ReplayRunner` が 1 つだけ余分に持つ。入力との照合用の指紋（ids・targets・マスクの bit 列。L2 では所有権の受け渡しで代える）と、世代（runner・状態の `id`・`import_rev`・計画のキー）を一緒に持つ
- cb2 が読む CSR などは step N の `Prepared` が持ち続け、N+1 の `Prepared` は別に持つ。ホストの配列が 2 組になるだけで、**デバイスのバッファは二重化しない**。アップロードは今と同じ位置（N+1 の入口）なので、cb2 が読むバッファを書き換える危険はない

### 2.3 デバイス側の二重バッファ（L3。承認が要る）

- 対象は `StepBuffers.ids`、`StepBuffers.masks`（k 個）、`drop_mask` スロット（L4 と組むときだけ）
- 規則: step の偶奇で組を交互に使う。step N の cb1・cb2 は組 N mod 2 だけを読む。N+1 は cb2 の commit の後に組 (N+1) mod 2 へ書く
- 書き込みには同期しない upload 部品が要る（tensor-core の `MemoryOps`／`BackendOps` に、既定 `Unsupported` の部品を足す形。§6 の 2）。安全の根拠は「その組を参照する未完了の batch が無い」不変条件で、これを部品の契約に書く。計画は `drop_mask` をスロットに固定し、cb1・cb2 の encode も 1 組のビューを前提にしているため、計画・encode 側も変わる
- 組の 2 倍化は計画の鍵（レイアウト）にも効く。計画の再利用（`try_record`）の判定は組の切り替えを含めて作り直す

### 2.4 切り替えと破棄の規則

- 段階置き場は、step N が `Applied` で終わったときだけ N+1 へ引き継ぐ
- 次の場合は破棄する（fail-closed）: `Diverged`（3 回目の待ちを含む）・`NotRun`・`Poisoned`・`Unsupported`／N+1 を別の計画（形）が受け持つ／`import`・`export`・`try_record` で `import_rev`・世代が変わった／N+1 の入力が指紋と食い違う
- 破棄したときは、N+1 の入口で今と同じく `check_inputs` から作り直す。検証を省く経路は作らない

### 2.5 eager へ戻るときの巻き戻し

- 前倒しするのはホストの純粋計算だけ（L1・L2）。デバイス・状態・RNG に副作用がないので、巻き戻すものは段階置き場の破棄だけ。params・m・v・スカラーの戻しは今の `restore_reserve`（予備から戻し、戻しの完了を待つ）のまま
- L3 では、書いた側の組は次の書き込みで上書きされるので戻す必要がない（ただし破棄後は組の偶奇を N の側へ揃え直す）。L4 では引いた乱数が戻らない。呼び出し元がシードを設定し直すことが契約として要る（§6 の 3）
- **失敗の帰属**: N+1 の早い検査の失敗は、N+1 の `NotRun` として N+1 の入口で返す。N の結果・poison には影響させない（N は `Applied` のまま）
- `shadow`（`run.rs:1312`。`upload_inputs` は共有する）は前倒しの対象外で、今のまま

## 3. bit 一致の根拠とテスト案（受け入れ条件 3）

- **根拠**: `check_inputs` は入力とレイアウトだけの決定的な関数で、計算する時点を変えても同じバイト列になる。アップロードの位置・内容、RNG の消費順、`prepare_adamw` の入力、encode の順は変わらないので、GPU の計算は同じ。指紋が食い違えば作り直す（fail-closed）。数値の契約・許容誤差は変えない。この根拠は構成からの静的な突合で、実機は未検証
- **テスト案（#5247 へ申し送る）**:
  1. 前倒しあり・なしで、loss・勾配・params・m・v・スカラーが `to_bits` で一致する（CPU・Metal の `#[ignore]`）
  2. N を Diverged にしたとき、N+1 が段階置き場を使わない
  3. N+1 の入力を差し替えたとき、作り直しになる
  4. N+1 の入力が不正なとき、N は Applied で、N+1 が `NotRun` になる
  5. `import` の後に段階置き場を破棄する
  6. `--verify-replay`
  7. 待ちの回数（`waits_last_step` 2・復元で 3）が変わらない
- テストは診断入口 `__ReplayTrainer::step`（`diag.rs`。`#[doc(hidden)] pub`）を使う `backend-cpu/tests/replay_*`・`facade/tests/replay_c3_metal.rs` が広く使うので、呼び出し形を変える L1・L2 は既存呼び出しを壊さない形（lookahead を別メソッドにする）が前提

## 4. 見込み・メモリ・リスク（受け入れ条件 3）

### 4.1 見込み（上限の目安・未測定）

| 案 | 見込み（µs/step） | 根拠 |
|---|---|---|
| L1 | 約 33 | begin（§39.7 の 33 µs。trace なし・区間ごとの中央値。§39.4 は trace 下で 35.0）。`submit_device_work` を 1 回足す分は未測定 |
| L2 | 約 33〜50 | L1 に、step 間 17 µs のうち呼び出し元のバッチ準備の分 |
| L3 | L2 に +5〜7 | アップロード（§39.4 の 7.0） |
| L4 | L3 に マスク分 | 「準備・マスク」41 µs の内訳は未測定 |

§39.7 の 80〜100 µs は L4 まで採ったときの楽観値で、**承認なしの範囲（L1・L2）では届かない**。B の step 5.75 ms に対して約 1% 以下の見込み。重ねた分が本当に隠れるかは、`submit_device_work` の commit が早まることで cb2 の開始が前にずれる効果と合わせて #5248 で測る。

### 4.2 増えるメモリ

`Layout` から式で書く（C3・B: rows=64・hidden=384・k=3・B=64・T=135、n = B·T = 8640。実装時に `lay` の値で計算し直す）。

- L1・L2（ホスト）: ids_f32 が 4n、perm が 4n、offsets が 4(vocab+1)、マスクが Σ 4·N·T_out。n=8640 で ids・perm が各約 34.6 KB、マスクは k=3 で約 100 KB の見込み。デバイスは増えない
- L3（デバイス）: ids 4n と masks に加え、L4 と組むときは `drop_mask` の 4·rows·hidden（64×384 で 98.3 KB）

### 4.3 リスク

- 呼び出し形の変更が、診断入口の利用者（例・テスト）に及ぶ
- 指紋の照合のコストで利得が減る（ids・マスクの全バイト比較は n に比例）
- `submit_device_work` で commit の時点がずれるため、§39 の区間（commit から GPU 開始など）の比較の仕方が変わる
- L3 の同期しない書き込みを誤用するとデータ競合が起きる
- L4 は RNG の再現性を壊すおそれがある

## 5. CPU の経路

CPU の `submit_device_work` は no-op で実行は同期のため、重ならず利得はない。前倒しの有無で結果は変わらない。テストでは CPU でも §3 の 1〜5・7 を回し（Metal 固有の重なりを除く）、構造の正しさを確かめる。

## 6. 所有者へ戻す論点

1. **L1・L2 の呼び出し形の変更**: `__ReplayTrainer`（`#[doc(hidden)] pub`。facade では再公開しない）に lookahead を受け取るメソッドを足すことが公開 API の変更に当たるか。安全側に倒し、**採るにはユーザーの承認が要る**。`pub(crate)` の `ReplayRunner::step`・`ReplaySet::step` だけの変更なら公開面は変わらない
2. **L3 の同期しない upload 部品**: tensor-core の `MemoryOps`／`BackendOps` に、既定 `Unsupported` の部品を足す。**採るにはユーザーの承認が要る**。NoCopy・unsafe を使わない形を前提とし、要るなら別に承認が要る
3. **L4 の RNG の契約・マスクの渡し方の変更**: **採るにはユーザーの承認が要る**（数値の契約・再現性の契約に触れる）
4. `prepare_adamw` を (a) と (b) のどちらにするか（推奨は (a)）
5. #5248 で「AdamW 準備」と「dropout マスク」を分けて測ること

## 7. 保守・運用チェックリスト（イシュー #5246）

### 7.1 公開形

推奨の L1 は `pub(crate)` の `ReplayRunner::step` の周辺で足りる見込み。診断入口の変更は §6 の 1。facade の公開面は変えない。

### 7.2 rustdoc と doctest の例

実装を伴わないため追加しない。実装時（#5247）は lookahead の契約（破棄の条件・失敗の帰属）を doc に書く。

### 7.3 エラー型

新しいエラーは足さない。前倒しの検査の失敗は N+1 の `NotRun`（今の `check_inputs` の失敗と同じ型）として返す。

### 7.4 テスト計画

§3 のとおり。

### 7.5 数値契約

変えない。許容誤差・baseline・bit 一致の契約を緩める案は含まない。

### 7.6 互換への影響

L1・L2 は既存の呼び出しを壊さない形が前提。L3・L4 は計画の鍵・RNG の契約に及ぶので承認が要る。

### 7.7 適用記録・索引・追跡表

`docs/README.md` に索引を足した。追跡表（`compat-matrix-ari-tracker.md`）には載せない（互換 API の変更ではない）。

### 7.8 ベンチと性能への影響

測定は #5248（Mac mini）、3 候補をまとめた測り直しは #5249。本記録の見込みは未測定の上限の目安。

### 7.9 依存の追加の有無

追加なし。

## 8. 制約・セキュリティ・スコープ外

- Mac の計測はしていない。見込みはすべて §39 の既存値から見積もった上限の目安
- `docs/spec/` は変えない。仕様の変更が要るなら Fandhe-AI/fandhe-ai-spec 側での対応を所有者に提案する
- OWASP の観点: A03（入力の検証）— N+1 の入力は今と同じ `check_inputs` を必ず通し、検証を省く経路を作らない。A08（整合性）— 照合が食い違えば作り直す・Diverged のときは破棄する・非有限の検査の前に cb1 を commit しない。L3 の同期しない書き込みはデータ競合の危険があるので、承認と「参照中の batch が無い組にだけ書く」不変条件の明記を前提にする
- スコープ外（追跡先）: L3・L4 の実装と承認は #5247 の判断後、待ち 1 回の流れは #5232 の所有者判断（待ち 2 回のまま）に従い扱わない。測定は #5248・#5249
