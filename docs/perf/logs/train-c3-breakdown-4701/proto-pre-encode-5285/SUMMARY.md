# #5285 試作の要約: cb2 を CE の前に encode し、commit だけ後にする再生（候補 A・下ろし方 B）

値・件数はすべて診断値で baseline にしない。試作はローカルのブランチ（push・PR なし）。設計の正は `docs/metal-replay-remaining-gap-candidates-design.md` §3。

## 状態

受け入れ条件はすべて確認済み。Mac mini の使用は一度中止されたが、許可後に残りの確認を 1 回の hw-lock（owner claude-5285）の中で流した（ビルド・実機テスト・verify・参考計測。手順は `PROCEDURE.txt`、駆動は `driver.sh`、集計は `aggregate_5285.py`。いずれも測る前に固定してコミットした）。値はすべて診断値。

| 条件 | 結果 |
|---|---|
| スイッチ可能・off は main と同じ | 済み。off の jsonl に先行 encode のキーは出ない。backend-metal の既存 ignored 全件（713 passed・0 failed）と facade の ignored 32 本が通った |
| `--verify-replay 60`（Metal・B・l2・spin）が off・on とも不一致 0 | 済み。off・on とも `pass:true`・mismatch_elems 0・再生 59 step・max_ulp_diff 0。on は commits 59・discards 0・fallbacks 0・Metal 側 commit 59 |
| 要約を `docs/perf/logs/` に記録 | 済み（本ファイル） |
| 待ち 1 の同期が未 commit の cb2 を commit しない | 済み（実機テスト）。加えて先行 encode の中に完了待ちが無いことも実測（下記） |
| Diverged で commit せず捨て、状態が壊れない | 済み（実機テスト） |
| 途中の Err と、捨てた後の次の再生・eager | 済み（実機テスト） |

## 試作コミット（ローカルだけ。push していない）

- `d9a1aac1a` feat(backend-metal): 保留の cb の追加（backend-metal・tensor-core）
- `267666401` feat(autodiff): 先行 encode の再生・スイッチ・example・テスト（autodiff・facade）
- `85a980b55` feat(autodiff): 先行 encode の中に完了待ちが入らないことの探りを足す（試作）
- main `54acc4399` の上に 3 コミット。ブランチ `proto/5285-a-pre-encode`。測ったバイナリは `85a980b55` の版（`bin-sha256.txt`）。

## 変えた箇所

| 場所 | 内容 |
|---|---|
| `crates/backend-metal/src/context.rs` | `BatchSlots.deferred`（保留の置き場）と型 `Deferred`（持ち主の `ThreadId`・`Option<Batch>`。Drop で `endEncoding` してから cb を捨てる）。口は `begin_deferred_batch`（開いている batch を commit してから振り分け開始）・`commit_deferred_batch`（`committed` へ移す唯一の入口）・`discard_deferred_batch`。`encode_inner` は持ち主 thread の encode だけを保留へ積み、保留側は自動 flush せず 256 dispatch で `Err`。`defer_pool_return` の in-flight 判定に保留を含め、`synchronize_observed` は保留がある間 `drain_for_merge` を飛ばす。`flush_locked` は変更なし（保留を見ないことが条件）。診断カウンタ `diagnostic_deferred_counters` |
| `crates/backend-metal/src/ops.rs`・`lib.rs` | `BackendOps` の 3 口の Metal 実装、`__diagnostic_deferred_counters_snapshot` |
| `crates/tensor-core/src/backend_ops.rs` | `begin_deferred_work`（既定 `Unsupported`）・`commit_deferred_work`・`discard_deferred_work`（既定 `Ok`）。CPU・合成 ops は未対応のまま従来経路へ戻る |
| `crates/autodiff/src/replay/run.rs` | `run_first` が `pre_encode` かつ下ろし方 B のとき `begin_deferred_work` し `run_first_deferred` へ分岐。流れは cb1 commit → cb2 を保留へ encode → 待ち 1 → `host_phase` → commit。`DeferGuard`（Drop で捨てる）。`StateDirty` への遷移は commit の直後。Diverged・途中の Err・commit 失敗は保留を捨て `state.clear_reserve()`。途中の Err は cb1 の完了を待ってから計画だけ poison（`Active` のまま） |
| `state.rs`・`set.rs`・`diag.rs`・`pre_encode_switch.rs`・`mod.rs`・`lib.rs` | `clear_reserve`、スイッチ `__set_replay_pre_encode`（既定 off。`ReplaySet` 構築時に確定）、計数 3 種（commits・discards・fallbacks）、診断用の失敗注入 `__set_replay_pre_encode_fault`（1〜5 の位置） |
| `crates/facade/examples/c3_train_breakdown.rs` | `--replay-pre-encode off|on`（`--replay on` と `--device metal` が必要。未知の値は拒否）。on のときだけ `replay_pre_encode*`・`replay_deferred_*` を jsonl に出す（off は出力不変） |

差分量（`54acc4399..85a980b55`）: 15 ファイル +1278/−20。テストを除く本体は autodiff・backend-metal・tensor-core で +576/−10（探りの分を含む）。`unsafe` の増減は **0**（`git diff | grep '^+.*unsafe'` が 0 件）。依存の追加なし・公開 API 面（facade）の変更なし。

## スイッチと失敗時の扱い

- `--replay-pre-encode off|on`（既定 off）。off は main と同じ経路（`pre_encode == false` の分岐 1 つと、`ReplaySet` 構築時の atomic 読みだけが増える）。
- on でも下ろし方 A・`begin_deferred_work` が `Unsupported` のバックエンドは従来経路で流し、`pre_encode_fallbacks` に数える（効いていない on が jsonl で分かる）。
- early_commit の指定は on では無視される（commit は常にホストの書き込みの後）。

| 経路 | 扱い |
|---|---|
| 待ち 1 の後の Diverged（`AfterWait1Pooled`・`HostCe`） | 保留を commit せず捨て、予備を無効にして `Diverged`。params・m・v は無傷。待ちは 1 回 |
| 先行 encode の途中の Err | 捨て、予備を無効にし、cb1 の完了を待ってから `Active` のまま Err（計画だけ poison。state は poison しない） |
| 待ち 1・`host_phase` の Err | 捨てて Err（C3 の契約のまま計画だけ poison） |
| commit の失敗 | 捨てて Err（計画だけ poison） |
| panic・`?` による離脱 | `DeferGuard` の Drop が捨てる。`MetalContext` の Drop は `Deferred` の Drop が `endEncoding` する |
| 待ち 2 の後の Diverged | 従来どおり（cb2 は commit 済み・予備から戻す） |

## 確認の結果

Linux（`CARGO_BUILD_JOBS=3`）:
- `cargo fmt --check`・`cargo clippy --locked -p fandhe-ai-tensor-core -p fandhe-ai-autodiff --all-targets -- -D warnings`・`-p fandhe-ai --example c3_train_breakdown --tests -- -D warnings`: 警告 0。`cargo clippy -p fandhe-ai-backend-metal --lib --tests --locked --target aarch64-apple-darwin -- -D warnings`・`-p fandhe-ai --tests --target aarch64-apple-darwin`: 警告 0
- `cargo test --locked -p fandhe-ai-autodiff --lib`: 2563 passed（新規 1: A の計画で on にしても従来経路・部品の呼び出し順と待ちが同じ・fallbacks が数えられる）。example の単体テスト 26 passed（新規 1）

Mac mini（Apple M4。hw-lock owner claude-5285。ビルドから参考計測までを 1 回の lock の中で流した。結果の行は `tests-result.txt`）:
- backend-metal の `cargo test --release --locked -p fandhe-ai-backend-metal -- --ignored --test-threads=1`: rc 0・149 バイナリで 713 passed・0 failed。新規 5 本（`deferred_batch_real_device_tests_5285`）も通過。強化後のプール返却テスト `pool_buffers_dropped_while_deferred_are_not_reused` も良い版で ok
  - 待ち 1 に当たる同期（`synchronize_device`・spin・`download_many`・`download`・`with_host_view`・`upload_into`・`commit_open_batch`・`synchronize_coalesced`）が**未 commit の保留を commit せず**、commit 後の同期で初めて実行されること（受け入れ条件）
  - 別 thread の encode（300 件で自動 flush まで含む）が保留へ混ざらず、別 thread の begin・commit・discard が `Err` になること
  - 保留は自動 flush されず、257 個目が `Err`・cb は 1 個だけ増える
  - discard 後は出力が 0 のまま・token 未設定・次の encode と再度の保留が正常
  - 保留中に手放したプールバッファ（512 個確保で空きを使い切る）が再利用されない
- 検出力の確認（変異。先の回に実施）: プール返却の保護を外す／同期が保留を commit する／別 thread の encode を保留へ入れる、の各変異で該当テストが失敗することを確認した後、変異は戻した（保護を外した変異では、強化前のテストは落ちなかった）
- facade の `cargo test --release --locked -p fandhe-ai --test replay_c3_metal -- --ignored --test-threads=1`: rc 0・32 passed（既存の `prefetch_*`・`gpu_check_*`・`lowering_b_*` を含む）。pre_encode の 3 本:
  - `pre_encode_matches_eager_and_keeps_the_batch_counts`: A・B × host・gpu 検査 × Plain・Lookahead・Split で、毎 step の loss・勾配が eager と bit 一致、1 step の encode 数・cb 数・`waitUntilCompleted` の増分が off と同じ。B は commits = 再生 step 数・Metal 側 commit も同数・discards 0。A は fallbacks = 再生 step 数。**加えて、B の on では先行 encode の開始から待ち 1 の直前までの完了待ちの増分が全 step で 0**（探りの測った step 数 = 再生 step 数・最大 0）
  - `pre_encode_diverges_like_the_usual_path_and_discards_before_commit`: pooled・ホスト CE・待ち 2 の後の params の Diverged で、待ちの回数・戻した状態・次の step の loss が off と同一。待ち 1 の後は discards 1・commits 0、待ち 2 の後は commits 1・discards 0。次の step は commit される
  - `pre_encode_faults_discard_the_deferred_batch_and_keep_the_state`: 先行 encode の 5 つの位置で注入した Err が、discards 1・commits 0・計画だけ消失・export が step 前の params と bit 一致・次の step は eager・記録し直した計画の再生が eager と bit 一致
- autodiff の `cargo test --release --locked -p fandhe-ai-autodiff --lib replay`: rc 0・99 passed・1 ignored
- `--verify-replay 60`（`--device metal --layer 0 --seq-len 135 --fused-pool public --replay on --replay-lowering b --replay-prefetch l2 --replay-wait spin`。`k/verify-off.jsonl`・`k/verify-on.jsonl`）: off・on とも rc 0・`pass:true`・mismatch_elems 0・replayed_steps 59・replay_steps_diverged 0・max_ulp_diff 0（replay_fallbacks は記録 step の `state_not_imported` 1 のみで両方同じ）。on は `replay_pre_encode_commits` 59・discards 0・fallbacks 0・`replay_deferred_commits` 59・探り 59 step で最大増分 0
- 先行 encode の中の待ち（上記の探り）は、verify の on・参考計測の on 5 run のすべてで「測った step 数 = commits、最大増分 0」。先行 encode の中に同期は入っていない（grep のみだった推定を実測で置き換えた）
- ps ゲート（`ps_gate_c3_4833.sh` と `ps_gate_allusers.sh`・窓 10 秒）は全 run の前後で通過（発火 0・捨てた run 0）。ゲートの記録に Docker Desktop と仮想マシン関連のプロセスが低い CPU（1% 未満）で載っていたが、停止条件には当たらなかった

### 参考計測（診断値・判定に使わない）

`--steps 60 --warmup 10`・5 round（順は off→on, on→off, off→on, on→off, off→on）・各 run の前に Spotlight 待ち。有効 run は off・on とも 5（除外 0）。`aggregate.txt`・`k/r*-*.jsonl`。

| 腕 | step_us_median の中央値 | 最小 | 最大 |
|---|---|---|---|
| off | 5330.8 µs | 5321.6 | 5332.2 |
| on | 5290.6 µs | 5287.1 | 5291.5 |

同じ round の対 5 組のすべてで on が off より短い（対ごとの on − off は −30.1〜−45.1 µs）。設計記録の見込み（encode 約 56 µs）の範囲内だが、分解能は書けない（5 round の対だけ）。これは試作の参考値で、効果の確定は main の `#5290`・`#5291` の同じ回の計測に任せる。待ち回数は全 run で 2・2（off と同じ）。

## 増えるメモリ

保留の間に MTLCommandBuffer・encoder・`Batch`（in_flight の retain 列・小さい引数バッファ）が cb1 の実行中も生きる（cb2 の通常時と同じ量が、commit までの間に前倒しで確保される）。予備（params・m・v のコピー）の確保は cb1 の実行中に起き、従来と同じ量。新しい常駐バッファはなし。

## 本実装に要る承認・確認

- `BackendOps` への 3 メソッドの追加（内部トレイト・既定実装つき。設計記録 §3.4 は承認不要の見込み。ただし tensor-core は公開クレートなので `docs/compat-api-scope.md` §0 との突合は本実装の前に要る）
- `Batch: Send` の SAFETY コメント（全アクセスがロック下）は `Deferred` にも成り立つ（`Deferred` は `BatchSlots` の中にだけあり、同じ `Mutex` の下）。文面の更新と security-auditor の確認は本実装で要る
- `#[doc(hidden)]` の診断口（スイッチ・失敗注入・カウンタ）の扱い（本実装では失敗注入は外すか cfg(test) に限る）
- 数値契約・許容誤差・依存・`unsafe`: 変更なし。承認が要る変更は見つからなかった

## 分からなかったこと

- **効果の大きさ**は参考計測（5 round・on が 5/5 で短い）までで、確定していない。cb2 の encode が cb1 の GPU 実行と実際に重なっているかの内訳（trace）も測っていない
- 下ろし方 A・CPU バックエンドは対象外（A は従来経路に戻る。fallbacks で数える）
- 長時間・多 step の連続（60 step 超）での安定性は測っていない（実機テストは 6 step・verify は 60 step）
- `ReplaySet` の計数は計画ごとの合計なので、計画が poison で消えると commits・discards も消える（失敗注入のテストは Metal 側の計数で確認した）
- 探り・失敗注入・カウンタは診断用の `#[doc(hidden)]` 口で、本実装では外すか `cfg(test)` に限る
