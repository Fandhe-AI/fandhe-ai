# #5285 試作の要約: cb2 を CE の前に encode し、commit だけ後にする再生（候補 A・下ろし方 B）

値・件数はすべて診断値で baseline にしない。試作はローカルのブランチ（push・PR なし）。設計の正は `docs/metal-replay-remaining-gap-candidates-design.md` §3。

## 状態（中断あり）

- **済み**: 実装、Linux の fmt・clippy・テスト、Mac mini での実機テスト（下の「確認の結果」）。
- **未実施（所有者の指示で Mac mini の使用を中止）**: `--verify-replay 60`（Metal）の off・on 実行、参考計測（時間）、example の release バイナリの Mac ビルド。受け入れ条件「`--verify-replay 60` が off と on の両方で不一致 0」は**未確認**。実機テスト側の bit 一致（下記 facade のテスト）で代替確認はあるが、条件そのものの充足は主張しない。
- 手順・駆動・集計（`PROCEDURE.txt`・`driver.sh`・`aggregate_5285.py`。測る前に固定してコミット済み・未使用）は、Mac が使えるときにそのまま流せる。集計には「効いていない on を有効 run に入れない」判定が入っている（`python3 -I aggregate_5285.py self-test` で確認）。

## 試作コミット（ローカルだけ。push していない）

- `d9a1aac1a` feat(backend-metal): 保留の cb の追加（backend-metal・tensor-core）
- `267666401` feat(autodiff): 先行 encode の再生・スイッチ・example・テスト（autodiff・facade）
- main `54acc4399` の上に 2 コミット。ブランチ `proto/5285-a-pre-encode`。

## 変えた箇所

| 場所 | 内容 |
|---|---|
| `crates/backend-metal/src/context.rs` | `BatchSlots.deferred`（保留の置き場）と型 `Deferred`（持ち主の `ThreadId`・`Option<Batch>`。Drop で `endEncoding` してから cb を捨てる）。口は `begin_deferred_batch`（開いている batch を commit してから振り分け開始）・`commit_deferred_batch`（`committed` へ移す唯一の入口）・`discard_deferred_batch`。`encode_inner` は持ち主 thread の encode だけを保留へ積み、保留側は自動 flush せず 256 dispatch で `Err`。`defer_pool_return` の in-flight 判定に保留を含め、`synchronize_observed` は保留がある間 `drain_for_merge` を飛ばす。`flush_locked` は変更なし（保留を見ないことが条件）。診断カウンタ `diagnostic_deferred_counters` |
| `crates/backend-metal/src/ops.rs`・`lib.rs` | `BackendOps` の 3 口の Metal 実装、`__diagnostic_deferred_counters_snapshot` |
| `crates/tensor-core/src/backend_ops.rs` | `begin_deferred_work`（既定 `Unsupported`）・`commit_deferred_work`・`discard_deferred_work`（既定 `Ok`）。CPU・合成 ops は未対応のまま従来経路へ戻る |
| `crates/autodiff/src/replay/run.rs` | `run_first` が `pre_encode` かつ下ろし方 B のとき `begin_deferred_work` し `run_first_deferred` へ分岐。流れは cb1 commit → cb2 を保留へ encode → 待ち 1 → `host_phase` → commit。`DeferGuard`（Drop で捨てる）。`StateDirty` への遷移は commit の直後。Diverged・途中の Err・commit 失敗は保留を捨て `state.clear_reserve()`。途中の Err は cb1 の完了を待ってから計画だけ poison（`Active` のまま） |
| `state.rs`・`set.rs`・`diag.rs`・`pre_encode_switch.rs`・`mod.rs`・`lib.rs` | `clear_reserve`、スイッチ `__set_replay_pre_encode`（既定 off。`ReplaySet` 構築時に確定）、計数 3 種（commits・discards・fallbacks）、診断用の失敗注入 `__set_replay_pre_encode_fault`（1〜5 の位置） |
| `crates/facade/examples/c3_train_breakdown.rs` | `--replay-pre-encode off|on`（`--replay on` と `--device metal` が必要。未知の値は拒否）。on のときだけ `replay_pre_encode*`・`replay_deferred_*` を jsonl に出す（off は出力不変） |

差分量（`54acc4399..HEAD`）: 15 ファイル +1132/−20。うちテスト（backend-metal の実機テスト 301 行・facade 222 行・run_tests 33 行）を除く本体は autodiff・backend-metal・tensor-core で約 480 行。example は +107。`unsafe` の増減は **0**（`git diff | grep '^+.*unsafe'` が 0 件）。依存の追加なし・公開 API 面（facade）の変更なし。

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

Mac mini（Apple M4。hw-lock owner claude-5285。ほかのエージェントの lock は待った）:
- backend-metal 実機テスト 5 本（`deferred_batch_real_device_tests_5285`・`#[ignore]`）。うち 4 本は良い版で通過。5 本目（プール返却）は 512 個確保の形へ強めた後、**良い版での通過は未確認**（強化後の版が変異で落ちることだけ確認した）:
  - 待ち 1 に当たる同期（`synchronize_device`・spin・`download_many`・`download`・`with_host_view`・`upload_into`・`commit_open_batch`・`synchronize_coalesced`）が**未 commit の保留を commit せず**、commit 後の同期で初めて実行されること（受け入れ条件）
  - 別 thread の encode（300 件で自動 flush まで含む）が保留へ混ざらず、別 thread の begin・commit・discard が `Err` になること
  - 保留は自動 flush されず、257 個目が `Err`・cb は 1 個だけ増える
  - discard 後は出力が 0 のまま・token 未設定・次の encode と再度の保留が正常
  - 保留中に手放したプールバッファ（512 個確保で空きを使い切る）が再利用されない（上記のとおり、強化後の良い版での通過は未確認）
- 検出力の確認（変異）: プール返却の保護を外す／同期が保留を commit する／別 thread の encode を保留へ入れる、の各変異で該当テストが失敗することを確認した後、変異は戻した（保護を外した変異では、強化前のテストは落ちなかった）
- facade 実機テスト（`replay_c3_metal`・`#[ignore]`）: 既存を含む 32 本全通過。新規 3 本:
  - `pre_encode_matches_eager_and_keeps_the_batch_counts`: A・B × host・gpu 検査 × Plain・Lookahead・Split で、毎 step の loss・勾配・最終の params・AdamW が eager と bit 一致、1 step の encode 数・cb 数・`waitUntilCompleted` の増分が off と同じ。B は commits = 再生 step 数・Metal 側 commit も同数・discards 0。A は fallbacks = 再生 step 数
  - `pre_encode_diverges_like_the_usual_path_and_discards_before_commit`: pooled・ホスト CE・待ち 2 の後の params の Diverged で、待ちの回数・戻した状態・次の step の loss が off と同一。待ち 1 の後は discards 1・commits 0、待ち 2 の後は commits 1・discards 0。次の step は commit される（受け入れ条件「Diverged のとき cb2 を commit せずに捨て、状態が壊れない」）
  - `pre_encode_faults_discard_the_deferred_batch_and_keep_the_state`: 先行 encode の 5 つの位置で注入した Err が、discards 1・commits 0・計画だけ消失・export が step 前の params と bit 一致・次の step は eager・記録し直した計画の再生が eager と bit 一致（捨てた後に次の再生と eager が続く）
- autodiff の replay 98 passed・example 26 passed（Mac）
- Linux 追加: `cargo clippy --locked -p fandhe-ai-backend-metal --all-targets -- -D warnings` 警告 0・`cargo fmt --check` 通過・`cargo test --locked -p fandhe-ai-tensor-core --lib` 1178 passed
- **未実施**: `--verify-replay 60`（off・on）、参考計測、backend-metal の既存 `--ignored` 全件（`cargo test --release -p fandhe-ai-backend-metal -- --ignored`。`encode_inner` は全経路が通るので off 不変の根拠として必要）、強化後のプール返却テストの良い版での実行。「off は main と同じ」の実機での根拠は、いまのところ facade の既存 29 本の通過まで

## 増えるメモリ

保留の間に MTLCommandBuffer・encoder・`Batch`（in_flight の retain 列・小さい引数バッファ）が cb1 の実行中も生きる（cb2 の通常時と同じ量が、commit までの間に前倒しで確保される）。予備（params・m・v のコピー）の確保は cb1 の実行中に起き、従来と同じ量。新しい常駐バッファはなし。

## 本実装に要る承認・確認

- `BackendOps` への 3 メソッドの追加（内部トレイト・既定実装つき。設計記録 §3.4 は承認不要の見込み。ただし tensor-core は公開クレートなので `docs/compat-api-scope.md` §0 との突合は本実装の前に要る）
- `Batch: Send` の SAFETY コメント（全アクセスがロック下）は `Deferred` にも成り立つ（`Deferred` は `BatchSlots` の中にだけあり、同じ `Mutex` の下）。文面の更新と security-auditor の確認は本実装で要る
- `#[doc(hidden)]` の診断口（スイッチ・失敗注入・カウンタ）の扱い（本実装では失敗注入は外すか cfg(test) に限る）
- 数値契約・許容誤差・依存・`unsafe`: 変更なし。承認が要る変更は見つからなかった

## 分からなかったこと

- **先行 encode の中に同期が入らないか**（grep のみ・実機未確認）。cb2 の部品（`*_tracked`）に synchronize・ホスト書き込みは無い。`encode_update` の `snapshot_reserve` は毎 step `alloc_zeroed` を 3 回呼ぶが、`ops.memory_ops()` は `static_metal_memory()`（`MetalMemory`。`PooledMemory<MetalMemory>` ではない）で、`PoolZeroFill::zero_fill`（`context.synchronize()` を呼ぶ）は通らない。`MetalMemory::alloc_zeroed` は `alloc_zeroed_pooled` を使い、プールの再利用経路は同期しない（`pool.rs` のコメント）。ただし OOM フォールバックの `release_cached()` は除く。同期が入れば正しさは崩れないが先行 encode が cb1 を待ち効果が消える。「待ち・cb 数が off と同じ」のテストでは、encode 中に 1 回待つと待ち 1 が 0 回になり合計は 2 のままなので検出できない。Mac で測るときは「begin から待ち 1 の直前までの `waitUntilCompleted`（spin なら spin の待ち）の増分が 0」を確認項目にする

- **効果（step 時間）は未測定**。見込み（encode 約 56 µs）が実際に出るか、cb2 の encode が cb1 の GPU 実行と重なっているかは、Mac で測るまで分からない（待ち回数・cb 数が off と同じことだけは実機テストで確認済み）
- `--verify-replay 60`（受け入れ条件）は未確認（上記）
- `ReplaySet` の計数は計画ごとの合計なので、計画が poison で消えると commits・discards も消える（失敗注入のテストは Metal 側の計数で確認した）
- Mac で残っている確認: verify の off・on、参考計測、backend-metal の `--ignored` 全件、強化後のプール返却テスト、上の同期の増分の確認。`driver.sh`・`aggregate_5285.py` は実データで未使用
- Mac に作業コピー `~/work/i5285-bm`（src・target・p5285.tgz の展開物）を残している（所有者の指示で ssh できないため片付けていない）
