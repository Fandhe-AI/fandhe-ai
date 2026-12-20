# #5287 試作の要約: 次 step の dropout マスクの前倒し（候補 C1・診断値）

push しないローカルの試作。値はすべて診断値で baseline にしない。時間は測っていない（正式な比較は #5290・#5291）。
設計の正は `docs/metal-replay-remaining-gap-candidates-design.md` §5。

## 範囲

- 試作したのは **C1（マスクの生成だけをホストで前倒し）** のみ。
- **C2（デバイスへのアップロードの前倒し・二重バッファ）は試作しない**。見込みが 7.3 µs（内訳記録 §41.4）と小さく、
  実行中の cb が読むバッファへ書く「同期しない書き込み部品」の承認が要るため（設計 §5.2）。
- 受け入れ条件「実行中の cb が読むバッファへ書き込まない」は、C1 が **ホストの置き場だけに書き、デバイスへのアップロードは今と同じ位置（入口の `upload_inputs`）のまま**であることで満たす。
  - 構造: 先読みの入口 `ReplaySet::prefetch`・`ReplayRunner::stage_input` は `BackendOps` を受け取らない。
  - テスト: `prefetch_tests.rs::the_mask_prefetch_only_fills_the_host_slot_and_never_calls_the_device`（合成バックエンドの部品呼び出し・待ち・早期投入の記録が先読みの前後で不変）。

## 変えた箇所（試作コミット差分 +542 −33、10 ファイル）

| ファイル | 内容 |
|---|---|
| `crates/tensor-core/src/rng.rs` | `Xorshift64Star` に `#[derive(Clone, PartialEq, Eq)]`（+4 行）。 |
| `crates/autodiff/src/replay/prefetch_mask.rs`（新規） | 診断スイッチ・`StagedMask { s0, s1, mask }`・`stage`（グローバルを写すだけで進めない）・`claim`（`with_global_rng` の 1 回のロックの中で `*g == s0` を照合し、一致したら `*g = s1`）・`mask_from`（`dropout_mask` と同じ変換）。 |
| `crates/autodiff/src/replay/run.rs` | `StagedInput` に `mask` を持たせ、`stage_input(input, with_mask)`・`begin_with`（マスクを返す）・`take_drop_mask`（一致なら使用・不一致なら捨てて `dropout_mask`）。入口の `dropout_mask` の位置（消費の位置）は変えない。カウンタ `mask_hits`・`mask_mismatches`。 |
| `crates/autodiff/src/replay/set.rs` | `prefetch_mask` 設定（構築時に `prefetch` かつスイッチ）・計数 `mask_staged`・`mask_used`・`mask_discarded`（理由は `discarded` と同じ鍵に `rng_mismatch` を足す）。置き場を捨てる全経路（export・import・Diverged・stale ほか）で一緒に数える。 |
| `crates/autodiff/src/replay/diag.rs`・`mod.rs`・`lib.rs` | `#[doc(hidden)]` の `__set_replay_prefetch_mask`・`__replay_prefetch_mask`、`__ReplayPrefetchCounters` に 3 欄。facade では再公開しない。 |
| `crates/facade/examples/c3_train_breakdown.rs` | `--replay-prefetch-mask off\|on`（既定 off。`--replay on`・`--replay-prefetch l2` が必要・未知の値は拒否）。l2 の窓の順を「次の seed を設定 → 先読み」へ。`--verify-replay` の export・import 後の再先読みの前にも次の seed を設定。on のときだけ `replay_prefetch_mask*` キーを出力。 |
| テスト | autodiff `prefetch_tests.rs` +2、backend-cpu `replay_c3_cpu.rs`（`Drive::SplitMask` と `prefetch_mask_matches_no_mask_in_every_case`）、example のテスト +2。 |

## 動作と失敗時の扱い

1. 先読み（l2 の窓。cb2 の GPU 実行中）: 次の seed を設定した後のグローバル RNG を写して s0 とし、写しから `[rows, hidden]` のマスクを `rand` と同じ順に引いて s1 を得る。グローバルは進めない。
2. 次の step の入口（今の `dropout_mask` の位置）: `claim` が 1 回のロックの中で照合する。一致 → グローバルを s1 に置換してマスクを使う。不一致 → 何も変えず捨て、今と同じ `dropout_mask` で引く（`rng_mismatch`）。
3. `Diverged`・export・import・計画の変更・入力の指紋不一致・stale: 置き場ごと捨てるだけ（グローバルは進んでいないので戻すものはない）。入口で消費した後の `Diverged` で消費が戻らないのも今と同じ。
4. 先読みが失敗しても（マスクを作れない）エラーにせず先読みしないだけ。
5. off（既定）: 置き場にマスクを載せず、`dropout_mask` の呼び出しは main と同一。example の窓の順の変更は、off では先読みが RNG に触れないので乱数列に影響しない（下の確認で loss の bit 列が一致）。

## `unsafe`・依存

- `unsafe` の増減: **0**。依存の追加: なし。公開 API の変更: なし（`#[doc(hidden)]` の診断入口の追加のみ。`facade_does_not_expose_rng_internal_types` は通る）。
- 乱数列・シード・消費順・数値契約・許容誤差は変えない。

## 確認の結果

Linux（`CARGO_BUILD_JOBS=3`）:

- `cargo fmt --all --check` 通る。
- `cargo clippy --locked -p fandhe-ai-tensor-core -p fandhe-ai-autodiff -p fandhe-ai-backend-cpu -p fandhe-ai --all-targets -- -D warnings` 警告 0。
- `cargo test --locked -p fandhe-ai-autodiff --lib` 2564 passed（replay 99・新規 2）。`-p fandhe-ai-tensor-core --lib rng` 58 passed。`-p fandhe-ai --test api_surface facade_does_not_expose` 4 passed。
- `-p fandhe-ai-backend-cpu --test replay_c3_cpu` 14 passed（2 ignored は実寸）。
  - 全呼び方（Plain・Lookahead・Split・SplitMask）×下ろし方 A・B×3 運用形×bias correction 有無で、loss・全勾配・params・AdamW の状態が eager と bit 一致。Plain・Lookahead は step 後のグローバル RNG の次の 4 個も eager と一致。
  - `prefetch_mask_matches_no_mask_in_every_case`: 通常（使用 1）・別の乱数を引く（`rng_mismatch`）・シードを変える（`rng_mismatch`）・export→import（`export`）・Diverged（`diverged`）の各場合で、マスクあり／なしの loss・2 step 目の勾配・step 後の RNG の次の 4 個が bit 一致し、計数が期待どおり（下ろし方 A・B）。
- `-p fandhe-ai --example c3_train_breakdown` 27 passed（verify with mask の CPU 5 step で不一致 0・使用 ≥3・off は計数 0）。

Mac mini（Apple M4・`--release --locked`・`ulimit -n 4096`・hw-lock owner `claude-5287`。`verify.sh`・`verify-result.txt`）:

`--device metal --layer 0 --seq-len 135 --fused-pool public --replay on --replay-lowering b --replay-wait spin --verify-replay 60`

| 腕 | 結果 | 先読みの計数 |
|---|---|---|
| 前倒しなし | `pass:true`・不一致 0・replayed 59 | — |
| l2・mask off（既定） | `pass:true`・不一致 0 | staged 116・hits 58・discarded {export:58}・mask キーなし |
| l2・mask off（明示） | `pass:true`・不一致 0 | 同上 |
| l2・mask on | `pass:true`・不一致 0 | staged 116・hits 58・**mask_staged 116・mask_used 58**・mask_discarded {export:58} |

- off と on で 59 step の `loss_replay_bits` 列のハッシュが一致（e96efc3f…）。
- on で `mask_used` が 58（0 でない）。staged 116 は窓で載せたもの 58（export で捨てる）と export・import 後に載せ直したもの 58（使う）の合計。
- Mac 上のテスト: autodiff replay 99 passed・example 27 passed・`replay_c3_metal --ignored` 29 passed。

## 増えるメモリ

- ホストのみ。置き場 1 つあたり マスク `[64, 384]` f32 = 98,304 B ＋ RNG の状態 2 個 16 B = **約 98.3 KB**（設計 §5 の見込みと同じ）。置き場は 1 つで、次の先読みか入口で置き換わる・消費される。デバイスのメモリは増えない。
- 今の入口の `dropout_mask` が step ごとに作る同量のホスト割り当てを前の窓へ移すだけで、1 step あたりの割り当て総量は変わらない（`rand` の中間テンソル分は `mask_from` が省く）。

## 本実装に要る承認

1. `fandhe-ai-tensor-core` の `Xorshift64Star` への `Clone`・`PartialEq`・`Eq`（内部クレート。facade はこの型を再公開しない。`compat-api-scope.md` §0 との突合を所有者へ。既存の `Generator::clone` のコメントは「`Xorshift64Star` に `Clone` を derive しない設計判断」と書いており、その判断の変更にあたる）。
2. 乱数の消費順は変えないので RNG 契約の承認は要らない（グローバルから先に直接引く形は採っていない）。
3. 呼び出し側（example）が「次の seed を設定してから先読み」の順を守る前提。守らなければ毎回 `rng_mismatch` で捨てるだけで、正しさは損なわない（効果がなくなる）。

## 分からなかったこと・注意

- 効果（step 時間の短縮）は測っていない。見込みは内訳記録 §41.4 の参考値 40.9〜46.7 µs（マスク生成）で、実際に GPU の実行時間の裏へ隠れる分は #5290・#5291 で測る。マスクのホスト生成は `rand` 1 要素ずつの逐次処理で、窓の長さ（cb2 の GPU 時間）に収まるかは未確認。
- verify の実行ではマスクの使用は export・import の後の再先読み経路（58 回）。export なしの自由走行での使用は CPU の `replay_c3_cpu`（FreeRun・SplitMask）で確認した（Metal では未実行）。
- 並列に走る autodiff の単体テストはグローバル RNG の値を見ない（共有のため）。値の一致は backend-cpu の直列化したテストが持つ。

## コミット（ローカルのみ・push していない）

- 試作 `proto/5287-c1-mask`: `1bff65477`（worktree `.claude/worktrees/p5287`）
- 要約 `docs/5287-proto-summary`: 本コミット（worktree `.claude/worktrees/d5287`）
