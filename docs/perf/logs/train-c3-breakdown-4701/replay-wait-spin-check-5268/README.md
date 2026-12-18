# 再生の待ち方 spin の実機確認（#5268）

再生の cb 完了待ちを spin にする段階 1（`MetalContext::synchronize_spin`・`BackendOps::synchronize_device_spin`・example の `--replay-wait wait|spin`。設計記録 `docs/metal-replay-wait-spin-design.md` の形 (i)）を、Apple M4（Mac mini）の実機で確かめた記録。

**値は試験の記録で、性能の baseline にしない。** 時間（ms・µs）は書いていない。判定は正しさ（`to_bits` 一致・テストの pass）だけ。

## 条件

- 対象: main `1b21bcbc3`（#5274 の後）を `git archive` で転送。`crates/`・`scripts/`・公開面・依存・許容誤差は変えていない（テストの追加もしていない）。
- 機材: Apple M4（Mac mini）・release ビルド・`--locked`・`ulimit -n 4096`。実行日 2026-12-18 UTC（15:13〜15:39Z）。
- hw-lock（owner `claude-5268`）を全体で 1 回取得し、終了時に解放。ps ゲート（`ps_gate_allusers.sh`）は前後に 1 回ずつ通した。前後とも終了コード 0（ok）で、発火による待ち直しは 0 回（前の記録には OS デーモン mds_stores が %CPU 上位に出たが、ゲートの停止条件の対象外）。ゲートのログはコミットしない。
- 駆動: example `c3_train_breakdown`（`crates/facade/examples/c3_train_breakdown.rs`）を `--device metal --layer 0 --seq-len 135 --mask-mode add --fused-pool public --replay on --replay-lowering b --replay-prefetch {off,l1,l2} --replay-wait {wait,spin} --verify-replay 60`。`docs/perf/train-c3-step-breakdown.md` §41（`--replay-prefetch`・`--verify-replay 60` の駆動）・§42（allin の腕）と同じ引数に、`--replay-wait` だけを足した。エンコード・非有限検査は既定（lean・GPU 側）のまま。

## 1. `--verify-replay 60` の結果（6 通り）

`verify-<wait|spin>-<off|l1|l2>.jsonl` が各 run の最終行（`kind:"verify_replay"`。時間のキーを持たない行をそのまま）。6 本とも rc=0・`"pass":true`。

| 待ち | 前倒し | rc | pass | mismatch_elems | max_abs_diff | replayed_steps | replay_steps_diverged | replay_spin_waits | replay_spin_fallbacks |
|------|--------|----|------|----------------|--------------|----------------|-----------------------|-------------------|-----------------------|
| wait | off | 0 | true | 0 | 0 | 59 | 0 | （キーなし） | （キーなし） |
| wait | l1 | 0 | true | 0 | 0 | 59 | 0 | （キーなし） | （キーなし） |
| wait | l2 | 0 | true | 0 | 0 | 59 | 0 | （キーなし） | （キーなし） |
| spin | off | 0 | true | 0 | 0 | 59 | 0 | 120 | 0 |
| spin | l1 | 0 | true | 0 | 0 | 59 | 0 | 120 | 0 |
| spin | l2 | 0 | true | 0 | 0 | 59 | 0 | 120 | 0 |

- 全件 mismatch 0（loss・全勾配・更新後 params・AdamW 状態の `to_bits` 一致。`max_ulp_diff` も 0）。
- spin の `replay_spin_waits` は 3 本とも 120 で 0 より大きい（`replayed_steps` 59 との算術的な内訳は突き合わせていない）。`replay_spin_fallbacks` は 3 本とも 0（予算 20 ms の超過なし）。
- wait の行に `replay_wait` キーが無いのは仕様（wait は出力不変）。`replay_fallbacks` の `state_not_imported` 1 件は 6 本とも同じで、§41・§42 の `--verify-replay` の行と同じ値（spin の予算フォールバック `replay_spin_fallbacks` とは別のカウンタ）。
- 前倒し l1・l2 の置き場の使用回数は staged 116・hits 58・discarded `{"export":58}`（wait・spin とも同じ）。

## 2. 失敗系（fail-closed・状態を commit しない）

段階 1 は status の Completed／Error を spin で見つけ、完了を確認してから読む。確認の尾（`synchronize` と共通の status・`error()`・失敗トークンの伝播）は wait と同じコードを通るので、失敗の扱いは wait と同一になる設計。以下はその確かめ。ログから `... ok` を名指しで確認した（全件 `0 failed`）。

| 事象 | 実機で起こせるか | 代わりの確かめ方と結果 |
|------|------------------|------------------------|
| cb エラー | 起こせない（本物の `MTLCommandBufferStatus::Error` を安全に作れない。`spin_sync_real_device_tests_5265.rs` の冒頭コメントのとおり、実機で `status == Error` の分岐は踏んでいない） | 実機（`#[ignore]`）の `spin_sync_real_device_tests_5265::status_bundle_failure_is_reported_identically_by_spin`・`spin_then_memory_real_device_tests_5266::status_bundle_failure_after_spin_is_reported_like_wait`（CE の不正 target で cb は成功し status の束が token へ `InvalidArgument`。spin の結果が wait と同一）が pass。autodiff の fake ops テスト（`crates/autodiff/src/replay/run_tests.rs`）の `spin_failure_at_wait_one_poisons_the_plan_only`（spin の 1 回目の待ちが失敗すると `Err(Poisoned)`・計画だけ poison で状態は無傷・`step_count` 0・snapshot 可）・`spin_failure_at_wait_two_poisons_the_state_without_commit`（2 回目の待ちが失敗すると `Err(Poisoned)`・計画も状態も poison・`step_count` は失敗した step の分だけ進まない〔1 のまま〕・snapshot 不可）・`a_deferred_token_failure_is_collected_after_the_spin`（失敗トークンは spin の後に回収され `Err(Poisoned)`・計画だけ poison）が pass（`run_tests.rs`。assert の内容に合わせて記載） |
| タイムアウト | 段階 1 では予算超過は失敗でなくフォールバック（設計 §2.3。成否の判定に使わず、成功と推定もしない） | 実機の `zero_budget_falls_back_to_wait_and_still_succeeds`（予算 0 の spin が成功し、出力が wait と bit 一致、`spin_fallbacks` と待ちの回数が等しい。予算 0 で必ず切り替わることはテスト自身が `spin_until` の単体テストに任せている）が pass。`spin_until` の単体テスト（`crates/backend-metal/src/batch_state.rs`。`--lib batch_state` の 15 件。うち spin の 6 件: `spin_checks_clock_on_first_iteration_so_zero_budget_falls_back_deterministically`・`spin_polls_until_terminal_within_budget`・`spin_terminal_at_the_same_iteration_as_budget_wins`・`spin_returns_terminal_immediately_without_reading_clock`・`spin_clock_is_read_only_every_interval`・`spin_zero_interval_is_treated_as_one`）が pass。実 C3 では `replay_spin_fallbacks` 0（予算内で完了） |
| 非有限 | 実機の spin ＋非有限は通していない（`crates/facade/tests/replay_c3_metal.rs` は spin に切り替えず wait 既定で回る。非有限の注入は wait の GPU 検査・host 検査で確認） | fake ops の `non_finite_values_diverge_and_restore_under_spin`（host・gpu 検査 × 注入 4 種で、spin でも期待の位置の `Diverged` を返し、`step_count` が進まず snapshot が step 前と一致し、poison せず、次の step が `Applied` になる）と、spin なしの対 `non_finite_values_diverge_and_restore_the_state` が pass。spin の実 C3 は `replay_steps_diverged` 0・`all_finite` true |
| event 不着 | 段階 1 に該当しない（次節） | — |

## 3. 段階 2 の条件が適用外である理由

issue の「event の時点で読んだ値と完了後の値の一致」「event が来ない場合」は、設計記録 §2.2 の形 (ii)（段階 2。event の時点で読み、status の確認を後ろへ回す）の条件。段階 1 は形 (i) で、**event を使わず、status が Completed になる（または Error になる）のを spin で確かめてから読む**。したがって「event の時点で読んだ値」は存在せず、完了後の値との突き合わせの対象もない（確認前の読みが無いので、wait と同じく読む値はすべて確認済み。実 C3 の全値の `to_bits` 一致は上記 1 の `--verify-replay` が担う）。「event 不着」も、event に依存する検出が無いので起こり得ない（完了の検出は status の spin と、予算超過時のフォールバックの `waitUntilCompleted`）。段階 2 を採る場合は、この 2 項目を段階 2 の試験として改めて実機で確かめる。

## 4. テスト件数（Mac mini・release・全件 0 failed）

| コマンド | passed | failed | ignored |
|----------|--------|--------|---------|
| `cargo test --release -p fandhe-ai-backend-metal --no-fail-fast -- --ignored` | 708 | 0 | 0（lib 231・残りは `tests/` の実機テスト。doc-tests 0） |
| `cargo test --release -p fandhe-ai-backend-metal --lib batch_state`（`ignore` でない単体） | 15 | 0 | 0 |
| `cargo test --release -p fandhe-ai-autodiff --lib replay:: -- --include-ignored` | 73 | 0 | 0 |
| `cargo test --release -p fandhe-ai-autodiff --test replay_ref_parity -- --include-ignored` | 2 | 0 | 0 |
| `cargo test --release -p fandhe-ai --test replay_c3_metal -- --ignored` | 29 | 0 | 0 |

- 合計 827 件 pass・0 failed。上記のとおり `replay_c3_metal` は wait 既定で回り、spin での実機の再生は上の `--verify-replay` が担う。
- `cargo test -p fandhe-ai-backend-metal -- --ignored` の `--test "*"` は `internal-diagnostics` 必須ターゲットで落ちるので、`-p` 指定だけで流した（`required-features` のターゲットは対象外）。

## 5. 匿名化

README・JSON とも、ホームディレクトリの絶対パス・ユーザー名・ホスト名・IP を含まないことを grep で確かめた（結果は報告に記載）。`.trace`・ゲートのログ・stdout 全量・各テストのログは置いていない。
