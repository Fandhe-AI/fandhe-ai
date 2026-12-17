# Metal 再生の CE を GPU 化して待ち 1 回にする設計（設計記録）

## 0. 位置づけ・承認根拠・境界・結論

> **止める条件に当たる・所有者の判断待ち・後続の実装 issue（#5240・#5243〜#5245）には進まない。** 結論は §2.5 の (iii)「ホスト CE と bit 一致を構成から保証できない。保つには数値の契約の変更が要る」。所有者の既存の決定（`metal-train-step-single-wait-design.md` §11 の 8 で (b)「CE はホストに残し、2 回待ちの段 2a で止める」。§11.1・2026-12-14）は変わらず有効で、本記録はそれを覆さない。覆すかどうかは §6 で所有者へ戻す。

- **承認根拠: なし**。本記録はコードと既存の記録を読んだ設計の記録までで、実際に得ていない承認は書かない。`crates/`・`docs/spec/`・公開面・依存・許容誤差（`RELATIVE_TOLERANCE`・`ABSOLUTE_RESCUE_THRESHOLD`）・baseline・数値の契約は変えない。Mac での新しい計測はしていない
- イシュー #5239、親 #5232（Phase 10）。後続は #5240（CE の GPU 部品）・#5243（待ち 1 回の再生ループ）・#5244・#5245。書式は [`decision-record-template.md`](decision-record-template.md)。兄弟の記録は [`metal-replay-nonfinite-gpu-check-design.md`](metal-replay-nonfinite-gpu-check-design.md)（#5236）・[`metal-replay-encode-reduction-design.md`](metal-replay-encode-reduction-design.md)（#5233）。上位の設計は [`metal-train-step-single-wait-design.md`](metal-train-step-single-wait-design.md)
- コードの行番号は main `76050e68d` で確かめた。計時の出典は [`perf/train-c3-step-breakdown.md`](perf/train-c3-step-breakdown.md) §39.7（#5228）
- 対象は下ろし方 B（Metal の既定。#5227）の再生ループ（`crates/autodiff/src/replay/run.rs`）。1 step は今、cb1（順伝播）→ 待ち 1 → ホストの CE・勾配 → cb2（逆伝播・更新）→ 待ち 2 で、待ちが 2 回ある
- **推奨**: 案 4（今は何もしない。2 回待ちのまま）。理由は、bit 一致を構成から保証できる案（案 2）がホストの CE の値を変える契約の変更で、保証できない案（案 1・3）で足りるかは所有者の判断だから。見込みの上限は約 297 µs（B の step 5748.5 µs の約 5%）で、正味は未測定（§5）

## 1. 今のホスト CE の整理（受け入れ条件 1）

`host_phase`（`run.rs:1562`）が待ち 1 と待ち 2 の間で行う処理。

| # | 処理 | 関数・場所 | 演算順・縮約 |
|---|---|---|---|
| 1 | 読み出し | `download_many`（`run.rs:1591`） | pooled（A は k 個、B は `pooled3` の 1 個）、A だけ枝ごとの arg、`mm_out`、`bias_stage` を 1 回の同期で読む |
| 2 | pooled の非有限検査 | `all_finite`（`run.rs:49`。`host_phase` 内） | 不一致なら `AfterWait1Pooled` |
| 3 | 当たり表（A だけ） | `dx_hits_from_arg`（`host_phase` 内） | B は GPU の `bits` が持つのでホストでは作らない |
| 4 | bias 加算 | `eval::add`（`host_phase` 内。計画上は `Part::HostBiasAddCe`） | ホストの f32 加算 |
| 5 | 損失 | `eval::cross_entropy_loss`（`eval.rs:4072`） | 行ごと: 初期値 -inf から `nan_propagating_max` の左畳み込み → `sum_exp += (x - m).exp()` を列順に f32 → `lse = m + sum_exp.ln()` → `total += lse - logit[t]` を行順に f32。Mean は `total / n as f32`（逆数乗算ではない） |
| 6 | dlogits | `grad::cross_entropy_loss_vjp`（`grad.rs:9177`）。softmax は `eval::softmax_along`（`eval.rs:1671`） | max → `exp` を書きながら逐次和 → 各要素 `/= sum_exp` → `[t] -= 1.0` → `* scale`。`scale = 1.0 / n as f32`（`grad.rs:9048`） |
| 7 | 損失・dlogits の非有限検査 | `host_phase` 内（`run.rs:1631` 付近） | 不一致なら `HostCe` |
| 8 | bias 勾配 | `eval::reduce_bias_grad_rows`（`eval.rs:134`）→ `tensor-core::grad_reduce_ref::bias_grad_rows_f64`（`grad_reduce_ref.rs:89`） | 行方向の f64 逐次和を最後に 1 回 f32 へ。`m == 1` は縮約せず直接コピー（`grad_reduce_ref.rs:97`） |
| 9 | アップロード | `host_phase` 末尾（`run.rs:1634`） | dlogits を `logits_grad` slot へ、bias 勾配を grads の bias 区間へ |

- **exp と ln の実体**: 5・6 の `f32::exp`・`f32::ln` は Rust の std を通ってプラットフォームの libm を呼ぶ（macOS は libsystem_m の `expf`・`logf`、Linux CI は glibc）。`crates/tensor-core`・`crates/autodiff` に自前の決定的な exp・ln は無い（`grep -n "fn exp\b\|fn ln\b" crates/tensor-core/src` が見つけるのは `BackendOps` の trait メソッドだけ）。**つまりホスト CE の値そのものがプラットフォームと OS の版に依存する**。`cumulative.rs:16`・`rng.rs:193` も同じ前提（libm 依存）で書いている
- 待ちの間の仕事のうち、§39.7 が数えるのは「読み出し・CE・書き込み 28 µs」と cb2 の encode 56 µs（間のホスト 90 µs の内訳）。待ち 1 の上乗せは 268.4 µs

## 2. GPU で同じ結果を出す方式と bit 一致の判定（受け入れ条件 2）

### 2.1 判定の鍵

bit 一致は、GPU の exp・log が、ホストの `f32::exp`・`f32::ln`（Mac では libsystem_m）と、取りうる全入力で一致するときに限り成り立つ。加減乗除・比較・縮約の順は、1 スレッドで列順・行順に逐次に流し、非正規化数をビットで扱えば揃えられる（§2.3）。揃えられないのは exp・log である。

### 2.2 案

| 案 | 内容 | 数値の契約への影響 |
|---|---|---|
| 1 | 既存の Metal CE カーネル（`cross_entropy.metal`。#4365）を再利用する | bit 一致しない（REQ-2 判定のみ）。§11 の 8 の (a) に当たり、**所有者の承認が要る**（今の決定は (b)）。判定が緩む範囲が広がる（決定 11〈`compat-gpu-fit-entry-decision.md:388`〉は常駐チェーンの CE × Adam／AdamW だけの例外） |
| 2 | 自前の決定的な exp・log（整数演算の soft-f32）を `tensor-core` に置き、ホストと GPU の両方がそれを使う | GPU と構成的に bit 一致する。ただし eager・CPU のホスト CE の値が libm の値から変わる。baseline と REQ-2 判定への影響を測り直す必要があり、**数値の契約の変更で承認が要る**。soft-f32 の exp・log は GPU 時間も増える（未測定） |
| 3 | Apple の libm を写した exp・log を MSL で書き、Mac で全入力を照合する | 照合は観測にとどまり保証にならない（§2.4）。Apple の libm は実装が公開されておらず OS の更新で変わりうる。Linux CI のホストは glibc なので、CI で同じ照合はできない。照合した結果が今の OS の版にしか効かない |
| 4 | 何もしない（2 回待ちのまま。§11 の 8 の (b)） | 変更なし。見込みの約 297 µs は残る |

### 2.3 FTZ・fast-math・縮約の順

- **FTZ**: Apple GPU は比較・積で非正規化数を 0 扱いにする（#5201・#3218）。既存の CE の逆伝播は、非正規化域に落ちる非目標要素を 2^64 へ退避する経路で計算するため、FTZ 下ではホストと bit 一致しない（`cross_entropy.metal` 冒頭の注）。食い違いの元は次の 3 つ。(a) `e / sum`・`* scale` の結果が非正規化数になる要素、(b) 非正規化数の logit が max の比較を通る場合、(c) `lse = mx + log(sum)` で `log(sum) = 0` のとき非正規化数の `mx` がそのまま残る場合。bit 一致を狙うなら、積・商・和を soft-f32 で整数演算にするか、ビットで判定する（#5201 の方針）必要がある
- **fast-math**: `crates/backend-metal/src/pipeline.rs:166`・`:167` が `MathMode::Safe`・`MathFloatingPointFunctions::Precise` に固定している（テストは `:535`〜）。fast-math は off で、FMA の自動生成も無い。ただし Precise でも、組み込みの `exp`・`log` の精度は MSL の仕様が許す ULP 上限の範囲でしか保証されず、libm と同じ値を返す保証ではない。仕様の表の ULP の数値は**この記録では確かめていない**（確かめた値として書かない）
- **縮約の順**: 1 行 1 スレッドの列順の逐次和と、損失の行順の和を 1 スレッドで取れば順は固定できる（既存の `ce_row_loss_f32`・`ce_finalize_f32` が同じ形）。bias 勾配は既存の soft-f64 カーネル `gemm.metal::gemm_bias_grad_reduce_f32` が、ホスト参照 `reduce_bias_grad_rows` と**bit 完全一致する契約**で実装済み（`metal-grad-reduction-parity-judgment-decision.md` §2。実機の照合は `backend-metal/tests/gemm_bias_grad_reduce_bit_match.rs`）。**`m == 1` の直接コピー分岐をこのカーネルが同じに扱うかは、この記録では未確認**で、#5240 で確かめる点にする

### 2.4 案ごとの根拠

- 案 1: 既存の実測が根拠。`compat-gpu-fit-entry-decision.md` の決定 11 の節は、Metal の CE × Adam／AdamW が 12 構成すべてで bit 不一致、うち 5 構成は更新後パラメータが REQ-2 も外れたと記録する。ただしこの不一致は exp・log と 2^64 退避経路のどちらが原因か切り分けられていない。**原因を exp・log だけに帰さない**
- 案 2: 構成から保証できるのは、ホストと GPU が同じ整数演算の列を実行するから。代償は、eager（autodiff の `Var::cross_entropy_loss`）と CPU 部品の値が変わること
- 案 3: 全入力の照合の範囲は、exp が負の有限値と ±0・-inf・NaN（f32 で約 2^31 個）、log が `sum` の範囲（C3 の C=9 では [1, 9] 程度）。照合に通っても、(1) Apple の libm の実装は OS の更新で変わりうる、(2) ホストの値は Linux では glibc で、そもそも別の値である（CI の参照にならない）、(3) 全数照合は観測であって構成からの保証ではない。したがって「保てる」とは書かず、案 3 を採るかどうか自体を所有者の判断に回す

### 2.5 結論

- **(iii) 保てない（構成から保証できない）。契約の変更が要る**。ホスト CE の exp・ln が libm 依存である以上、GPU 側が libm と bit 一致する保証を構成から得る手段は無い。構成から保証できるのは案 2 だけで、それはホスト CE の値を変える（数値の契約の変更）
- 案 3 の全数照合が将来通っても (ii)「条件付き（実機の照合に依存）」にとどまり、「保てる」とは書かない
- 止める条件に当たるので、後続の実装 issue には進まない。次節以降（§3・§4・§5）は、所有者が案 1・2・3 のどれかを採った場合に使う設計として残す

## 3. 待ち 1 回の再生の流れ（受け入れ条件 3。案 1〜3 のどれかを採った場合）

対象は下ろし方 B に限る。A は当たり表をホストで作る（`host_phase` 内）ので待ち 2 回のまま残す。A も 1 回にするなら当たり表の GPU 化が要る。

### 3.1 encode の順（cb 1 個）

1. cb1 相当の順伝播（`prepare_adamw`〈`run.rs:1249`〉は cb より前）
2. bias の加算（`HostBiasAddCe` に当たる部分の GPU 版）
3. CE の損失と dlogits（案 1〜3 の部品）
4. bias 勾配（`gemm_bias_grad_reduce_f32`）
5. 検査部品（#5236 §2）で、待ち 1 側のカテゴリ（pooled・loss・dlogits）のフラグを立てる
6. 逆伝播（`encode_backward`）
7. `snapshot_reserve`（`run.rs:1888`。`encode_update` の頭）
8. grouped AdamW
9. `fill_rows`
10. 待ち 2 側の検査部品（Upstream・Params・Moments）
11. commit。待ち 1 回

### 3.2 損失を読む時点

待ちの後に、フラグの語と損失（`loss` の 1 要素）を 1 回の `download_many` で読む。読むのは `commit_adamw` より前（不変条件。`run.rs` 冒頭）。

### 3.3 非有限の検出と eager への戻し

フラグは Pooled → HostCe → Upstream → Params → Moments の優先順で見て、今と同じ `DivergePoint` を返す（`run_tests.rs` の `non_finite_values_diverge_and_restore_the_state` と同じ値）。

| 点 | 今 | 待ち 1 回の流れ |
|---|---|---|
| `AfterWait1Pooled`・`HostCe` | 待ち 1 の直後。状態が無傷（`snapshot_reserve` の前）なので戻しは要らず、待ち 1 回 | AdamW まで encode した後になる。`restore_reserve`（d2d コピー 3 回）→ 追加の待ち → `Diverged`。**待ちが 1 → 2 回に増え、戻しの範囲が params・m・v に広がる** |
| `AfterWait2*` | 待ち 2 の後に `restore_reserve` → 3 回目の待ち（`run.rs:1270`〜） | 同じ（待ちは 1 → 2 回） |

- 「損失の非有限なら AdamW を GPU 側で実行しない」条件実行は、eager と共有のカーネルを変える・indirect command buffer が新しい FFI と `unsafe` を要する。どちらも採らない（**採るにはユーザーの承認が要る**）
- `SetStep::Diverged` → export → eager でやり直し → `try_record`（`set.rs`・`diag.rs`）。export は戻しの完了を待った後に行う。dropout の RNG の消費は戻らない（今と同じ）
- 不正な target（範囲外）の通知: targets をデバイスへアップロードし、不正な行は status（`context.rs::encode_with_status`）で通知する。非有限のフラグとは**分ける**（`Poisoned` と `Diverged` の区別を保つ）

### 3.4 AdamW の状態の受け渡し

- `prepare_adamw`（`state.rs:542`）は cb の前。`commit_adamw` は、待ち・失敗トークン・フラグの検査がすべて通った後にだけ呼ぶ。`Stage` の遷移（`snapshot_reserve` 以降は状態が dirty）も今と同じ

### 3.5 失敗処理

- 部品が `Unsupported` を返したら、今の待ち 2 回のホスト CE の経路へ戻る（fail-closed）
- 検査部品の「走った」ビットが無ければ `Poisoned`（#5236 §2.5）
- 影の経路 `run_shadow`（`run.rs:1339`）と最初の step の突き合わせ（`--verify-replay`）は、案 1 では loss・dlogits を REQ-2、更新後パラメータを観測で比べ、案 2 では bit で比べる。案 3 は bit を目標にし、外れたら止めて所有者へ戻す

## 4. CPU の経路（受け入れ条件 4）

- `backend-cpu::ops_train_chain_parts.rs` の CE（損失 `cross_entropy_loss_device_core`〈`:786`〉、勾配は同ファイルの `:880` 台〜。要確認の行は §1 の関数名で引く）は、ホスト CE と**同じ演算順・同じ libm の `exp`・`ln`**（`:812`・`:814`・`:904`。`:895` 付近が勾配）で、同じ式の写しである。値は一致する見込みだが、この記録では実行して確かめていない
- **推奨**: CPU はホスト CE のまま（`Unsupported` → 待ち 2 回）。CPU には待ちの固定費が無く、利得がほぼ無い
- 案 2 を採るなら、式を写さず 1 か所に置く参照核を `tensor-core` へ足し、ホスト・CPU 部品・Metal の逐語モデルが同じ核を使う（先例: `grad_reduce_ref`〈#4381〉）。このとき eager と CPU 部品の値が変わるので、REQ-2 判定・baseline の測り直しが要る
- テストの分担: CI は MSL をコンパイルしないので、逐語のホストモデルを CI（Linux）で、Mac の照合を `#[ignore]` で行う

## 5. 見込みとリスク（受け入れ条件 5）

- **上限の目安**: 約 297 µs（§39.7。待ち 1 の上乗せ 268.4 µs＋間のホスト 28.2 µs）。B の step 5748.5 µs の約 5%。MLX GPU step_compile（5.203 ms）との差 0.55 ms の約半分
- 差し引くもので、**正味は未測定**: CE・bias 勾配・検査の encode の増分（1 encode あたり約 4.1 µs の推定。#5233）／CE の GPU 時間（64×9 程度。soft-f32 の exp・log を使う案 2 は増える）／cb が長くなる分
- リスク:
  - libm の OS 依存（案 3 の照合が OS の更新で外れる）
  - 全数照合が観測にとどまる
  - `Diverged` のとき待ちが増える（§3.3）。非有限が起きない通常の step では影響しない
  - A は対象外
  - 段 3（先行投入）との関係: 非有限の検査の前に cb を commit しない契約と、1 cb の再生は相性がよいが、`Diverged` の復元の範囲が広がる
  - 案 1 は判定が緩む範囲が広がる

## 6. 所有者へ戻す論点

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|---|---|---|---|
| 1. CE の GPU 化を進めるか、どの案か | 案 1（REQ-2 判定へ広げる。§11 の 8 の (a)）／案 2（ホスト CE の数値を変える）／案 3（libm を写して全数照合。保証にならない）／案 4（2 回待ち） | 案 4。上限約 297 µs（約 5%）に対し、案 1・2 は契約の変更、案 3 は保証にならない。**案 1・2 は採るには承認が要る** | 案 4（#5240・#5243〜#5245 に進まない） |
| 2. `BackendOps` へ新しい再生部品を足す | 足す／足さない | 案 1〜3 を採る場合だけ検討。公開 API に当たるかは `compat-api-scope.md` §0 で判断し、当たるなら**承認が要る** | 実装しない |
| 3. 新しい `unsafe`・NoCopy・依存 | 要る／要らない | 今の推奨では 0 件。要る案（条件実行の ICB・共有メモリの直接読み）は採らない。**採るにはユーザーの承認と security-auditor の監査が要る** | 実装しない |

実際に得た承認は無い（承認: なし）。

## 7. 保守・運用チェックリスト（イシュー #5239）

### 7.1 公開形
該当なし。本記録は文書だけで公開面を変えない。案 1〜3 の部品は `BackendOps` の内部拡張（既定 `Unsupported`）で、`facade` に出さない。公開 API に当たるかは §6 の 2。

### 7.2 rustdoc と doctest の例
該当なし（コードを足さない）。

### 7.3 エラー型
該当なし。設計上は、範囲・形の検査は `checked_*` で encode より前に型付きエラーにし（REQ-8）、不正 target は status で通知し、非有限のフラグとは分ける（§3.3）。

### 7.4 テスト計画
- 受け入れ基準の対応: 1 → §1、2 → §2、3 → §3、4 → §4、5 → §5、6 → 本記録と `docs/README.md` の索引、7 → `crates/` を変えない
- 後続（所有者が案 1〜3 を採った場合）: CI は逐語のホストモデルと CPU の実装の突き合わせ、`#[ignore]` は Mac の全数照合・bit 比較。`<metal-node>` 未実測

### 7.5 数値契約
REQ-2 統一複合判定・tolerance 定数・baseline は変えない。FMA 契約・f64 長軸縮約の契約にも触れない。案 1・2 は契約の変更に当たり、所有者の承認が要る（§6 の 1）。

### 7.6 互換への影響
該当なし（文書のみ）。

### 7.7 適用記録・索引・追跡表
- [x] `docs/README.md` の索引を更新した
- 該当なし: `compat-api-scope.md` の適用記録（公開形を決めない）・追跡表（行を動かさない）

### 7.8 ベンチと性能への影響
既定経路は変わらない。見込みは §5（未測定）。計測しない。

### 7.9 依存の追加の有無
- 依存追加: なし。許容区分・禁止リストに触れない
- 新規 `unsafe`: なし

## 8. 制約・セキュリティ・スコープ外

- OWASP: A03（設計では範囲・形を `checked_*` で encode 前に検査）、A04・A08（`Diverged` と `Poisoned` を区別し、「走った」ビットで検査しなかった step を有限と誤認しない。`commit_adamw` は検査の後にだけ呼ぶ。`Unsupported` は待ち 2 回の経路へ戻す。fail-closed）、A06（依存を足さない）。秘密情報・実機のホスト名・個人のパスは書かない
- スコープ外: 他の docs の context 予算超過の整理。起票は所有者の承認後で、本記録では起票しない
- `Closes`／`Refs`: 結論が止める条件に当たるので PR は `Refs #5239`（`Closes` にすると後続の実装 issue が開く）
