# C3（バイト入力の小型 CNN）学習 1 step の時間内訳（Mac 実機・CPU と Metal）

イシュー #4701（親 #4700）。fandhe-ai 0.16.0 で C3 を学習すると MLX より遅い（学習全体で CPU 約 13 倍・Metal 約 29 倍。fandhe-edge-model#837 の報告）。
どこに時間があるかを測り、直す所を決める。事前登録規則は `docs/perf/logs/train-c3-breakdown-4701/RULE.txt`（計測前にコミット済み）。

## 1. 結論（要約）

- 測定条件（M4・系列長 T=256）の 1 step は CPU 約 438 ms、Metal 約 297 ms。Metal は CPU の約 0.68 倍で、GPU を使っても半分以下にならない。
- **conv1d が step の大半**を占める。順伝播＋逆伝播で CPU 約 83%、Metal 約 75%（§4.1）。逆伝播だけで CPU 約 56%、Metal 約 48%。
- Metal の主因は **GPU の計算ではなくホスト側の `Tensor::contiguous`（配列の並べ直しとコピー）である可能性が高い（推定）**。`sample` のメインスレッド標本の約 50% がここにあり、`gemm_batched` の入力正規化（`normalize_batched_operand`）から呼ばれるとみているが、この割合と呼び出し元の帰属は保存データから再確認できず、確定した結論ではない（§5 の注記）。
- CPU の主因は GEMM 自体（busy 標本の約 33%）、`contiguous`（約 15%）、im2col/col2im（約 13%）、小さな要素演算とメモリ確保（§5.1）。
- 葉の登録・既存の勾配の取得・ホスト側の AdamW 更新の区間は、この形（`compat::Sequential` を使わない手書きループ）では合わせて 0.1% 未満。ただし重みの GPU への転送と勾配の GPU からの読み戻しは別の区間に含まれ、**転送全体の寄与は分離できていない**（§4.3）。
- Metal の `max`（時間軸の縮約）の順伝播が約 10%（§4.1）。

## 2. 環境と手順

| 項目 | 値 |
| --- | --- |
| 機体 | Mac mini `<metal-node>`（Apple M4）。元の報告は Apple M5。**機体が違うため絶対値は直接比べず、構成比と順位を結論に使う** |
| OS | macOS 27.0.1（26A434） |
| 版 | fandhe-ai 0.16.0 の main（計測バイナリ: コミット `91612c063`。ランナーは SIGPIPE の修正後 `18d910227` で実行。バイナリは同一） |
| 測定器 | `crates/facade/examples/c3_train_breakdown.rs`（公開 API のみ・合成データ・本番コードに計時を足さない） |
| ランナー | `scripts/bench/framework-compare/run_breakdown_train_c3_4701.sh` |
| 一次データ | `docs/perf/logs/train-c3-breakdown-4701/raw/`（JSONL・env_info・負荷ゲート・熱状態）、`sample_top_{cpu,metal}.txt`（全スレッド合算のトップシンボル一覧のみ。§5 の注記） |

- 構成: Embedding(257×64) → Conv1d 幅 3/5/7（64→128・padding k/2）→ ReLU＋詰め物マスク → 時間軸 max → concat(384) → Dropout 0.3 → Linear(384→9) → cross_entropy。AdamW（lr 1e-3・weight_decay 1e-4）・batch 64。
- 系列長 T: 試走で CPU の step が 0.35 秒に最も近い T を選ぶ規則（RULE 2）。結果は `T=64: 159 ms・128: 257 ms・256: 428 ms・512: 780 ms` で **T=256** を主行にした。元の学習データの実際の系列長は不明（推定）。
- 5 round（各 warmup 10・計測 60 step）。CPU と Metal は別プロセスで round ごとに順序を入れ替えた。負荷ゲート load1 < 3.0 は全 round で通過（`raw/load_gate.log`）。熱警告なし（`raw/side_conditions.log`）。
- hard 条件: 全 run で loss 有限・padding 行ゼロ。CPU と Metal の最初の step の loss は `2.2082286` で一致（RULE 5 を満たす）。Metal tape の構築に成功。
- 外部の影響: 計測中の他ジョブの GPU 使用は `ps` 上確認できず（`raw/side_conditions.log` 上位は常駐サービスのみ）。
- 層の意味: 層 0 は計時の区切りなし（正）、層 A は区間ごとに結果をホストへ読み出して同期、層 B は op 単体の順伝播／逆伝播、層 C は `/usr/bin/sample` のスタック標本。

## 3. 1 step の時間（層 0・T=256）

| 機体 | 5 round の中央値の中央値 | min–max |
| --- | --- | --- |
| CPU | 438.5 ms | 435.3–441.9 ms |
| Metal | 296.7 ms | 295.0–297.1 ms |

round 間のばらつきは 2% 未満。層 A の区間の和は層 0 と 1% 以内で一致し（CPU 438.8 ms・Metal 296.9 ms の中央値）、観測負荷は RULE 6 の 30% に遠く及ばない。層 A の割合を主根拠に使える。

## 4. 区間別の内訳

### 4.1 層 A（区間・5 round 中央値。分母は層 0）

| 区間 | CPU ms | CPU % | Metal ms | Metal % |
| --- | --- | --- | --- | --- |
| backward（全体） | 281.4 | 64.2 | 179.4 | 60.5 |
| 順伝播 conv1d（k=3/5/7 の合計） | 119.2 | 27.2 | 79.9 | 26.9 |
| 順伝播 relu＋マスク＋max（3 本） | 22.0 | 5.0 | 31.2 | 10.5 |
| 順伝播 embedding | 15.3 | 3.5 | 4.3 | 1.4 |
| 順伝播 linear / dropout / cat / loss | 0.3 | 0.1 | 1.9 | 0.6 |
| AdamW 更新 | 0.2 | 0.0 | 0.2 | 0.1 |
| データ準備・tape 作成・葉登録・勾配読み出し | 0.0 | 0.0 | 0.1 | 0.0 |

（`raw/r*_{cpu,metal}_a.jsonl` の `sections_us_median` の round 中央値。padding 行のゼロ戻しは計時の外で 0.0 ms）

### 4.2 層 B（op 単体の順伝播／逆伝播、ms・30 回中央値の round 中央値）

| op | CPU 順 | CPU 逆 | Metal 順 | Metal 逆 |
| --- | --- | --- | --- | --- |
| conv1d k=3 | 26.6 | 56.8 | 18.7 | 32.4 |
| conv1d k=5 | 37.2 | 80.6 | 24.2 | 46.4 |
| conv1d k=7 | 47.9 | 105.8 | 29.5 | 62.8 |
| embedding | 15.5 | 25.2 | 4.2 | 22.5 |
| relu＋マスク＋max（1 本） | 7.9 | 3.4 | 10.1 | 3.8 |
| linear | 0.0 | 0.1 | 0.4 | 0.4 |

層 B の逆伝播の和（CPU 272 ms・Metal 168 ms）は層 A の backward（281・179 ms）と 5% 以内で整合する。conv1d の逆伝播は CPU 243 ms（step の 55.5%）・Metal 142 ms（47.7%）。embedding の逆伝播は CPU 5.7%・Metal 7.6%（閾値の 10% 未満）。

### 4.3 重みの往復について（転送全体の寄与は未分離）

- 手書きループでは重みを毎 step ホストの `Tensor` から `tape.var` で登録し、勾配を `Gradients::get` でホストへ読み、AdamW もホストで更新する。このうち層 A で分離して測れたのは、葉の登録・既存の勾配の取得（`Gradients::get` はホストに既にある `Tensor` の参照を返すだけで、GPU からの読み戻し時間を含まない）・ホスト側の AdamW 更新の区間で、合わせて 0.1% 未満（CPU・Metal とも）。
- ただし葉の登録は遅延されるため、GPU への実際の転送は最初に使う演算（conv1d・embedding）の順伝播に含まれて見える。区間「葉登録」の 0.0 ms は転送の不在を意味しない。勾配の GPU からの読み戻しも、各演算の `download` に含まれ別区間にはなっていない。転送だけを切り出した計測はしていないため、転送全体の寄与の大きさ・上限は未分離である。
- 重みを GPU に置いたまま学習する形は #4702（決定済み・クローズ済み）の担当で、この実測が渡せるのは「葉登録・既存勾配の取得・ホスト更新の区間は 0.1% 未満」までで、重みの往復（転送）全体が支配項でないとは結論していない。

## 5. 層 C（`sample`・T=256・約 15 秒・層 0 の実行中）

`sample` は全スレッドを数える。保存した `sample_top_{cpu,metal}.txt` は全スレッド合算のトップシンボル一覧で、スレッド別のコールツリーは含まない。そのため以下の「メインスレッド 10,396 標本」「呼び出し元別の標本数」「約 50%」「busy 標本 14,694」と各割合は、取得時の `sample` 出力から手で集計した値で、保存データだけでは再確認できない（取得コマンドの記録も残していない）。このため §5.1・§5.2 の割合と原因帰属は**確認済みの結論ではなく推定**として読む。確定させるには、匿名化したスレッド別コールツリー・取得コマンド・待機標本の除外規則・集計手順を保存して測り直す必要がある（この PR では Mac 実機を使えないため未実施）。CPU は rayon の待機スレッドが多いため、待機系のシンボル（`__psynch_cvwait` 等）を除いた「busy 標本」で割合を出した（CPU 時間の割合であり、壁時計の割合ではない）。

### 5.1 CPU（busy 標本 14,694）

| シンボル群 | 割合 |
| --- | --- |
| GEMM（`gemm_blis` microkernel・pack_a/b・SME） | 33.1% |
| `Tensor::contiguous`（並べ直し） | 15.3% |
| im2col / col2im | 13.0% |
| memmove / bzero / memset | 9.1% |
| 要素演算（`binary_elementwise`・融合の `eval_one`） | 9.5% |
| メモリ確保（madvise・malloc・free） | 6.8% |
| `Tensor::get`（要素単位の取得） | 5.7% |

### 5.2 Metal

（以下の数値は取得時の手集計で、保存データから再確認できない推定値。）メインスレッドは 10,396 標本。トップ・オブ・スタックでは `Tensor::contiguous`（3 経路）が 5,185 標本で **メインスレッドの約 50%**。呼び出し元は次のとおり。

- conv1d 逆伝播（`grad::vjp` → `gemm_batched` → `normalize_batched_operand` → `Tensor::contiguous`）: 1,535 と 720 標本。
- 逆伝播の autodiff 側の `contiguous`: 651 標本。順伝播 conv の `gemm_batched`: 328 標本ほか。
- `scatter`（embedding 逆伝播）で `waitUntilCompleted` を待つ時間が 864 標本（約 8%）。
- `gemm_batched` の `download` 内の GPU 完了待ち（`waitUntilCompleted`）は 506＋494 標本。
- Var::max の `materialize_fallible` が 3 本で約 850 標本（約 8%）。

busy な host CPU 標本 7,866 のうち、`contiguous` が 66.8%・memmove が 15.5%・IOKit のコマンド発行が 13.1%。**GPU の計算を待つ時間よりも、ホスト側の並べ直しとコピーが支配的とみられる（推定）**。issue 本文の推定（並べ直しとコピーが目立つ）と方向は一致するが、上記の理由で裏付けは限定的であり、確定には測り直しが要る。

## 6. 規則の適用結果（RULE 7・起票閾値 10%）

step の 10% 以上を占めるもの。

| 区間 | CPU | Metal | 直す所（issue） |
| --- | --- | --- | --- |
| conv1d の逆伝播 | 55.5% | 47.7% | Metal: gemm 入力のホスト側 `contiguous` の削減。CPU: im2col＋GEMM の見直し |
| conv1d の順伝播 | 27.2% | 26.9% | 同上 |
| max（時間軸）の順伝播 | 5.0% | 10.5% | Metal のみ閾値超え。`materialize_fallible` 経路 |

仮説との対応: (a) 的中（並べ直しと im2col/col2im が大きい）。(b) の「重みの往復が大きい」は、分離できた区間（葉登録・既存勾配の取得）では外れだが転送全体は未分離。op ごとの待ちは embedding の `scatter` で約 8%。(c) の AdamW・既存勾配の取得は**外れ**（0.1% 未満）。

## 7. 限界

- 機体が M4（元は M5）で、系列長は推定。構成比と順位が結論で、絶対値は元の報告と一致しない。
- MLX 側は再計測していない（issue の表から換算した CPU 約 28 ms・GPU 約 7 ms／step との差は M4 では確認できていない）。MLX 側の内訳は未取得。
- 合成データ。実データの系列長分布で変わりうる。xctrace（Metal System Trace）による GPU 時間の分離は未実施。
- 層 C の割合は、スレッド別の生データを保存していないため再確認できない。また 1 回（約 15 秒）の標本で、round 間のばらつきは未評価。

## 8. 起票した issue（親 #4700 の sub-issue）

| issue | 内容 | 根拠 |
| --- | --- | --- |
| #4824 | Metal: conv1d の GEMM 前後のホスト側 `contiguous` を減らす | §4.1・§5.2 |
| #4825 | CPU: conv1d の im2col・並べ直し・確保を減らす | §4.1・§5.1 |
| #4826 | Metal: 時間軸 max の順伝播のホスト往復・待ちを減らす | §4.1・§5.2 |

葉登録・既存勾配の取得・ホスト AdamW 更新（§4.3）は 0.1% 未満で独立の issue にしない。転送全体の寄与は未分離。MLX 側の内訳・xctrace による GPU 時間の分離は未取得（起票していない）。
