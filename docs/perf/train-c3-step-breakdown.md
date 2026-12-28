# C3（バイト入力の小型 CNN）学習 1 step の時間内訳（Mac 実機・CPU と Metal）

イシュー #4701（親 #4700）。fandhe-ai 0.16.0 で C3 を学習すると MLX より遅い（学習全体で CPU 約 13 倍・Metal 約 29 倍。fandhe-edge-model#837 の報告）。
どこに時間があるかを測り、直す所を決める。事前登録規則は `docs/perf/logs/train-c3-breakdown-4701/RULE.txt`（計測前にコミット済み）。

## 1. 結論（要約）

- 測定条件（M4・系列長 T=256）の 1 step は CPU 約 438 ms、Metal 約 297 ms。Metal は CPU の約 0.68 倍で、GPU を使っても半分以下にならない。
- **conv1d が step の大半**を占める。順伝播＋逆伝播で CPU 約 83%、Metal 約 75%（§4.1）。逆伝播だけで CPU 約 56%、Metal 約 48%。
- Metal の主因は **GPU の計算ではなくホスト側の `Tensor::contiguous`（配列の並べ直しとコピー）**。`sample` のメインスレッド標本の約 50%（元の記録。取り直し〈#4833・3 回〉では 49.6%〈49.1–50.8%〉）がここにあり、最大の呼び出し元は conv1d 逆伝播の `gemm_batched` の入力正規化（`normalize_batched_operand`。メインスレッドの 21.6%）だった（§5.3）。
- CPU の主因は GEMM 自体（busy 標本の約 33%）、`contiguous`（約 15%）、im2col/col2im（約 13%）、小さな要素演算とメモリ確保（§5.1）。
- 逆伝播の差 R を分解する計測器を足した（§20）。実機の内訳は未測定。
- 葉の登録・既存の勾配の取得・ホスト側の AdamW 更新の区間は、この形（`compat::Sequential` を使わない手書きループ）では合わせて 0.1% 未満。ただし重みの GPU への転送と勾配の GPU からの読み戻しは別の区間に含まれ、**転送全体の寄与は分離できていない**（§4.3）。
- Metal の `max`（時間軸の縮約）の順伝播が約 10%（§4.1）。
- 改善後（#4824〜#4826 の後・`da974e005`・T=256）の 1 step は CPU 235.8 ms（改善前の 0.54 倍）、Metal 171.1 ms（0.58 倍）。Metal のメインスレッドの `contiguous` は 18.0% に下がり、GPU の完了待ちが 52.8% で最大になった（§9）。
- embedding 逆伝播の改善後（#4841・#4842・`821b9ef5`・T=256）の 1 step は CPU 217.5 ms（§9 の 0.92 倍）、Metal 155.1 ms（0.91 倍）。embedding 逆伝播は CPU 25.3→0.3 ms、Metal 22.5→4.4 ms で、step の 10% を下回った（§10）。
- conv の逆伝播の改善後（#4854〜#4860・`dfc8c0263`・T=256）の 1 step は CPU 174.7 ms（§10 の 0.80 倍）、Metal 133.3 ms（0.86 倍）。conv1d の逆伝播（層 B の和）は CPU 92.2→51.4 ms、Metal 72.7→58.1 ms で、Metal のメインスレッドの完了待ち（64.7%）が最大になった（§14）。
- conv1d の CPU 順伝播と Metal 逆伝播の改善後（#4867〜#4873・`c3f60764f`・T=256）の 1 step は CPU 77.6 ms（同日の測り直し 171.1 ms の 0.45 倍）、Metal 132.7 ms（132.8 ms と同値）。CPU の conv1d 順伝播は 59.1→11.7 ms。Metal は step・conv1d 順伝播・逆伝播とも変化がなく、メインスレッドの完了待ち 64.8%（conv 逆伝播の `download_many` 38.5%）も §14 と同じ（§15）。
- ツリー #4887 の改善後（#4890・#4892〜#4898・`24328472d`・T=256）の 1 step は CPU 60.9 ms（同日の測り直し 77.4 ms の 0.79 倍）、Metal 92.3 ms（132.0 ms の 0.70 倍）。CPU は embedding 順伝播が 15.9→2.3 ms、Metal は conv1d 逆伝播が 58.0→20.0 ms（conv の `download_many` の待ちは 38.5%→17.2%）で、Metal は順伝播 conv1d（36.2 ms・39.3%）が最大の区間になった。#4894（順伝播の常駐結線）は Metal で通っていない（§18）。
- ツリー #4962 Phase 1 の改善後（#4975・#4977〜#4980・`61841b509`・T=135）の層 0 の step は、CPU add 33.4→27.7 ms・fill 46.9→31.7 ms、Metal add 39.6→31.6 ms・fill 53.5→35.4 ms（同日の基準 `v0.17.1`＋#4976 の example に対する比 0.66〜0.83）。判定は #4963・#4964・#4965・#4967 が達成、#4966（Max の VJP が基準の 1/2 以下）は比 0.77 で未達（§22）。
- GPU の空き時間（§23.1）の原因を cb ごとに切り分け（#4987〜#4991）、減らす候補 A〜H の見込み（推定）と影響を並べた（§24・#4992）。空きのうち待ち中の分は add 5.45・fill 7.58 ms、ホスト処理中の分は add 9.34・fill 13.67 ms で、候補の効き方が分かれる。採否は所有者判断で、実装の issue は起票していない。

## 2. 環境と手順

| 項目 | 値 |
| --- | --- |
| 機体 | Mac mini `<metal-node>`（Apple M4）。元の報告は Apple M5。**機体が違うため絶対値は直接比べず、構成比と順位を結論に使う** |
| OS | macOS 27.0.1（26A434） |
| 版 | fandhe-ai 0.16.0 の main（計測バイナリ: コミット `91612c063`。ランナーは SIGPIPE の修正後 `18d910227` で実行。バイナリは同一） |
| 測定器 | `crates/facade/examples/c3_train_breakdown.rs`（公開 API のみ・合成データ・本番コードに計時を足さない） |
| ランナー | `scripts/bench/framework-compare/run_breakdown_train_c3_4701.sh` |
| 一次データ | `docs/perf/logs/train-c3-breakdown-4701/raw/`（JSONL・env_info・負荷ゲート・熱状態）、`sample_top_{cpu,metal}.txt`（全スレッド合算のトップシンボル一覧のみ）。取り直した層 C の根拠データ・取得と集計の手順は `sample/`（#4833。§5.3） |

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

`sample` は全スレッドを数える。CPU は rayon の待機スレッドが多いため、待機系のシンボル（`__psynch_cvwait` 等）を除いた「busy 標本」で割合を出した（CPU 時間の割合であり、壁時計の割合ではない）。

保存データとの対応（#4833 で再確認）:

- **保存データから再現できる値**: §5.1 の busy 標本 14,694 と各割合、§5.2 の busy な host CPU 標本 7,866 とその内訳（66.8%・13.1%）、`contiguous`（f32 の 3 経路）5,185 標本。保存済みの `sample_top_{cpu,metal}.txt`（全スレッド合算の表）に、明文化した待機標本の除外規則を当てると完全に一致する（`sample/legacy_check.txt`。規則と集計は `scripts/bench/framework-compare/aggregate_sample_c3_4833.py`）。除外規則は記録の値から逆算して組み、完全一致で確かめてから計測前に固定した。
- **保存データから再現できない値**: メインスレッド 10,396 標本、メインスレッドに対する「約 50%」、§5.2 の呼び出し元別の標本数。取得時の出力から手で数えた値で、スレッド別のコールツリーも取得コマンドも残っていない。これらは同じ条件で取り直した標本（§5.3）の構成比と順位で確かめた。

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

（メインスレッドの標本数・割合・呼び出し元別の標本数は取得時の手集計で、保存データからは再現できない。取り直しとの比較は §5.3。）メインスレッドは 10,396 標本。トップ・オブ・スタックでは `Tensor::contiguous`（3 経路）が 5,185 標本で **メインスレッドの約 50%**。呼び出し元は次のとおり。

- conv1d 逆伝播（`grad::vjp` → `gemm_batched` → `normalize_batched_operand` → `Tensor::contiguous`）: 1,535 と 720 標本。
- 逆伝播の autodiff 側の `contiguous`: 651 標本。順伝播 conv の `gemm_batched`: 328 標本ほか。
- `scatter`（embedding 逆伝播）で `waitUntilCompleted` を待つ時間が 864 標本（約 8%）。
- `gemm_batched` の `download` 内の GPU 完了待ち（`waitUntilCompleted`）は 506＋494 標本。
- Var::max の `materialize_fallible` が 3 本で約 850 標本（約 8%）。

busy な host CPU 標本 7,866 のうち、`contiguous` が 66.8%・memmove が 15.5%（memmove のみ。bzero・memset を含めると 15.9%）・IOKit のコマンド発行が 13.1%（この 3 つは保存データから再現できる）。**GPU の計算を待つ時間よりも、ホスト側の並べ直しとコピーが支配的**。取り直した標本（§5.3）でも同じ結論になった。

### 5.3 取り直し（#4833・改善前 `50d1edef`・3 回）

- 取得: `scripts/bench/framework-compare/sample_train_c3_4833.sh`。層 0（T=256・warmup 10）の学習を起動し、10 秒後に `sample <pid> 15 -file <tmp>`（1 ms 間隔・全スレッド）。窓は step 中央値からの推定で CPU が step 13–48、Metal が 31–82（いずれも warmup 後）。匿名化してから保存する。
- 集計: `scripts/bench/framework-compare/aggregate_sample_c3_4833.py`（待機標本の除外規則とシンボル群の分類は計測前にコミットして固定。手順は `sample/PROCEDURE.txt`。表の出力・memmove の呼び出し元・`gemm_batched` 経由の判定は計測後に足した）。パーサはコールツリーの葉の合計を `sample` 自身の表と突き合わせ、全 12 本で不一致 0。
- データ: `sample/sample_<before|after>_<cpu|metal>_<回>.txt.gz`（匿名化したスレッド別コールツリー）・`.meta`（取得コマンドと窓）・`aggregate_table.md`・`aggregate_report.txt`。
- 値は 3 回の中央値（min–max）。標本数は毎回変わるため、比べるのは構成比と順位。

CPU（busy 標本。元 14,694、取り直し 15,334（15,046–15,621））:

| シンボル群 | 元の記録 | 取り直し |
| --- | --- | --- |
| GEMM | 33.1% | 32.6%（31.9–33.1） |
| `contiguous` | 15.3% | 14.4%（14.1–14.8） |
| im2col / col2im | 13.0% | 12.5%（12.4–13.0） |
| 要素演算 | 9.5% | 9.6%（9.5–9.9） |
| memmove / bzero / memset | 9.1% | 9.0%（9.0–9.3） |
| メモリ確保 | 6.8% | 7.3%（7.3–7.7） |
| `Tensor::get` | 5.7% | 5.3%（5.1–5.4） |

Metal（割合の分母はメインスレッドの全標本。busy host CPU の行だけは busy 標本）:

| 項目 | 元の記録 | 取り直し |
| --- | --- | --- |
| メインスレッドの標本 | 10,396 | 10,492（10,486–10,513） |
| `contiguous`（葉） | 約 50%（5,185） | 49.6%（49.1–50.8） |
| ├ 逆伝播 `gemm_batched` → `normalize_batched_operand` | 21.7%（1,535＋720） | 21.6%（21.4–21.7） |
| ├ 順伝播の broadcast 加算（`MetalBackendOps::add`） | 記載なし（「ほか」） | 11.0%（10.2–11.7） |
| ├ 逆伝播の autodiff 側（`grad::vjp`） | 6.3%（651） | 7.1%（7.1–7.1） |
| ├ 順伝播 `gemm_batched` → `normalize_batched_operand` | 3.2%（328） | 7.0%（7.0–7.1） |
| `gemm_batched` の `download` の完了待ち | 9.6%（506＋494） | 13.5%（13.4–13.5） |
| `scatter` の完了待ち | 8.3%（864） | 8.3%（8.2–8.4） |
| `Var::max` の `materialize_fallible` | 約 8%（約 850） | 8.2%（8.1–8.2） |
| busy host CPU（`contiguous`／memmove／IOKit） | 7,866：66.8%／15.5%／13.1% | 7,589：69.1%（67.8–70.1）／16.7%（15.7–18.3）／7.7%（7.4–7.8） |

- **主因の帰属は保たれた**。Metal はメインスレッドの約半分が `contiguous` で、最大の呼び出し元は conv1d 逆伝播の `gemm_batched` の入力正規化。CPU の順位（GEMM＞`contiguous`＞im2col/col2im＞要素演算・memmove＞確保＞`get`）も同じ。
- 元の記録と違う所: 順伝播 `gemm_batched` の正規化（3.2%→7.0%）と `download` の完了待ち（9.6%→13.5%）は取り直しの方が大きい。どちらも手集計の値で、数えた範囲の違いか標本の違いかは区別できない。IOKit（13.1%→7.7%）は元の値が保存データから同じ規則で再現でき、取り直し 3 回の幅（7.4–7.8%）の外にあるため、標本の違いによる実際の差である。原因は特定していない。順位（3 位）は変わらない。
- 順伝播の broadcast 加算（bias・マスクの加算）の `contiguous` は元の記録では名指しされていない。元の表の backend_metal 側の `contiguous` 1,201 標本に当たる（取り直しでは同じ記号が全量この経路だった）。#4829 がこの経路を GPU 側の broadcast に置き換えた（§9.3）。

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
- 層 C は 1 回 15 秒の標本。取り直し（§5.3・§9.3）では 3 回の幅が割合で 2 ポイント以内だった。`sample` は CPU 時間ではなく標本の数なので、GPU の実行時間は分離できない。
- §10 は round の前後にも ps ゲートを通した（round 間に 30 秒の待ちが入る）。CPU の step は round 間の幅が 6.7% で §9 より大きい。M4 Max は測っていない。

## 8. 起票した issue（親 #4700 の sub-issue）

| issue | 内容 | 根拠 |
| --- | --- | --- |
| #4824 | Metal: conv1d の GEMM 前後のホスト側 `contiguous` を減らす | §4.1・§5.2 |
| #4825 | CPU: conv1d の im2col・並べ直し・確保を減らす | §4.1・§5.1 |
| #4826 | Metal: 時間軸 max の順伝播のホスト往復・待ちを減らす | §4.1・§5.2 |

葉登録・既存勾配の取得・ホスト AdamW 更新（§4.3）は 0.1% 未満で独立の issue にしない。転送全体の寄与は未分離。MLX 側の内訳・xctrace による GPU 時間の分離は未取得（起票していない）。

## 9. 改善後の内訳（#4824・#4825・#4826 の効果測定・#4833）

- 改善後: `origin/main` の `da974e005`（#4829・#4830・#4831 を含む）。改善前: `50d1edef`（crates は計測バイナリ `91612c063` と同一）。同じ日・同じ機体で、ランナーを改善前→改善後の順にそのまま実行した（`before-50d1edef/`・`after-da974e00/`）。
- 改善後は RULE 2 が T=512 を選んだ（CPU の T=256 が 232 ms に下がり、350 ms から離れたため）。改善前と同じ T で比べるため、系列長の選定だけを省いた `scripts/bench/framework-compare/run_breakdown_train_c3_fixed_t_4833.sh` で T=256 も同じ手順（5 round・warmup 10・計測 60）で測った（`after-da974e00-T256/`）。**比較の主行は T=256、T=512 は参考**。
- hard 条件: 全 run で loss 有限・padding 行ゼロ。T=256 の最初の step の loss は改善前・改善後・CPU・Metal とも `2.2082286`、層 0 の最後の step の loss も全 round で `2.2040832` で一致（Metal と CPU の最終損失の一致は保たれている）。
- 改善前の取り直しは元の記録と 1% 以内で一致した（下表）。集計は `scripts/bench/framework-compare/summarize_breakdown_c3_4833.py`。
- 他ジョブの確認: ランナーの各実行と `sample` の各取得の前後に ps ゲート（30 秒窓の CPU 時間の平均）を通した（`sample/gate.log`・30 回すべて通過）。他ユーザーの常駐プロセス（Docker Desktop・仮想マシン等）は窓の平均で各 1% 未満。round ごとの確認はランナー自身の瞬間値の記録（`*/side_conditions.log`）だけで、1 回だけ Docker Desktop の backend が瞬間 9.6% だった。round 間の幅は 1.5% 以内。

### 9.1 step 時間（層 0・T=256・5 round の中央値の中央値、ms）

| 機体 | 改善前（元の記録 `raw/`） | 改善前（取り直し） | 改善後 | 改善後／改善前（取り直し） |
| --- | --- | --- | --- | --- |
| CPU | 438.5（435.3–441.9） | 439.1（434.2–440.3） | 235.8（234.4–237.7） | 0.54 |
| Metal | 296.7（295.0–297.1） | 295.3（293.8–296.3） | 171.1（170.2–171.8） | 0.58 |

参考（RULE 2 の選んだ T=512・改善後）: CPU 448.6 ms・Metal 332.4 ms。改善後も Metal は CPU の 0.73 倍で、半分以下にはならない。

### 9.2 区間（層 A・ms と層 0 に対する割合。改善前は取り直し）

| 区間 | CPU 前 | CPU 後 | Metal 前 | Metal 後 |
| --- | --- | --- | --- | --- |
| backward（全体） | 281.8（64.2%） | 132.5（56.2%） | 178.9（60.6%） | 112.1（65.5%） |
| 順伝播 conv1d（3 本） | 119.1（27.1%） | 65.6（27.8%） | 79.5（26.9%） | 39.8（23.3%） |
| 順伝播 relu＋マスク＋max（3 本） | 21.8（5.0%） | 22.2（9.4%） | 31.0（10.5%） | 14.1（8.2%） |
| 順伝播 embedding | 15.2（3.5%） | 15.5（6.6%） | 4.3（1.5%） | 4.4（2.6%） |
| 順伝播 linear / dropout / cat / loss | 0.2（0.0%） | 0.2（0.1%） | 1.9（0.6%） | 0.8（0.5%） |
| AdamW・データ準備・tape・葉登録・勾配読み出し | 0.2（0.1%） | 0.2（0.1%） | 0.3（0.1%） | 0.3（0.1%） |

層 B（op 単体）の conv1d 逆伝播の和: CPU 242.2→92.2 ms（step の 55.2%→39.1%）、Metal 141.5→73.1 ms（47.9%→42.7%）。

- #4825（CPU）: conv1d の順伝播＋逆伝播は step の 82.3%→66.9%（層 A の順伝播＋層 B の逆伝播）。順伝播 119.1→65.6 ms、逆伝播 242.2→92.2 ms。
- #4824（Metal）: conv1d の逆伝播は 47.9%→42.7%（141.5→73.1 ms）。順伝播も 79.5→39.8 ms。
- #4826（Metal）: relu＋マスク＋max の順伝播は 10.5%→8.2%（31.0→14.1 ms）。
- 改善後に step の 10% を超えるのは conv1d に加え、embedding の逆伝播（層 B。CPU 25.3 ms＝10.7%、Metal 22.5 ms＝13.2%。改善前と同じ時間で、割合だけが上がった）。CPU の relu＋マスク＋max の順伝播は 9.4%。

### 9.3 層 C（`sample`・改善前と同じ方法・3 回の中央値（min–max））

取得は §5.3 と同じスクリプト・同じ条件（T=256・起動 10 秒後から 15 秒）。改善後の窓は推定で CPU が step 19–84、Metal が 51–140。

CPU（busy 標本に対する割合）:

| シンボル群 | 改善前 | 改善後 |
| --- | --- | --- |
| GEMM | 32.6%（31.9–33.1） | 43.9%（43.9–44.2） |
| `contiguous` | 14.4%（14.1–14.8） | 5.5%（5.5–5.6） |
| im2col / col2im | 12.5%（12.4–13.0） | 6.1%（6.1–6.3） |
| 要素演算 | 9.6%（9.5–9.9） | 12.9%（12.8–13.4） |
| memmove / bzero / memset | 9.0%（9.0–9.3） | 11.3%（11.2–11.6） |
| メモリ確保 | 7.3%（7.3–7.7） | 8.3%（8.3–8.4） |
| `Tensor::get` | 5.3%（5.1–5.4） | 0.0% |

CPU は `contiguous`・im2col/col2im・`get` が減り、GEMM が busy の約 44% で最大になった。メインスレッドの `contiguous` は 25.9%→13.6% で、残りは逆伝播の autodiff 側（`grad::vjp`）と `Var::conv1d` の入力の並べ直し。その他では `axis_reduce`（max）が busy の約 4%。

Metal（メインスレッドに対する割合。括弧内の ms は割合×層 0 の step 時間による推定）:

| 項目 | 改善前 | 改善後 |
| --- | --- | --- |
| `contiguous`（葉） | 49.6%（約 146 ms） | 18.0%（約 31 ms） |
| ├ `gemm_batched` 経由（順・逆） | 28.6% | 0.0% |
| ├ 順伝播の broadcast 加算 | 11.0% | 0.0% |
| ├ 逆伝播の autodiff 側（`grad::vjp`） | 7.1% | 12.2% |
| memmove / bzero / memset | 12.5% | 22.1% |
| GPU の完了待ち（`waitUntilCompleted`） | 33.5%（約 99 ms） | 52.8%（約 90 ms） |
| ├ `gemm_batched` の `download` | 13.5%（約 40 ms） | 21.7%（約 37 ms） |
| ├ `scatter`（embedding 逆伝播） | 8.3%（約 25 ms） | 12.9%（約 22 ms） |
| `Var::max` の `materialize_fallible` | 8.2% | 6.2% |

- `gemm_batched` 経由と broadcast 加算の `contiguous` は消えた（#4830・#4829）。残る `contiguous` は逆伝播の autodiff 側と `Var::conv1d`・`embedding` の入力。
- memmove の割合は増えたが、主に `gemm_batched` の入力を view のまま GPU へ上げる `upload_view` のコピー（メインスレッドの約 6%）。割合×step で見た量は改善前と同程度。
- 改善後の Metal のメインスレッドは半分以上が GPU の完了待ちで、待ち時間（ms 推定）は改善前とほぼ同じ。ホスト側の並べ直しが減った分だけ step が縮んだ。残る大きい待ちは GEMM の結果の読み戻しと embedding 逆伝播の `scatter`。

## 10. embedding 逆伝播の改善後の内訳（#4837・#4838 の効果測定・#4839）

- 改善後: `origin/main` の `821b9ef5`（#4841 の CPU 専用経路・#4842 の Metal CSR カーネルを含む）。比較の相手は §9 の改善後（`da974e005`）。同じ機体（Mac mini・Apple M4・macOS 27.0.1）・系列長 T=256・手順（5 round・warmup 10・計測 60）。生データ・手順の差分は `docs/perf/logs/train-c3-breakdown-4701/emb-bwd-4839/`（`PROCEDURE.txt`・`after-821b9ef5-T256/`・`recheck-da974e00-T256/`・`sample/`・`tests/`）。
- Metal の実機テスト（`embedding_backward_csr_parity`・`--ignored`）は 4 件とも pass。参考の CPU 計測器 `embedding_backward_cpu_path_perf` は旧経路 24.29 ms・新経路 0.30 ms（V=257・D=64・N=16384）。
- hard 条件: 全 run で loss 有限・padding 行ゼロ。最初の step の loss は `2.2082286`、層 0 の最後の step の loss は `2.2040832` で、§9 と CPU・Metal・改善前後すべて一致。
- 確認の測り直し: 同じ日に `da974e005` を同じランナーで測った（`recheck-da974e00-T256/`）。§9 の記録値と 1% 以内（CPU 233.6 vs 235.8 ms、Metal 169.5 vs 171.1 ms）で一致したため、**比較の主行は §9 の記録値**とする。
- 他ジョブの確認: 各 round の前後（ランナーに足した `C3_ROUND_GATE=1`。既定 OFF）・各ランナー実行の前後・`sample` の各取得の前後・テストの前後に ps ゲートを通し、すべて通過した（round ゲート 10 回×2・外側 4 回・`sample` 12 回・テスト 2 回）。Spotlight（`mds_stores`・`mdworker_shared`）は計測前のゲートで %CPU 上位に現れなかった（展開先は `.noindex`）。ランナーの load1 ゲートも待ち 0 秒で通過。

### 10.1 step 時間（層 0・T=256・5 round の中央値の中央値、ms）

| 機体 | §9 の記録値（`da974e005`） | 同日の測り直し（`da974e005`） | 改善後（`821b9ef5`） | 改善後／§9 の記録値 |
| --- | --- | --- | --- | --- |
| CPU | 235.8（234.4–237.7） | 233.6（231.5–235.2） | 217.5（206.5–220.4） | 0.92 |
| Metal | 171.1（170.2–171.8） | 169.5（168.5–170.3） | 155.1（154.3–156.0） | 0.91 |

CPU の round 中央値は 206.5・210.5・217.5・217.7・220.4 ms で、§9 や測り直し（幅 1.5% 以内）より散らばる（幅 6.7%）。原因は調べていない。§9 との差は幅より大きい。

### 10.2 embedding の逆伝播（層 B・30 回中央値の round 中央値。割合は層 0 の step に対する）

| 項目 | CPU §9 | CPU 改善後 | Metal §9 | Metal 改善後 |
| --- | --- | --- | --- | --- |
| embedding 逆伝播（ms） | 25.3 | 0.3 | 22.5 | 4.4 |
| 層 0 に対する割合 | 10.7% | 0.1% | 13.2% | 2.8% |
| 同日の測り直し（ms） | 25.3 | — | 22.4 | — |
| embedding 順伝播（ms） | 15.5 | 15.3 | 4.4 | 4.3 |
| backward 全体（層 A・ms） | 132.5 | 110.9 | 112.1 | 93.0 |
| backward 全体の割合 | 56.2% | 51.0% | 65.5% | 59.9% |

- CPU の 0.3 ms は参考の計測器の新経路 0.30 ms と一致。step は 235.8→217.5 ms（−18.3 ms）で、backward 全体は −21.6 ms。
- Metal の 4.4 ms は旧 22.5 ms の約 0.2 倍。step は 171.1→155.1 ms（−16.0 ms）で、backward 全体は −19.1 ms。

### 10.3 層 C（`sample`・§9.3 と同じ方法・3 回）

取得の steps は ceil(32 s ÷ 層 0 の step 中央値)で CPU 148・Metal 207（`sample/steps.txt`）。窓不足の取り直しは 0 回（`sample/tries.log`）。自己検査はすべて不一致 0 行（`sample/aggregate_report.txt`）。

- CPU: 逆伝播の embedding は `scatter_with_fallback`→`BackendOps::scatter`（§9 の取得の 2 回分で 808・818 標本）から `embedding_backward_with_fallback`→`train_chain_parts::embedding_backward_host`（13・11・8 標本。メインスレッドの 0.1〜0.2%）に変わった。`scatter` のクロージャは現れない。
- CPU の busy 構成比（`sample/aggregate_table.md`）は GEMM 約 45%（§9 は 43.9%）・要素演算約 13%・memmove 約 11%・`contiguous` 約 6%。
- Metal（メインスレッドに対する割合。括弧内の ms は割合×層 0 の step 155.1 ms による推定）:

| 項目 | §9 の改善後 | 今回 |
| --- | --- | --- |
| GPU の完了待ち（`waitUntilCompleted`） | 52.8%（約 90 ms） | 49.7%（49.6–50.2。約 77 ms） |
| ├ embedding 逆伝播（旧 `scatter`／新 `embedding_backward_csr`） | 12.9%（約 22 ms） | 1.9%（約 3 ms） |
| ├ `gemm_batched` の `download` | 21.7%（約 37 ms） | 24.5%（約 38 ms） |
| `contiguous`（葉） | 18.0% | 19.8%（19.4–20.4） |

- 新しい経路を通った証拠: Metal の完了待ちの呼び出し元に `embedding_backward_csr` が現れ、`scatter` 経由の待ちは消えた（`plan_embedding_backward_csr` のフレームも出る）。残る `gather` は順伝播の embedding。
- 割合×step の ms 推定は §9.3 と同じく概算で、標本は 1 回 15 秒。

### 10.4 step の 10% を超える区間（RULE 7・事実のみ。起票はしていない）

| 区間 | CPU | Metal |
| --- | --- | --- |
| conv1d の逆伝播（層 B の和） | 92.2 ms（42.4%） | 72.7 ms（46.9%） |
| conv1d の順伝播（層 A） | 66.4 ms（30.5%） | 40.1 ms（25.8%） |
| relu＋マスク＋max の順伝播（層 A） | 22.7 ms（10.4%） | 16.8 ms（10.8%） |

embedding の逆伝播は両機体とも 10% を下回った。Metal のメインスレッドの標本では、`gemm_batched` の `download` 待ち（24.5%）と `contiguous`（19.8%）が大きい。

## 11. conv の db を転置コピーせず直接縮約する（#4846）

`Op::Conv2d` の VJP と常駐チェーンの `conv2d_backward_weight_device_core` で、db のために行っていた `permute([0,2,3,1]).contiguous().reshape([N·P, Cout])` を廃し、`g4`（`[N, Cout, P]` と同一配置）を `grad_reduce_ref::bias_grad_channels_f64` で直に縮約する。加算順（`(n, p)` 昇順の f64 逐次和・最後に 1 回 `f32`）は旧経路と同一で、bit 一致をテストで検証している。

- 確保: 旧経路は C3 形（N=64・Cout=128・P=256）で 1 層 8 MiB の `contiguous` ＋出力、新核は出力 `128 × 4 B` と蓄積 1 KiB のみ。
- 計測（Linux x86_64・10 コア・release・参考値）: `cargo test --release -p fandhe-ai-tensor-core --test bias_grad_channels_perf -- --ignored --nocapture`、5 回中央値。旧経路 7.099 ms → 新核 0.882 ms（縮約単体。3 層分は step あたり約 3 倍）。
- Metal の GPU 経路（`gemm_bias_grad_reduce_f32`）は変更していない（stride 直読みには新シェーダーと実機 bit 一致の再検証が要るため）。Mac 実機での C3 step の測り直しは未検証。

## 12. conv1d の転置 view 入力を実体化しない（#4848）

`Var::conv1d` は入力が非 contiguous のとき `Op::Contiguous` を積んで実体化していた。C3 の `emb.transpose(1, 2)` は 3 層（k=3/5/7）が共有するため、1 step で同じ約 4 MiB のコピーが 3 回起きていた。

- 変更: CPU の tape に限り、`Tensor::reshape_view`（stride だけで表せる形のみ受理）で `[N, C, 1, L]` の view を作り、`im2col` が strided のまま読む。GPU の tape は従来経路（`im2col` が内部で実体化するため、view を渡すと tape のキャッシュが効かず順伝播と逆伝播で 2 回コピーになる）。
- 実体化の回数: CPU で 1 step の入力コピーが 3 回 → 0 回（`crates/facade/tests/conv1d_strided_input_bit_exact.rs` が tape のノード数で固定）。順伝播の出力と dx・dw・db は contiguous 入力と bit 一致。
- 時間（Linux・参考値。`crates/backend-cpu/tests/conv1d_cpu_path_perf.rs`・N=64・Cin=64・L=256・5 回の中央値）:

| k | 実体化＋im2col | strided の im2col |
| --- | --- | --- |
| 3 | 5.89 ms | 3.43 ms |
| 5 | 8.00 ms | 5.29 ms |
| 7 | 10.58 ms | 7.61 ms |

- step 全体の before/after は他ジョブの負荷で比較できなかったため未計測（after: T=256 で 391.9 ms、Linux CPU・30 step・参考）。Mac・GPU は未実測。
- GPU（Metal・CUDA）で strided 入力を直接読むには MSL／PTX カーネルの追加と実機検証が要る。この変更の対象外。

## 13. conv の dw の N 軸 f64 縮約から複製と確保を省く（#4847）

`Op::Conv2d` の dw は `dw_full = [N, G, Cout_g, K_g]` を N 軸で `f64` 縮約する。旧経路は `dense_vec` による `Vec<f32>` 複製、`reduce_axes_to_target_f64` 冒頭の `f64` 全展開、軸ごとの `reduced` 確保を通っていた。

- 変更: `grad_reduce_ref::reduce_leading_axis_f64` を追加し、連続バッファを直接読んで出力サイズ（`inner = G·Cout_g·K_g`）の `f64` アキュムレータへ n 昇順に加算する。最後に 1 回だけ `f32` へ downcast する。Tape（`conv2d_dw_from_col`）と backend-cpu 常駐チェーン（`conv2d_backward_weight_device_core`）が同じ核を共有する。非連続の `dw_full` は従来どおり `dense_vec` で連続化する。
- 数値: 加算順は各出力要素で n 昇順のまま、0.0 から加算するため旧経路と bit 一致（`n == 1` は複製で `-0.0` 保持、`n >= 2` の全要素 `-0.0` は `+0.0`）。単体テストで k=3/5/7・groups 1/2/4・`-0.0`・NaN・inf を旧核と突合する。蓄積の分け方（バッチごとの GEMM → N 軸 `f64`）と許容誤差は不変。
- 確保量（解析値。`numel = N·inner`）:

| 経路 | 確保 |
| --- | --- |
| 旧 | 複製 `numel×4 B` + 全展開 `numel×8 B` + `reduced` `inner×8 B` + 出力 `inner×4 B` |
| 新 | `inner×8 B` + `inner×4 B` |

- 時間（Linux・参考値。`crates/tensor-core/tests/conv_dw_reduce_perf.rs`・N=64・Cout_g=128・Cin_g=64・5 回の中央値。旧は複製＋`reduce_axes_to_target_f64`）:

| G, k | numel | 旧 | 新 |
| --- | --- | --- | --- |
| 1, 3 | 1.57M | 4.92 ms | 0.41 ms |
| 1, 7 | 3.67M | 5.19 ms | 1.03 ms |
| 2, 3 | 3.15M | 4.31 ms | 0.96 ms |

- 並列化はしない。tensor-core・autodiff は `rayon` に依存しておらず、依存エッジの追加は承認事項のため。縮約は新核で 1 ms 前後になり、並列化の効果は小さい見込み。必要なら「出力要素方向のみ・各要素の n 昇順不変」を条件に別 issue で扱う。
- step 全体の before/after は他ジョブの負荷で比較できなかったため未計測。Mac・GPU は未実測。Conv3d・ConvTranspose2d の dw 縮約への同型の適用は対象外。

## 14. conv の逆伝播の改善後の内訳（#4846〜#4851 の効果測定・#4852）

- 改善後: `origin/main` の `dfc8c0263`（#4854 の db 直接縮約・#4855 の Metal 逆伝播の GPU 常駐化の第 1 段・#4856 の転置 view 入力・#4859 の im2col/col2im の N 方向並列化・#4860 の dw 縮約を含む）。比較の相手は §10 の改善後（`821b9ef5`）。同じ機体（Mac mini・Apple M4）・系列長 T=256・手順（5 round・warmup 10・計測 60）。`821b9ef5` からの crates の差分は上の 5 件に加え、コメントの整理などの小変更を含む。各改善の単独の寄与は分離していない。
- 生データ・手順: `docs/perf/logs/train-c3-breakdown-4701/conv-bwd-4852/`（`PROCEDURE.txt`・`after-dfc8c0263-T256/`・`recheck-821b9ef5-T256/`・`sample/`・`tests/`・`summary.txt`）。
- Metal 実機テスト（`--ignored`）はすべて pass: `conv2d_backward_resident_real_device` 2 件（常駐経路が合成経路と bit 一致）・`conv2d_backward_device_real_device` 4 件・`conv2d_forward_device_real_device` 3 件・`im2col_col2im_parity` 6 件。通常テストの `conv1d_strided_input_bit_exact`（facade）2 件も pass。
- hard 条件: 全 run で loss 有限・padding 行ゼロ。最初の step の loss は `2.2082286`、層 0 の最後の step の loss は `2.2040832` で、§10・測り直し・CPU・Metal・改善前後すべて一致（conv の逆伝播の変更で loss の値は動いていない）。
- 確認の測り直し: 同じ日に `821b9ef5` を同じランナーで測った（`recheck-821b9ef5-T256/`）。§10 の記録値と 1% 以内（CPU 217.1 vs 217.5 ms、Metal 154.5 vs 155.1 ms）で一致したため、**比較の主行は §10 の記録値**とする。
- 他ジョブの確認: 各 round の前後（`C3_ROUND_GATE=1`）・各ランナー実行の前後・`sample` の各取得の前後・テストの前後に ps ゲートを通し、すべて通過した（round ゲート 10 回×2・外側 4 回・`sample` 12 回・テスト 2 回）。Spotlight（`mds_stores`・`mdworker_shared`）は 3 回連続で 0%（`spotlight_gate.log`）。ランナーの load1 ゲートも待ち 0 秒で通過。

### 14.1 step 時間（層 0・T=256・5 round の中央値の中央値、ms）

| 機体 | §10 の記録値（`821b9ef5`） | 同日の測り直し（`821b9ef5`） | 改善後（`dfc8c0263`） | 改善後／§10 の記録値 |
| --- | --- | --- | --- | --- |
| CPU | 217.5（206.5–220.4） | 217.1（216.4–219.5） | 174.7（169.9–175.0） | 0.80 |
| Metal | 155.1（154.3–156.0） | 154.5（154.1–155.6） | 133.3（133.0–133.4） | 0.86 |

### 14.2 conv1d の逆伝播と backward 全体（層 A・層 B。割合は層 0 の step に対する）

| 項目 | CPU §10 | CPU 改善後 | Metal §10 | Metal 改善後 |
| --- | --- | --- | --- | --- |
| conv1d 逆伝播の和（層 B・ms） | 92.2 | 51.4 | 72.7 | 58.1 |
| 層 0 に対する割合 | 42.4% | 29.4% | 46.9% | 43.6% |
| 同日の測り直し（ms） | 91.7（42.3%） | — | 72.4（46.9%） | — |
| k=3 / 5 / 7 別（改善後・ms） | — | 14.6 / 16.4 / 20.3 | — | 16.0 / 19.4 / 22.7 |
| 同日の測り直しの k=3 / 5 / 7 別（ms） | 25.4 / 29.5 / 36.9 | — | 18.9 / 24.3 / 29.2 | — |
| backward 全体（層 A・ms） | 110.9 | 75.0 | 93.0 | 73.0 |
| backward 全体の割合 | 51.0% | 42.9% | 59.9% | 54.8% |
| conv1d 順伝播の和（層 A・ms） | 66.4 | 58.9 | 40.1 | 41.1 |

- CPU の conv1d 逆伝播は 92.2→51.4 ms（約 0.56 倍）。step は 217.5→174.7 ms（−42.8 ms）で、backward 全体の −35.9 ms と順伝播 conv1d の −7.5 ms による。
- Metal の conv1d 逆伝播は 72.7→58.1 ms（約 0.80 倍）。step は 155.1→133.3 ms（−21.8 ms）で、backward 全体の −20.0 ms による。順伝播 conv1d は変化がない（40.1→41.1 ms）。
- 層 A の区間の和は層 0 の step に対して CPU −1.7%・Metal 0.0%。

### 14.3 層 C（`sample`・§10.3 と同じ方法・3 回）

取得の steps は ceil(32 s ÷ 改善後の層 0 の step 中央値)で CPU 184・Metal 241（`sample/steps.txt`）。窓不足の取り直しは 0 回（`sample/tries.log`）。自己検査はすべて不一致 0 行（`sample/aggregate_report.txt`）。

- CPU の busy 構成比（`sample/aggregate_table.md`。3 回の中央値）: GEMM 47.5%（§10 は約 45%）・要素演算 14.4%（約 13%）・memmove 11.6%（約 11%）・`contiguous` 0.8%（約 6%）・im2col/col2im 9.7%。`contiguous` は大きく減り、GEMM が相対的に増えた。メインスレッドの `contiguous` は 2.8%。
- Metal（メインスレッドに対する割合。括弧内の ms は割合×層 0 の step 133.3 ms による推定で、§10.3 と同じく概算。標本は 1 回 15 秒）:

| 項目 | §10 の改善後 | 今回 |
| --- | --- | --- |
| GPU の完了待ち（`waitUntilCompleted`） | 49.7%（約 77 ms） | 64.7%（64.4–64.7。約 86 ms） |
| ├ conv の逆伝播（`conv2d_backward_resident` 配下の `download_many`） | 現れない | 38.4%（38.3–38.5。約 51 ms） |
| ├ `gemm_batched` の `download` | 24.5%（約 38 ms） | 9.1%（9.0–9.1。約 12 ms） |
| `contiguous`（葉） | 19.8%（19.4–20.4） | 9.5%（9.3–9.7） |
| memmove | — | 20.2%（20.0–20.3） |

- 新しい経路を通った証拠:
  - Metal: 完了待ちの呼び出し元に `autodiff::conv_backward_resident::conv2d_backward_resident_unchecked`（`download_many`）が現れ、`gemm_batched` の `download` 待ちは 24.5% から 9.1% に下がった。メインスレッドの `contiguous` の逆伝播側（`autodiff::grad::vjp` 経由）は 196 標本（1.9〜2.1%）、順伝播の `Var::conv1d` 経由が 7.3〜7.6%。
  - CPU: 標本に `im2col::col2im_impl`・`im2col_impl` の rayon クロージャ（N 方向並列）と、`reduce_leading_axis_f64`・`conv2d_dw_from_col` のフレームが現れた。
- Metal では GPU 側の逆伝播が 1 回の完了待ち（`download_many`）にまとまった一方、待ち自体は 38.4% で最大の項目になった。この待ちの中身（GPU の計算時間と転送の内訳）は分離していない。（後続: #4871 で Mac mini の孤立実行について分離済み。`docs/metal-conv-backward-tape-resident-design.md` §8。待ちの約 98% は GPU 計算で、縮約段が最大）

### 14.4 step の 10% を超える区間（RULE 7・事実のみ。起票はしていない）

| 区間 | CPU | Metal |
| --- | --- | --- |
| conv1d の逆伝播（層 B の和） | 51.4 ms（29.4%） | 58.1 ms（43.6%） |
| conv1d の順伝播（層 A） | 58.9 ms（33.7%） | 41.1 ms（30.8%） |
| relu＋マスク＋max の順伝播（層 A） | 22.3 ms（12.8%） | 13.8 ms（10.4%） |

embedding の順伝播は CPU 15.5 ms（8.9%）・Metal 4.3 ms（3.2%）で 10% を下回った。Metal のメインスレッドの標本では、conv の逆伝播の完了待ち（38.4%）・memmove（20.2%）・`contiguous`（9.5%）が大きい。

### 14.5 制約

- 1 機体（Mac mini・Apple M4）・1 日の測定。M4 Max は測っていない。
- #4856（転置 view 入力）の効果は CPU の tape に限る。Metal は GPU の tape のため従来経路（Metal の step の変化は #4855 の常駐化と考えられるが、5 件の寄与は分離していない）。
- 各改善（#4854・#4855・#4856・#4859・#4860）の単独の寄与は測っていない。CPU の conv1d 順伝播の短縮（66.4→58.9 ms）は #4859 の im2col 並列化によるものと推定されるが、確かめていない。

## 15. conv1d の CPU 順伝播と Metal 逆伝播の改善後の内訳（#4867〜#4873 の効果測定・#4874）

- 改善後: `origin/main` の `c3f60764f`（CPU 順伝播の #4867 broadcast 加算の SIMD・rayon 高速経路、#4868 im2col の stride 読みの N 方向並列化と行単位読み、#4869 `gemm_batched` のバッチ方向並列、Metal 逆伝播の #4872 読み戻し後の複製の削減を含む。#4873 は入力 upload を「省けない」と結論して記録と固定テストだけを足した変更で、upload を削った効果はない）。比較の相手は §14 の改善後（`dfc8c0263`）。同じ機体（Mac mini・Apple M4）・系列長 T=256・手順（5 round・warmup 10・計測 60）。`dfc8c0263` からの crates の差分は上の変更に加え、テスト・計測器・コメントの整理などの小変更を含む。各変更の単独の寄与は分離していない。
- 生データ・手順: `docs/perf/logs/train-c3-breakdown-4701/conv-fwd-4874/`（`PROCEDURE.txt`・`after-c3f60764f-T256/`・`recheck-dfc8c0263-T256/`・`sample/`・`tests/`・`summary.txt`）。
- テスト: Metal 実機（`--ignored`）はすべて pass（`conv2d_backward_resident_real_device` 2 件〈常駐経路が合成経路と bit 一致〉・`conv2d_backward_device_real_device` 4 件・`conv2d_forward_device_real_device` 3 件・`im2col_col2im_parity` 6 件）。通常テストも pass（facade の `conv1d_strided_input_bit_exact` 2 件、backend-cpu の `conv2d_backward_resident_parity` 5 件・`gemm_batched_parity` 15 件・`elementwise_broadcast_fast_path` 4 件。CPU 改善の bit 一致を aarch64 実機で確認）。
- hard 条件: 全 run で loss 有限・padding 行ゼロ。最初の step の loss は `2.2082286`、層 0 の最後の step の loss は `2.2040832` で、CPU・Metal・改善前後ですべて一致（CPU の順伝播の変更で loss の値は動いていない）。
- 確認の測り直し: 同じ日に `dfc8c0263` を同じランナーで測った（`recheck-dfc8c0263-T256/`）。Metal は §14 の記録値と 0.4% で一致（132.8 vs 133.3 ms）したが、CPU は 171.1 vs 174.7 ms と 2.1% 外れた。1% 以内の基準を満たさないため、**比較の主行は同日の測り直し**とし、§14 の記録値も併記する。
- 他ジョブの確認: 各 round の前後（`C3_ROUND_GATE=1`）・各ランナー実行の前後・`sample` の各取得の前後・テストの前後に ps ゲートを通し、すべて通過した（round ゲート 10 回×2・外側 6 回・`sample` 12 回）。Spotlight（`mds_stores`・`mdworker_shared`）は 3 回連続で 0%（`spotlight_gate.log`）。ランナーの load1 ゲートは測り直しで 1 回 30 秒待ち、改善後は待ち 0 秒。熱・性能の警告記録なし。

### 15.1 step 時間（層 0・T=256・5 round の中央値の中央値、ms）

| 機体 | §14 の記録値（`dfc8c0263`） | 同日の測り直し（`dfc8c0263`） | 改善後（`c3f60764f`） | 改善後／測り直し | 改善後／§14 の記録値 |
| --- | --- | --- | --- | --- | --- |
| CPU | 174.7（169.9–175.0） | 171.1（169.7–174.1） | 77.6（77.2–77.6） | 0.45 | 0.44 |
| Metal | 133.3（133.0–133.4） | 132.8（132.7–133.1） | 132.7（132.5–133.2） | 1.00 | 1.00 |

### 15.2 conv1d の順伝播・逆伝播と backward 全体（層 A・層 B。割合は層 0 の step に対する）

| 項目 | CPU 測り直し | CPU 改善後 | Metal 測り直し | Metal 改善後 |
| --- | --- | --- | --- | --- |
| conv1d 順伝播の和（層 A・ms） | 59.1（34.6%） | 11.7（15.1%） | 40.9（30.8%） | 40.9（30.8%） |
| 順伝播 k=3 / 5 / 7 別（層 B・ms） | 14.3 / 16.9 / 19.6 | 2.6 / 4.1 / 5.5 | 7.7 / 10.3 / 12.6 | 7.7 / 10.3 / 12.7 |
| conv1d 逆伝播の和（層 B・ms） | 51.6（30.1%） | 30.5（39.3%） | 58.1（43.8%） | 58.1（43.7%） |
| 逆伝播 k=3 / 5 / 7 別（ms） | 14.7 / 16.5 / 20.4 | 6.0 / 10.8 / 13.7 | 16.0 / 19.4 / 22.7 | 15.9 / 19.4 / 22.7 |
| backward 全体（層 A・ms） | 75.3（44.0%） | 44.9（57.9%） | 72.9（54.9%） | 72.9（54.9%） |
| relu＋マスク＋max の順伝播（層 A・ms） | 22.6（13.2%） | 3.8（4.9%） | 13.8（10.4%） | 13.8（10.4%） |
| embedding の順伝播（層 A・ms） | 15.7（9.2%） | 15.9（20.5%） | 4.3（3.3%） | 4.3（3.3%） |

- §14 の記録値を改善前に取ると、順伝播 conv1d の和は CPU 58.9 ms（k=3/5/7 は 14.4 / 17.0 / 19.6 ms。`conv-bwd-4852/summary.txt`）・Metal 41.1 ms（7.7 / 10.3 / 12.7 ms）、逆伝播の和は CPU 51.4 ms・Metal 58.1 ms で、測り直しとの差は 1 ms 以内。
- CPU の step は 171.1→77.6 ms（−93.5 ms）。層 A の区間の差は順伝播 conv1d −47.4 ms・relu＋マスク＋max −18.8 ms・backward 全体 −30.4 ms（うち conv1d 逆伝播 −21.1 ms）で、合計は step の差と約 3 ms ずれる（測り直しの区間の和が層 0 より 1.2% 大きいため）。CPU の逆伝播も短くなったのは、逆伝播が順伝播と同じ im2col・broadcast 加算・`gemm_batched` を通るためと考えられるが、確かめていない。
- Metal は GPU の tape で順伝播・逆伝播とも別経路のため、CPU 側の変更は効かない。Metal の step・順伝播 conv1d・逆伝播 conv1d はすべて測り直しと同じ値（132.8→132.7 ms）で、#4872 の読み戻し後の複製の削減は step 時間には現れなかった。
- 層 A の区間の和は層 0 の step に対して CPU −0.7%・Metal +0.2%。

### 15.3 層 C（`sample`・§14.3 と同じ方法・3 回）

取得の steps は ceil(32 s ÷ 改善後の層 0 の step 中央値)で CPU 413・Metal 242（`sample/steps.txt`）。窓不足の取り直しは 0 回（`sample/tries.log`）。自己検査はすべて不一致 0 行（`sample/aggregate_report.txt`）。

- CPU の busy 構成比（`sample/aggregate_table.md`。3 回の中央値。割合の分母は step とともに縮むため、割合の増減は時間の増減と一致しない）:

| 項目 | §14.3 | 今回 |
| --- | --- | --- |
| GEMM | 47.5% | 48.5%（48.3–49.2） |
| im2col/col2im | 9.7% | 15.7%（15.1–16.2） |
| 要素演算 | 14.4% | 11.8%（10.0–12.8） |
| memmove | 11.6% | 6.8%（6.6–6.9） |
| `contiguous` | 0.8% | 1.3%（1.3–1.3） |

- Metal（メインスレッドに対する割合。標本は 1 回 15 秒）:

| 項目 | §14.3 | 今回 |
| --- | --- | --- |
| GPU の完了待ち（`waitUntilCompleted`） | 64.7% | 64.8%（64.7–64.9） |
| ├ conv の逆伝播（`conv2d_backward_resident` 配下の `download_many`） | 38.4% | 38.5%（38.4–38.6） |
| ├ `gemm_batched` の `download` | 9.1% | 9.1% |
| `contiguous`（葉） | 9.5% | 9.4%（9.4–9.7） |
| memmove | 20.2% | 20.2%（20.2–20.3） |
| `contiguous` の逆伝播側（`autodiff::grad::vjp` 経由） | 196 標本（1.9〜2.1%） | 201 標本（2.0%） |
| memmove のうち conv 逆伝播の `upload` | — | 約 3.0% |

- 新しい経路を通った証拠:
  - CPU: 標本にバッチ方向並列の `gemm_batched_into_with_strategy`（rayon の `par_chunks_mut(..).try_for_each` のクロージャ。コールツリー上の行数は 3 回で約 11,300〜11,800）、`elementwise::run_broadcast` の rayon クロージャ（`add`。同 3,700〜4,300）、`im2col::run_rows` のクロージャ（im2col の行単位読み。同 2,100〜2,500）が現れた。M4 で SME が選ばれない形のため、`gemm_batched` はバッチ方向の戦略に入った（SME の形で従来経路へ戻る分岐は今回の C3 形では通っていない）（#4899 の実測で訂正: 逆伝播 dX の k=5・k=7 は SME が選ばれ従来経路へ戻る。§15.6）。関数名はインライン化とクロージャ化で残ったものだけで、`copy_strided_run` の名前は現れない。
  - Metal: #4876 が狙った `contiguous`・memmove の減少は、メインスレッドの割合には現れなかった（§14.3 と同値）。conv 逆伝播の完了待ち（`download_many`）が 38.5% で最大の項目であることも変わらない。入力 upload の削減は主張しない（#4873 で省けないと結論済み）。

### 15.4 step の 10% を超える区間（RULE 7・事実のみ。起票はしていない）

| 区間 | CPU（77.6 ms） | Metal（132.7 ms） |
| --- | --- | --- |
| conv1d の逆伝播（層 B の和） | 30.5 ms（39.3%） | 58.1 ms（43.7%） |
| embedding の順伝播（層 A） | 15.9 ms（20.5%） | 4.3 ms（3.3%）で 10% 未満 |
| conv1d の順伝播（層 A） | 11.7 ms（15.1%） | 40.9 ms（30.8%） |
| relu＋マスク＋max の順伝播（層 A） | 3.8 ms（4.9%）で 10% 未満 | 13.8 ms（10.4%） |

CPU の 1 step は 77.6 ms で、conv1d 逆伝播（39.3%）・embedding の順伝播（20.5%）・conv1d の順伝播（15.1%）が 10% を超える。Metal は §14.4 と同じ区間で、メインスレッドの標本も conv の逆伝播の完了待ち（38.5%）・memmove（20.2%）・`contiguous`（9.4%）が大きい。

### 15.5 制約

- 1 機体（Mac mini・Apple M4）・1 日の測定。M4 Max は測っていない。
- 各変更（#4867・#4868・#4869・#4872）の単独の寄与は測っていない。CPU の改善が 3 件のどれによるかは分離していない。
- `gemm_batched` の戦略は SME が選ばれる形に依存する。この C3 形（M4）ではバッチ方向並列が選ばれた。この C3 形（M4）の 9 形のうち、逆伝播 dX の k=5・k=7 の 2 形は SME が選ばれ従来経路（`PerGemmParallel`）へ戻る（§15.6）。SME 直列×バッチ並列の効果は未測定。
- 同日の測り直しの CPU が §14 の記録値から 2.1% 外れた。比較の主行は測り直しとし、§14 の記録値との比も併記した。

### 15.6 `gemm_batched` の戦略（C3 形ごと・#4899）

- 機体・手順: Mac mini（Apple M4・SME 有効・rayon 10 スレッド）、リビジョン `410f81459`、5 round。手順・ゲート・見込みの算出規則は `docs/perf/logs/gemm-batched-strategy-c3-4899/RULE.txt`（計測前に固定）。生データ・ゲートのログ・env_info は同 `macmini/`、集計は `summary-4899-macmini.md`。
- 呼び出しは `Tape` 上の本物の C3 conv1d（N=64）の順伝播・逆伝播を記録して得た 9 形（CPU は合成経路）。順伝播 `gemm_batched`（A は broadcast）、dW `gemm_batched_fp32_strict`（NT）、dX 同（TN・A は broadcast）。
- 時間は各形を `PerGemmParallel` 強制・`BatchParallel` 強制で測った（warmup 3・計測 11・round 中央値の中央値。括弧は全 round の min–max）。自動の戦略は本番と同じ引数での選択結果。

| k_conv | 区分 | m×k×n | 転置 | 自動の戦略 | SME | per_gemm ms（中央値の中央値・min–max） | batch ms（同） | bit 不一致 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | dW | 128×256×192 | Nt | BatchParallel | - | 6.305（5.740–6.549） | 1.776（1.686–2.456） | 0 |
| 3 | dX | 192×128×256 | Tn | BatchParallel | - | 6.059（5.710–6.387） | 1.778（1.706–2.489） | 0 |
| 3 | fwd | 128×192×256 | Nn | BatchParallel | - | 6.383（6.181–6.779） | 1.832（1.767–1.922） | 0 |
| 5 | dW | 128×256×320 | Nt | BatchParallel | - | 8.633（8.384–9.146） | 2.840（2.769–3.147） | 0 |
| 5 | dX | 320×128×256 | Tn | PerGemmParallel | 選択 | 4.009（3.690–5.072） | 2.815（2.741–2.989） | 0 |
| 5 | fwd | 128×320×256 | Nn | BatchParallel | - | 8.659（8.279–9.008） | 2.867（2.763–4.065） | 0 |
| 7 | dW | 128×256×448 | Nt | BatchParallel | - | 11.094（10.707–11.420） | 3.955（3.886–4.405） | 0 |
| 7 | dX | 448×128×256 | Tn | PerGemmParallel | 選択 | 5.041（4.553–5.970） | 3.849（3.772–3.974） | 0 |
| 7 | fwd | 128×448×256 | Nn | BatchParallel | - | 10.576（10.105–12.122） | 3.892（3.810–4.213） | 0 |

- 見込み k_conv=5 dX: 差 +1.194 ms/回（1 step 1 回）= step 77.6 ms の +1.5%
- 見込み k_conv=7 dX: 差 +1.192 ms/回（1 step 1 回）= step 77.6 ms の +1.5%

- 結果: 9 形のうち 7 形は自動でバッチ並列に入り、強制バッチ並列は `PerGemmParallel` の約 1/3（k=3 で約 3.5 倍、k=7 で約 2.7〜3 倍速い）。dX の k=5（m=320）・k=7（m=448）の 2 形だけは SME が選ばれ（`serial_eligible=false`）、自動は `PerGemmParallel` に戻っている。§15.3 の「SME が選ばれず、すべてバッチ並列に入った」という読みはこの 2 形では当たらない。
- SME の形の見込み: 強制バッチ並列（NEON 直列×バッチ並列）の中央値は `PerGemmParallel`（自動。SME）より 1.19 ms/回 速い。1 step に各 1 回なので合計約 2.39 ms で、§15.1 の CPU 77.6 ms の約 3.1%（形ごとは各 1.5%）。
- 制約: 1 機体（Mac mini）・孤立実行・M4 Max は測らない。強制バッチ並列は NEON の腕であり SME 直列×バッチ並列ではない（それは実装なしでは測れず未測定）。この測定では SME の 2 形も両腕で bit 一致（不一致 0・最大絶対差 0）だったが、入力 1 組での結果で一般には保証しない。REQ-2 の判定は未検証。戦略選択は変えていない。本件は診断のみで、戦略変更の起票は所有者の判断に回す。

## 16. conv1d の転置入力の実体化を同じ入力ノードで共有する（#4895）

- 変更: `Var::conv1d` の入力側の実体化を `Var::contiguous_shared` へ替え、同じ入力ノードへの 2 回目以降は既存の `Op::Contiguous` ノードを再利用する（`Tape::contiguous_memo`。`rollback_to`・`reset` で無効化し、使う前に op と入力 id を確かめる）。`Var::contiguous` と重みの実体化は変えていない。
- 効果の範囲: 非 CPU の tape（Metal・CUDA）と、CPU で `reshape_view` が失敗したときの分岐。CPU の通常経路は #4848 で実体化 0 回のまま。
- 実体化の回数: C3 形（`emb.transpose(1, 2)` に k=3/5/7 の 3 層）で 3 回から 1 回。逆伝播の合算は共有ノード側で `(g7 + g5) + g3` の同じ順序になり、順伝播・dx・dw・db は従来と bit 一致する（`crates/autodiff/src/conv1d_shared_contiguous_tests.rs`、`crates/facade/tests/conv1d_strided_input_bit_exact.rs`）。
- 制約: Mac mini（Apple M4）での Metal 実機テスト（`--ignored`）と step 時間の before/after は §18 で測った（step 時間の単独の寄与は分離していない）。CUDA 実機は未検証。

## 17. conv 順伝播の col を保持して逆伝播の im2col 再計算を省く（#4898）

- 変更: `Op::Conv2d` に `saved_col` を追加し、合成経路の順伝播（`Var::conv2d`・`conv2d_low_precision`）で作った im2col の結果を tape に残す。合成経路の逆伝播の dW はそれを使い、`None` のときだけ再計算する。shape が合わない `Some` は `ShapeMismatch` で fail-closed。GEMM・縮約の順序・Metal の常駐 backward は変えていない（常駐経路は `saved_col` を見ない）。
- 値: im2col は算術のない決定的コピーのため、順伝播・dx・dW・db は従来と bit 一致する（`crates/autodiff/src/conv_saved_col_tests.rs`）。im2col の呼び出しは forward の 1 回だけになる。
- メモリ: col は `N·G·K_g·P·4` バイトで `Tape::reset` まで保持する。C3 形（N=64・Cin=64・Lout=L）は L=256 で k=3/5/7 が約 12.6／21.0／29.4 MB（3 層で約 63 MB）、L=64 で約 3.1／5.2／7.3 MB（3 層で約 15.7 MB）。Metal の常駐 backward では保持した col は使われず、メモリだけ増える。
- Linux 計測（層 B・`--device cpu --seq-len 256`・5 回の別プロセスの中央値と min–max、µs。before と after は交互に実行。i7-13700K・他ジョブが動く環境で load average 約 7〜8）:

| op | bwd before | bwd after | fwd before | fwd after |
| --- | --- | --- | --- | --- |
| conv1d_k3 | 11850（10992–12209） | 10715（10430–11219） | 5845（5518–6075） | 5882（5763–6209） |
| conv1d_k5 | 17146（15486–17551） | 15209（14990–15893） | 7278（6900–7442） | 7322（6882–7381） |
| conv1d_k7 | 22660（21258–23537） | 20124（18748–21192） | 8523（8290–9048） | 8781（7916–9133） |

- 制約: 負荷のある共有機の記録で、判定基準にはしない。Mac mini の Metal 実機テストと C3 の step 時間は §18 で測った（単独の寄与は分離していない）。CUDA 実機は未検証。create_graph（2 階）・Conv3d・host arena での col 回収は対象外。

### 17.1 保持を逆伝播が使う経路に限る（#4920）

- 方針: col は逆伝播が合成経路になる見込みのときだけ `saved_col` に保持する。判定は順伝播の時点で `conv2d_backward_expects_resident`（常駐 backward の入口 `conv2d_backward_resident_unchecked` と同じ前提条件の共通ヘルパー）が行う。
- 判定が外れた場合（encode 後に先頭部品が `Unsupported` を返す等）は、逆伝播が従来どおり im2col を再計算する。勾配は bit 一致する（`crates/backend-cpu/tests/conv2d_saved_col_resident_gate.rs`）。
- 順伝播の常駐経路が既定 ON（#4918）のため、既定構成の Metal では保持はもともと 0 である。減るのは、順伝播の常駐 OFF・常駐 forward が未対応を返す形・`conv2d_low_precision` の経路。
- 未検証（Mac mini が必要）: 保持バイト数の実測（スイッチ OFF で約 63 MB から 0 の見込み）。診断用に `Tape::__saved_conv_col_bytes` を追加した。CPU の step 時間は §21 で測った（61.3→58.7 ms で後退なし。単独の寄与は分けていない）。

## 18. ツリー #4887 の改善後の内訳（#4890・#4892〜#4898 の効果測定・#4900）

イシュー #4900 の本文は新しい節を「§16」と書いたが、§16（#4895）・§17（#4898）がすでにあるため、本節を §18 とした。

- 改善後: `origin/main` の `24328472d`。比較の相手は §15 の改善後（`c3f60764f`）。同じ機体（Mac mini・Apple M4）・系列長 T=256・手順（5 round・warmup 10・計測 60）。含む変更は次のとおり。
  - Metal: #4890 conv 逆伝播の db をホストの `f64` 縮約へ移す。#4892 strided GEMM の 64 dispatch を 1 dispatch にまとめる。#4893 strided GEMM のレジスタブロッキング。#4896 relu＋マスク＋時間軸 max の融合。
  - CPU: #4897 embedding 順伝播の行コピー経路。#4898 conv 順伝播の col の保持。
  - 共通: #4895 conv1d の転置入力の contiguous の共有。
  - #4894（Metal の tape の conv 順伝播を常駐経路へ結線）は Metal が `conv2d_forward_prefers_resident` を上書きしていないため通らず、効果はない（下の経路の証拠）。
  - #4889・#4891・#4899 は診断と判断の記録だけで本番経路は変わらない。
  - 各変更の単独の寄与は分離していない。
- 生データ・手順: `docs/perf/logs/train-c3-breakdown-4701/residual-4900/`（`PROCEDURE.txt`〈計測前に固定〉・`after-24328472d-T256/`・`recheck-c3f60764f-T256/`・`sample/`・`tests/`・`summary.txt`）。
- テスト: Metal 実機（`--ignored`）はすべて pass（`gemm_strided_batched_real_device_tests_4892` 1 件・`gemm_regblock_real_device_tests_4893` 2 件〈いずれも 1 dispatch 版・レジスタブロッキング版が従来経路と bit 一致〉・`relu_add_max_parity` 2 件・`metal_relu_mask_max_fused_real_device` 1 件・`conv2d_backward_resident_real_device` 2 件・`conv2d_backward_device_real_device` 4 件・`conv2d_forward_device_real_device` 3 件・`im2col_col2im_parity` 6 件）。通常テストも pass（facade の `conv1d_strided_input_bit_exact` 3 件、autodiff の `conv1d_shared_contiguous_tests` 5 件・`conv_saved_col_tests` 4 件・`fused_then_max` 4 件、backend-cpu の `conv2d_backward_resident_parity` 8 件・`conv2d_forward_resident_parity` 7 件・`embedding_forward_parity` 6 件・`gemm_batched_parity` 15 件・`elementwise_broadcast_fast_path` 4 件）。`conv2d_*_real_device` 3 本と `im2col_col2im_parity` は最初 `--ignored` なしで実行して全件 ignored になったため、`--ignored` を付けて取り直した（前者のログは `*_without_ignored_flag.log` に残した）。取り直しは `sample` の後で、計測とは重ねていない。
- hard 条件: 全 run で loss 有限・padding 行ゼロ。最初の step の loss は `2.2082286`、層 0 の最後の step の loss は `2.2040832` で、CPU・Metal・改善前後ですべて一致した。
- 確認の測り直し: 同じ日に `c3f60764f` を同じランナーで測った（`recheck-c3f60764f-T256/`）。§15 の記録値との差は CPU 77.4 vs 77.6 ms（0.3%）・Metal 132.0 vs 132.7 ms（0.5%）で、どちらも 1% 以内。比較の主行は同日の測り直しとし、§15 の記録値も併記する。
- 他ジョブの確認: 各 round の前後（`C3_ROUND_GATE=1`）・各ランナー実行の前後・`sample` の各取得の前後・テストの前後に ps ゲートを通し、すべて通過した（round ゲート 10 回×2・外側 58 回）。Spotlight（`mds_stores`・`mdworker_shared`）は 3 回連続で 0%（`spotlight_gate.log`）。ランナーの load1 ゲートは両方とも待ち 0 秒。熱・性能の警告記録なし。

### 18.1 step 時間（層 0・T=256・5 round の中央値の中央値、ms）

| 機体 | §15 の記録値（`c3f60764f`） | 同日の測り直し（`c3f60764f`） | 改善後（`24328472d`） | 改善後／測り直し | 改善後／§15 の記録値 |
| --- | --- | --- | --- | --- | --- |
| CPU | 77.6（77.2–77.6） | 77.4（76.7–80.6） | 60.9（60.8–61.6） | 0.79 | 0.78 |
| Metal | 132.7（132.5–133.2） | 132.0（131.9–132.2） | 92.3（91.9–92.3） | 0.70 | 0.70 |

### 18.2 層 A・層 B（割合は層 0 の step に対する）

| 項目 | CPU 測り直し | CPU 改善後 | Metal 測り直し | Metal 改善後 |
| --- | --- | --- | --- | --- |
| conv1d 順伝播の和（層 A・ms） | 11.7（15.1%） | 11.7（19.2%） | 40.5（30.7%） | 36.2（39.3%） |
| 順伝播 k=3 / 5 / 7 別（層 B・ms） | 2.6 / 4.1 / 5.4 | 2.7 / 4.2 / 5.6 | 7.7 / 10.2 / 12.5 | 7.7 / 10.4 / 12.6 |
| conv1d 逆伝播の和（層 B・ms） | 30.5（39.4%） | 27.9（45.8%） | 58.0（43.9%） | 20.0（21.7%） |
| 逆伝播 k=3 / 5 / 7 別（ms） | 6.0 / 10.8 / 13.7 | 5.5 / 10.0 / 12.5 | 15.9 / 19.4 / 22.7 | 4.8 / 6.9 / 8.3 |
| backward 全体（層 A・ms） | 45.3（58.5%） | 42.8（70.2%） | 72.5（54.9%） | 40.2（43.6%） |
| relu＋マスク＋max の順伝播（層 A・ms） | 3.8（4.9%） | 3.8（6.2%） | 13.6（10.3%） | 9.5（10.3%） |
| relu＋マスク＋max 順／逆（層 B・ms） | 1.3 / 3.4 | 1.3 / 3.7 | 5.0 / 3.8 | 3.2 / 3.8 |
| embedding の順伝播（層 A・ms） | 15.9（20.5%） | 2.3（3.8%） | 4.3（3.2%） | 4.3（4.6%） |
| embedding 順／逆（層 B・ms） | 15.0 / 0.3 | 2.3 / 0.4 | 4.2 / 4.4 | 4.2 / 4.4 |
| linear・dropout・cat・loss の順伝播（層 A・ms） | 0.2 | 0.2 | 0.8 | 1.6 |

- CPU の step は 77.4→60.9 ms（−16.5 ms）。区間の差は embedding 順伝播 −13.6 ms と backward 全体 −2.5 ms（うち conv1d 逆伝播 −2.6 ms）。conv1d 順伝播・relu＋マスク＋max は変わらない。
- Metal の step は 132.0→92.3 ms（−39.7 ms）。区間の差は backward 全体 −32.3 ms（うち conv1d 逆伝播 −38.0 ms）・conv1d 順伝播 −4.3 ms・relu＋マスク＋max −4.1 ms で、linear・dropout・cat・loss は +0.8 ms。conv1d の逆伝播は 3 つの k すべてで約 2.7〜3.3 倍短くなった（15.9→4.8・19.4→6.9・22.7→8.3 ms）。
- backward 全体と、層 B の op の逆伝播の和（conv1d・embedding・relu＋マスク＋max・linear・cat）の差は、CPU が測り直し 11.0 ms・改善後 10.7 ms、Metal が測り直し 5.9 ms・改善後 11.6 ms。層 B は op 単体の測定のため、この差がどの処理かは分けていない。
- 層 A の区間の和は層 0 の step に対して、CPU 測り直し −0.4%・改善後 +0.3%、Metal 測り直し 0.0%・改善後 −0.2%。

### 18.3 層 C（`sample`・§15.3 と同じ方法・3 回）

取得の steps は ceil(32 s ÷ 改善後の層 0 の step 中央値)で CPU 526・Metal 347（`sample/steps.txt`）。窓不足の取り直しは 0 回（`sample/tries.log`）。自己検査はすべて不一致 0 行（`sample/aggregate_report.txt`）。割合の分母は step とともに縮むため、割合の増減は時間の増減と一致しない。

- CPU の busy 構成比（`sample/aggregate_table.md`。3 回の中央値）:

| 項目 | §15.3 | 今回 |
| --- | --- | --- |
| GEMM | 48.5% | 53.6%（53.2–53.8） |
| im2col/col2im | 15.7% | 13.6%（13.4–13.7） |
| 要素演算 | 11.8% | 10.7%（10.1–10.8） |
| memmove | 6.8% | 7.5%（7.3–7.6） |
| `contiguous` | 1.3% | 1.4%（1.4–1.5） |

- Metal（メインスレッドに対する割合。標本は 1 回 15 秒）:

| 項目 | §15.3 | 今回 |
| --- | --- | --- |
| GPU の完了待ち（`waitUntilCompleted`） | 64.8% | 57.7%（57.4–58.0） |
| ├ conv の逆伝播（`conv2d_backward_resident` 配下の `download_many`） | 38.5% | 17.2%（17.1–17.2） |
| ├ `gemm_batched` の `download` | 9.1% | 13.5%（13.4–13.5） |
| ├ relu＋マスク＋max の融合（`relu_add_max::run`） | — | 7.1%（7.1–7.5） |
| ├ broadcast 加算（`elementwise_binary_bc`） | — | 6.0%（6.0–6.1） |
| ├ im2col（`run_im2col_f32`） | — | 4.5% |
| `contiguous`（葉） | 9.4% | 8.1%（8.1–8.2） |
| memmove | 20.2% | 23.0%（22.6–23.5） |
| `contiguous` の逆伝播側（`autodiff::grad::vjp` 経由） | 2.0% | 2.8%（2.7–2.8） |

完了待ちの内訳のうち「—」の行は §15.3 に分けて載せていない項目（今回の標本から数えた値で、3 回の中央値）。

- 経路の証拠（見込みは `PROCEDURE.txt` に計測前に固定。各シンボルの行数は `sample/path_evidence.txt`）:

| 変更 | 腕 | 結果 |
| --- | --- | --- |
| #4890 db のホスト `f64` 縮約 | Metal | 通った。メインスレッドに `bias_grad_channels_f64` の葉が 3.2%（1 回目）。conv 逆伝播の `download_many` の待ちは 38.5%→17.2% |
| #4892・#4893 strided GEMM | Metal | ホストの標本には名前が出ない（`encode_strided_batched_prepared` は 3 回目に 2 行だけ）。GPU 内の変化は層 B の conv1d 逆伝播の短縮（§18.2）と同時に現れたが、単独の寄与は分けていない |
| #4894 順伝播の常駐結線 | Metal | **通っていない**（見込みどおり）。`conv2d_forward_device_tracked`・`conv2d_forward_resident` は 3 回とも 0 行で、順伝播は `conv2d_with_fallback_keep_col` 配下の合成経路（`run_im2col_f32` の読み戻しを含む）を通り、im2col の包含が 7.9% |
| #4895 contiguous の共有 | Metal | 通った。`contiguous_shared` が順伝播側の `contiguous` の呼び出し元に 292 標本（1 回目）。`contiguous` の葉は 9.4%→8.1% |
| #4896 relu＋マスク＋max の融合 | Metal | 通った。`run_fused_then_max` が 3 回とも現れ、`relu_add_max::run` の完了待ちが 7.1%。層 A の relu＋マスク＋max は 13.6→9.5 ms。`materialize_input_and_try_fused_max` はインライン化で名前が出ない |
| #4897 embedding の行コピー | CPU | 通った。`embedding_forward_host` が 3 回とも現れ、層 A の embedding 順伝播は 15.9→2.3 ms |
| #4898 col の保持 | CPU（合成経路） | 通った。`conv2d_with_fallback_keep_col` が順伝播側に現れ、im2col の包含は逆伝播（`autodiff::grad::vjp` 配下）395 標本・順伝播 229 標本（2 回目）。im2col/col2im の busy 構成比は 15.7%→13.6% |

### 18.4 step の 10% を超える区間（RULE 7・事実のみ。起票はしていない）

| 区間 | CPU（60.9 ms） | Metal（92.3 ms） |
| --- | --- | --- |
| conv1d の逆伝播（層 B の和） | 27.9 ms（45.8%） | 20.0 ms（21.7%） |
| conv1d の順伝播（層 A） | 11.7 ms（19.2%） | 36.2 ms（39.3%） |
| relu＋マスク＋max の順伝播（層 A） | 3.8 ms（6.2%）で 10% 未満 | 9.5 ms（10.3%） |
| backward 全体のうち層 B の op に帰属しない差（§18.2） | 10.7 ms（17.6%） | 11.6 ms（12.6%） |
| embedding の順伝播（層 A） | 2.3 ms（3.8%）で 10% 未満 | 4.3 ms（4.6%）で 10% 未満 |

- CPU は conv1d の逆伝播と順伝播が合わせて step の 65.0%。`sample` の busy では GEMM が 53.6% で最大。
- Metal は conv1d の順伝播（39.3%）が最大で、逆伝播（21.7%）を上回った。メインスレッドの標本は完了待ちが 57.7%（conv 逆伝播の `download_many` 17.2%・`gemm_batched` の `download` 13.5%・relu＋マスク＋max の融合 7.1%・broadcast 加算 6.0%・im2col 4.5%）、memmove が 23.0%、`contiguous` が 8.1%。順伝播は常駐結線が通らず、`gemm_batched` と im2col を op ごとに完了待ちする経路のまま。

### 18.5 制約

- 1 機体（Mac mini・Apple M4）・1 日の測定。M4 Max は測っていない。
- 各変更（#4890・#4892・#4893・#4895〜#4898）の単独の寄与は測っていない。Metal の逆伝播の短縮が #4890・#4892・#4893 のどれによるかは分離していない。
- #4894 は Metal で通らないままで、順伝播の改善には寄与していない。有効化の判断（`docs/metal-conv-backward-tape-resident-design.md` §10 の有効化規則に基づく A/B）は本件では測っていない。
- conv 逆伝播の `gpu_busy` の内訳（#4913 の申し送り）は未計測。診断 `conv_backward_wait_diag_tests_4871` は、段の構成（RULE の W2 は縮約を `bias_dw_reduce` 1 段で測る）が db をホストへ移した後の本番経路と合うかを確かめられず、RULE を変えずに有効な値が取れるとは言えないため実行していない。診断の更新と判断は所有者に委ねる。→ #4921 で診断を現行の経路へ更新し Mac mini で測った（`docs/metal-conv-backward-tape-resident-design.md` §14）。
- 同日の測り直しは §15 の記録値と 1% 以内で一致した（CPU 0.3%・Metal 0.5%）。

## 19. SME が選ばれる形を `gemm_batched` のバッチ並列へ回す（#4919）

§15.6 の dX の 2 形（k_conv=5・7、TN、batch=64）は SME が選ばれて自動の戦略が `PerGemmParallel` に戻っていた。

### 変更

- 戦略選択を純関数 `choose_batch_strategy_for`（`crates/backend-cpu/src/ops.rs`）へ分け、SME 選択の有無と m=64 専用経路の有無を引数に取る。本番の `choose_batch_strategy` は `gemm_blis::production_sme_selected`・`thin_m64_selected` を渡す薄いラッパー。
- SME 選択形は、非 SME と同じ境界（batch が worker 数以上・`m*n*k <= 2^24`）でバッチ並列にする。定数は `BATCH_PARALLEL_SME_MIN_BATCH_PER_THREAD`・`BATCH_PARALLEL_SME_MAX_MNK`。m=64 専用経路と TT は従来経路のまま。
- バッチ並列の各 GEMM は直列 NEON で、出力ごとの K 昇順の逐次 FMA は SME と同一（`cpu-gemm-sme-fmopa-microkernel.md` §3.2）。tolerance・baseline・判定式・依存・`unsafe` は変えていない。

### 検証の状態

- Linux CI: SME=true の分岐を純関数の境界テスト（`sme_selected_shapes_go_batch_parallel_within_bounds`）で通す（AC1 の戦略選択部分）。
- bit 一致テスト `batch_strategy_sme_bitexact`（複数シード・特殊値・NaN はクラス一致）を追加した。x86 では両腕が同じカーネルで必ず通るため、SME 対 NEON の一致の根拠にはならない。
- 未検証（Mac mini が必要）: SME が選ばれる C3 以外の形で遅くならないことの格子測定。SME 実機（Apple M4）での bit 一致テスト実行（AC2）は §21 で pass、2 形の時間の変化（AC3）は層 B の逆伝播で k=5 が 10.0→8.3 ms・k=7 が 12.5→11.1 ms（§21.2）。境界は #4899 の 2 形の実測（各約 1.19 ms/回短縮）だけを根拠にした初期値で、格子測定による確定は残件。

## 20. 逆伝播で演算に帰属しない時間を分解する計測器（#4922）

改善後の比較ではない。§18.2・§18.4 の差 R（層 A の backward − Σ層 B の逆伝播。CPU 10.7 ms・Metal 11.6 ms）の中身を測るための計測器を足した。

### 入れたもの

- `Tape::backward` の tape 走査を段（loss seed・upstream 複製・hook・ノード値の実体化・VJP・累積〈加算／初回〉・`requires_grad` 判定・checkpoint 解放・未到達・`Gradients` 構築）と op ラベル別の VJP に分けて計る。既定 OFF で、OFF では走査ループが何もしない sink へ単相化される。有効化は `__diagnostic_backward_breakdown_scope`（thread-local のスコープガード）だけ。
- 段の内側の `contiguous`・遅延ノードの再計算・Metal の転送／完了待ちを、排他時間（self-time）で別に計る（`tensor-core::diag_timer`）。
- 測定器 `c3_train_breakdown --layer d`、ランナー `run_backward_breakdown_c3_4922.sh`、集計 `summarize_backward_breakdown_c3_4922.py`。差 R を (a) VJP 以外の段＋ループ残り、(b) 層 B 未測定 op の VJP、(c) 測定済み op のグラフ内 VJP − 層 B に分ける。手順・許容値は `docs/perf/logs/train-c3-breakdown-4701/backward-breakdown-4922/PROCEDURE.txt`。

### 検証の状態

- Linux: 単体テスト（OFF で記録なし・ON と OFF の勾配 bit 一致・段回数・ラベル・checkpoint・`backward_accumulate`）と、CPU の煙試験（T=64・短い steps）を実施。煙試験では「Σ段＋残り」と例側の壁時計が 0.1% 以内で閉じた（Linux CPU・参考値。差の分解としては使わない）。
- **未検証（Mac mini が必要）**: AC1 の ABAB（OFF で層 0 の時間が変わらないこと）、AC2 の CPU・Metal の差の内訳。この作業環境から Mac mini に到達できなかったため測っていない。数値は載せない。

### 制約

- 1 機体・thread-local の範囲（rayon ワーカー内の処理は数えない）。Metal の遅延 GPU 実行は同期を起こした段に計上される。計測の観測負荷は層 d の step と層 0 の step の差で見る。

## 21. ツリー #4915 の改善後の内訳（#4917〜#4922 の効果測定・#4923）

- 改善後: `origin/main` の `63e44cb9a`。比較の相手は §18 の改善後（`24328472d`）を同日・同機で測り直した値。同じ機体（Mac mini・Apple M4）・系列長 T=256・手順（5 round・warmup 10・計測 60）。含む変更は次のとおり。
  - Metal: #4917・#4918 conv 順伝播の常駐経路（切り替え口は PR #4925、既定 ON は PR #4927）。
  - CPU: #4919 SME が選ばれる dX の 2 形を `gemm_batched` のバッチ並列へ回す（PR #4924）。
  - 共通: #4920 col の保持を逆伝播が使う経路だけに絞る（PR #4931）。
  - #4921（PR #4926）・#4922（PR #4932）は診断用の計測器で既定の経路は変えていない。
  - 各変更の単独の寄与は分離していない。
- 生データ・手順: `docs/perf/logs/train-c3-breakdown-4701/remeasure-4923/`（`PROCEDURE.txt`〈計測前に固定〉・`baseline-24328472d-T256/`・`after-63e44cb9a-T256/`・`sample/`・`tests/`・`summary.txt`）。
- 測定器の差: `crates/facade/examples/c3_train_breakdown.rs` は `24328472d` から変わった（#4922 で層 d を追加。層 0/A/B の区間境界と出力のフィールドは同じで、層 0 の step の窓の内側に teardown を計る `Instant::now()` が 2 回増えた）。新しい example は基準の tree に無い診断 API に依存するため、基準と改善後はそれぞれの tree の example を使った。ランナー・ゲート・集計のスクリプトは `24328472d` から変わっておらず、両方に同じものを使った。
- テスト: Metal 実機（`--ignored`）はすべて pass（`conv2d_forward_resident_tape_real_device` 3 件・`conv2d_forward_device_real_device` 3 件・`conv2d_backward_resident_real_device` 2 件・`conv2d_backward_device_real_device` 4 件・`im2col_col2im_parity` 6 件・`relu_add_max_parity` 2 件・`gemm_strided_batched_real_device_tests_4892` 1 件・`gemm_regblock_real_device_tests_4893` 2 件）。通常テストも pass（backend-cpu の `batch_strategy_sme_bitexact` 1 件〈#4924〉・`conv2d_saved_col_resident_gate` 3 件〈#4931〉・`conv2d_backward_resident_parity` 8 件・`conv2d_forward_resident_parity` 7 件・`gemm_batched_parity` 15 件・`embedding_forward_parity` 6 件、autodiff の `conv_saved_col_tests` 4 件・`conv1d_shared_contiguous_tests` 5 件）。いずれも最初から `--ignored` を付けた（全件 ignored にはなっていない）。テストは計測とは重ねていない。
- hard 条件: 全 run で loss 有限・padding 行ゼロ。最初の step の loss は `2.2082286`、層 0 の最後の step の loss は `2.2040832` で、CPU・Metal・基準・改善後のすべての round で一致した。
- 基準の測り直し: §18 の記録値との差は CPU 61.3 vs 60.9 ms（+0.7%）・Metal 92.2 vs 92.3 ms（−0.1%）で、どちらも 2% 以内。比較の主行は同日の測り直しとし、§18 の記録値も併記する。
- 他ジョブの確認: 各 round の前後（`C3_ROUND_GATE=1`）・各ランナー実行の前後・`sample` の各取得の前後・各テストの前後に ps ゲートを通し、すべて通過した（round ゲート 10 回×2・外側 60 回）。Spotlight（`mds_stores`・`mdworker_shared`）は 1 回目の確認で 8.1% を示し、その後 3 回連続で 0%（`spotlight_gate.log`）。ランナーの load1 ゲートは待ち 0 秒（10 回）。熱・性能の警告記録なし。ゲートの窓はテスト前後も既定の 30 秒。

### 21.1 step 時間（層 0・T=256・5 round の中央値の中央値、ms）

| 機体 | §18 の記録値（`24328472d`） | 同日の測り直し（`24328472d`） | 改善後（`63e44cb9a`） | 改善後／測り直し | 改善後／§18 の記録値 |
| --- | --- | --- | --- | --- | --- |
| CPU | 60.9（60.8–61.6） | 61.3（61.1–61.4） | 58.7（58.4–58.9） | 0.96 | 0.96 |
| Metal | 92.3（91.9–92.3） | 92.2（92.0–92.5） | 69.6（69.3–69.9） | 0.75 | 0.75 |

### 21.2 層 A・層 B（割合は層 0 の step に対する）

| 項目 | CPU 測り直し | CPU 改善後 | Metal 測り直し | Metal 改善後 |
| --- | --- | --- | --- | --- |
| conv1d 順伝播の和（層 A・ms） | 11.7（19.1%） | 11.7（20.0%） | 36.4（39.5%） | 13.0（18.7%） |
| 順伝播 k=3 / 5 / 7 別（層 B・ms） | 2.7 / 4.1 / 5.6 | 2.6 / 4.1 / 5.5 | 7.8 / 10.3 / 12.6 | 2.4 / 3.3 / 3.9 |
| conv1d 逆伝播の和（層 B・ms） | 27.9（45.6%） | 24.9（42.3%） | 20.1（21.7%） | 20.1（29.0%） |
| 逆伝播 k=3 / 5 / 7 別（ms） | 5.5 / 10.0 / 12.5 | 5.5 / 8.3 / 11.1 | 4.8 / 6.9 / 8.4 | 5.0 / 6.8 / 8.3 |
| backward 全体（層 A・ms） | 43.0（70.1%） | 40.0（68.1%） | 40.3（43.7%） | 40.4（58.1%） |
| relu＋マスク＋max の順伝播（層 A・ms） | 3.8（6.2%） | 3.8（6.4%） | 9.5（10.3%） | 9.9（14.3%） |
| relu＋マスク＋max 順／逆（層 B・ms） | 1.3 / 3.7 | 1.3 / 3.7 | 3.3 / 3.8 | 3.3 / 3.8 |
| embedding の順伝播（層 A・ms） | 2.3（3.8%） | 2.4（4.1%） | 4.2（4.6%） | 4.3（6.1%） |
| embedding 順／逆（層 B・ms） | 2.2 / 0.4 | 2.3 / 0.4 | 4.2 / 4.4 | 4.2 / 4.4 |
| linear・dropout・cat・loss の順伝播（層 A・ms） | 0.2 | 0.2 | 1.5 | 1.6 |

- CPU の step は 61.3→58.7 ms（−2.6 ms）。区間の差は backward 全体 −3.0 ms（うち conv1d 逆伝播 −3.0 ms。k=5 が 10.0→8.3、k=7 が 12.5→11.1、k=3 は 5.5→5.5）で、conv1d 順伝播・relu＋マスク＋max・embedding は変わらない。
- Metal の step は 92.2→69.6 ms（−22.6 ms）。区間の差は conv1d 順伝播 −23.4 ms（k=3/5/7 が 7.8→2.4・10.3→3.3・12.6→3.9 ms、層 B で約 3.1〜3.3 倍）が支配的で、backward 全体 +0.1 ms・relu＋マスク＋max +0.4 ms・linear 等 +0.1 ms はほぼ変わらない。conv1d 逆伝播は 20.1→20.1 ms で変化なし。
- backward 全体と、層 B の op の逆伝播の和（conv1d・embedding・relu＋マスク＋max・linear・cat）の差は、CPU が測り直し 10.9 ms・改善後 10.9 ms、Metal が測り直し 11.6 ms・改善後 11.7 ms。層 B は op 単体の測定のため、この差がどの処理かは分けていない（#4922 の層 d はこの測り直しの対象外）。
- 層 A の区間の和は層 0 の step に対して、CPU 測り直し −0.0%・改善後 −0.6%、Metal 測り直し +0.1%・改善後 −0.2%。

### 21.3 層 C（`sample`・§15.3 と同じ方法・3 回）

取得の steps は ceil(32 s ÷ 各リビジョンの層 0 の step 中央値)で、基準が CPU 523・Metal 348、改善後が CPU 546・Metal 460（`sample/steps.txt`）。窓不足の取り直しは 0 回（`sample/tries.log`）。自己検査はすべて不一致 0 行（`sample/aggregate_report.txt`）。割合の分母は step とともに縮むため、割合の増減は時間の増減と一致しない。

- CPU の busy 構成比（`sample/aggregate_table.md`。3 回の中央値と min–max）:

| 項目 | 測り直し | 改善後 |
| --- | --- | --- |
| GEMM | 53.5%（53.2–53.5） | 59.6%（59.6–60.0） |
| im2col/col2im | 13.4%（13.0–13.5） | 13.0%（12.7–13.1） |
| 要素演算 | 10.9%（10.7–10.9） | 10.7%（10.7–11.2） |
| memmove | 7.4%（7.3–7.8） | 3.4%（3.4–3.6） |
| `contiguous` | 1.5%（1.4–1.5） | 1.5%（1.4–1.5） |

- Metal（メインスレッドに対する割合。標本は 1 回 15 秒。完了待ちの内訳は `sample/wait_breakdown.txt`。呼び出し元行の文字列一致による分類で、3 回の中央値）:

| 項目 | 測り直し | 改善後 |
| --- | --- | --- |
| GPU の完了待ち（`waitUntilCompleted`） | 58.3%（58.0–58.6） | 58.9%（57.6–59.1） |
| ├ conv の逆伝播（`conv2d_backward_resident` 配下の `download_many`） | 17.3%（17.3–17.3） | 23.4%（23.0–23.5） |
| ├ conv の順伝播の常駐経路（`conv2d_forward_resident` 配下の `download`） | 0.0% | 11.9%（11.7–12.0） |
| ├ `gemm_batched` の `download` | 13.4%（13.4–13.6） | 0.0% |
| ├ relu＋マスク＋max の融合（`relu_add_max::run`） | 7.2%（7.1–7.3） | 10.5%（10.3–10.6） |
| ├ broadcast 加算（`elementwise_binary_bc`） | 6.1%（6.0–6.2） | 0.0% |
| ├ im2col（`run_im2col_f32`） | 4.5%（4.5–4.5） | 0.0% |
| `contiguous`（葉） | 8.3%（8.1–8.3） | 11.3%（11.2–11.9） |
| memmove | 22.6%（22.3–22.7） | 15.8%（15.5–16.1） |
| `contiguous` の逆伝播側（`autodiff::grad::vjp` 経由） | 2.8%（2.8–2.9） | 3.8%（3.8–4.6） |

完了待ちの内訳に載せていない項目（relu 単体 3.5→4.5%・embedding 逆伝播 2.9→4.0%・gather 1.4→2.0% など）は `sample/wait_breakdown.txt` を参照。

- 経路の証拠（見込みは `PROCEDURE.txt` に計測前に固定。各シンボルの行数は `sample/path_evidence.txt`）:

| 変更 | 腕 | 結果 |
| --- | --- | --- |
| #4918 順伝播の常駐経路（#4925・#4927） | Metal | **通った**（見込みどおり）。`conv2d_forward_resident` が 3 回とも 9〜11 行（測り直しは 0 行）、`conv2d_forward_device_tracked` が 3〜6 行。`run_im2col_f32`（測り直し 10〜11 行）と `conv2d_with_fallback_keep_col`（同 9〜10 行）は 0 行になった。完了待ちでは `gemm_batched` の `download` 13.4%・broadcast 加算 6.1%・im2col 4.5% が消え、常駐の順伝播の `download` が 11.9% に現れた。層 A の conv1d 順伝播は 36.4→13.0 ms |
| #4919 dX の 2 形のバッチ並列（#4924） | CPU | シンボルでは確かめられなかった（`batch_parallel`・`per_gemm` に当たる名前は 0 行〈測り直しの 3 回目に 1 行〉。`gemm_batched` のフレームは両側に 1 万行超）。時間では、層 B の逆伝播が k=5 で 10.0→8.3 ms・k=7 で 12.5→11.1 ms と短くなり、k=3 は 5.5→5.5 ms で変わらない。busy の GEMM 構成比は 53.5%→59.6% |
| #4920 col の保持を逆伝播が使う経路だけに（#4931） | Metal | 見込みは変化なし（既定の Metal は順伝播が常駐で col を保持しないため）。層 B の conv1d 逆伝播は 20.1→20.1 ms で変化なし。保持バイト数は測っていない |
| #4920 同上 | CPU | `conv2d_with_fallback_keep_col` が順伝播側に残り（改善後 9〜12 行）、im2col の包含は逆伝播（`autodiff::grad::vjp` 配下）が測り直し 384〜386 標本→改善後 407〜446 標本、順伝播が 223〜225→241〜268 標本（1〜2 回目）。im2col/col2im の busy 構成比は 13.4%→13.0%。この変更の単独の寄与は分けていない |

### 21.4 step の 10% を超える区間（RULE 7・事実のみ。起票はしていない）

| 区間 | CPU（58.7 ms） | Metal（69.6 ms） |
| --- | --- | --- |
| conv1d の逆伝播（層 B の和） | 24.9 ms（42.3%） | 20.1 ms（29.0%） |
| conv1d の順伝播（層 A） | 11.7 ms（20.0%） | 13.0 ms（18.7%） |
| backward 全体のうち層 B の op に帰属しない差（§21.2） | 10.9 ms（18.6%） | 11.7 ms（16.8%） |
| relu＋マスク＋max の順伝播（層 A） | 3.8 ms（6.4%）で 10% 未満 | 9.9 ms（14.3%） |
| embedding の順伝播（層 A） | 2.4 ms（4.1%）で 10% 未満 | 4.3 ms（6.1%）で 10% 未満 |

- CPU は conv1d の逆伝播と順伝播が合わせて step の 62.3%。`sample` の busy では GEMM が 59.6% で最大。
- Metal は conv1d の逆伝播（29.0%）が最大で、順伝播（18.7%）を上回った。測り直しでは順伝播（39.5%）が最大だった。メインスレッドの標本は完了待ちが 58.9%（conv 逆伝播の `download_many` 23.4%・順伝播の常駐 `download` 11.9%・relu＋マスク＋max の融合 10.5%）、memmove が 15.8%、`contiguous` が 11.3%。
- 層 B の op に帰属しない差（約 11 ms）は CPU・Metal とも測り直しと改善後で変わっていない。

### 21.5 制約

- 1 機体（Mac mini・Apple M4）・1 日の測定。M4 Max は測っていない。
- 各変更（#4918・#4919・#4920）の単独の寄与は測っていない。CPU の step の短縮（−2.6 ms）が #4919 と #4920 のどちらによるかは分離していない。
- 基準と改善後で測定器の example が異なる（層 d の追加と teardown の `Instant::now()`）。層 0 の窓の内側に増えた計時の影響は分離していない。
- #4920 の保持バイト数（§17.1）、#4922 の層 d（AC1・AC2）、§19 の格子測定は測っていない。
- 基準の測り直しは §18 の記録値と 2% 以内で一致した（CPU +0.7%・Metal −0.1%）。

## 22. ツリー #4962 Phase 1 の改善後の内訳（#4963〜#4967・#4970 の効果測定・#4971）

- 基準: `v0.17.1`（`8676a2286`）のソースに、`ff913257c`（#4976）の `crates/facade/examples/c3_train_breakdown.rs` だけを上書きしたもの。`v0.17.1` と `ff913257c` の `crates/`・`Cargo.toml`・`Cargo.lock` の差は example と `crates/facade/Cargo.toml` の `[[example]] test = true` だけで、後者はビルドに不要のため当てていない。上書き後の example の sha256 は最新の tree と同じ（`41a1ee08…`）。基準も最新も release ビルドは成功した。
- 最新: `origin/main` の `61841b509`。#4975（contiguous の区間コピー）・#4977（出力値を使わない Op の遅延ノードを実体化しない）・#4978（Max・Amax の VJP の複製削減）・#4979（masked_fill のマスクを複製しない）・#4980（Relu の VJP の複製削減）が入っている。後続の `67b11ccaa` は skills の更新だけで `crates/` は同一。各変更の単独の寄与は分離していない。
- 測定条件: Mac mini（Apple M4）・macOS 27.0.1・系列長 T=135 固定・batch 64・5 round・warmup 10・計測 60 step・round の中央値。マスクの書き方は `add`（`relu + mask → max`）と `fill`（`masked_fill(pad, -1e9) → amax`）。順序は基準 add → 最新 add → 最新 fill → 基準 fill（ABBA）。スクリプトはどちらの rev にもこの PR ブランチの `scripts/bench/framework-compare/` を使った（層 d のランナーに `C3_MASK_MODE` を足した）。
- 生データ・手順・集計: `docs/perf/logs/train-c3-breakdown-4701/remeasure-4971/`（`PROCEDURE.txt`〈計測前に固定〉・rev × mode ごとの outdir〈`-d` が層 d〉・`gate_outer.log`・`spotlight_gate.log`・`summary.txt`〈`summarize_mask_mode_c3_4971.py` の出力。表の値の出典〉）。
- hard 条件: 全 run で loss 有限・padding 行ゼロ・T=135。初回 loss は基準・最新・add・fill のすべてで一致した（`loss_first` の検査は集計スクリプトが行う）。
- 他ジョブの確認: 各 round の前後（`C3_ROUND_GATE=1`）と各ランナーの前後に ps ゲートを通し、すべて通過した（外側 16 回）。Spotlight（`mds_stores`・`mdworker_shared`）は計測前に 3 回連続で 1% 未満になるのを待った（`spotlight_gate.log`）。

### 22.1 判定表（CPU・Metal。ms は 5 round の中央値、括弧は round の min–max）

判定は丸め前の µs で行う。M5 の絶対値を M4 の同日比へ置き換えた条件は所有者判断の記録で解釈（未確認）とされている。

| 子 | 内容 | 機体 | 基準 | 最新 | 比・差 | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| #4963 | 層 A・fill の relu＋マスク＋max 区間（差 5 ms 以上） | CPU | 14.11（14.06–14.14） | 4.37（4.35–4.56） | 差 9.74 ms（比 0.310） | 達成 |
| #4963 | 同上 | Metal | 17.97（17.90–18.01） | 7.15（7.13–7.21） | 差 10.82 ms（比 0.398） | 達成 |
| #4964 | 層 d・add の Reshape の VJP（1/2 以下） | CPU | 1.49（1.49–1.50） | 0.25（0.25–0.25） | 比 0.169 | 達成 |
| #4964 | 同上 | Metal | 1.30（1.29–1.30） | 0.26（0.26–0.29） | 比 0.203 | 達成 |
| #4965 | 層 d・add の `deferred_recompute`（0 回、または 1 ms 以上短い） | CPU | 1.87 ms・6 回 | 0.003 ms・3 回 | 差 1.87 ms | 達成（差による。0 回ではない） |
| #4965 | 同上 | Metal | 1.16 ms・6 回 | 0.002 ms・3 回 | 差 1.16 ms | 達成（差による。0 回ではない） |
| #4966 | 層 d・add の Max の VJP（1/2 以下） | CPU | 1.94（1.93–1.94） | 1.50（1.49–1.50） | 比 0.773 | 未達 |
| #4966 | 同上 | Metal | 1.68（1.68–1.69） | 1.29（1.29–1.29） | 比 0.765 | 未達 |
| #4967 | 層 d・add の Relu の VJP（2/3 以下） | CPU | 1.25（1.25–1.26） | 0.35（0.35–0.36） | 比 0.284 | 達成 |
| #4967 | 同上 | Metal | 1.17（1.17–1.17） | 0.35（0.35–0.35） | 比 0.300 | 達成 |

### 22.2 層 0 の step 時間（ms・判定なし）

| 機体 | mode | 基準 | 最新 | 最新／基準 |
| --- | --- | --- | --- | --- |
| CPU | add | 33.37（33.25–33.42） | 27.69（27.63–27.89） | 0.83 |
| CPU | fill | 46.87（46.78–46.90） | 31.66（31.51–31.76） | 0.68 |
| Metal | add | 39.61（39.48–39.63） | 31.62（31.57–31.68） | 0.80 |
| Metal | fill | 53.47（53.42–53.62） | 35.37（35.30–35.41） | 0.66 |

### 22.3 層 A の主要区間（ms）

| 機体 | mode | 区間 | 基準 | 最新 |
| --- | --- | --- | --- | --- |
| CPU | add | relu＋マスク＋max | 2.16 | 2.16 |
| CPU | add | backward 全体 | 22.49 | 18.01 |
| CPU | add | embedding 順伝播 | 1.25 | 0.08 |
| CPU | add | conv1d 順伝播の和 | 6.94 | 6.92 |
| CPU | fill | relu＋マスク＋max | 14.11 | 4.37 |
| CPU | fill | backward 全体 | 24.05 | 19.54 |
| CPU | fill | embedding 順伝播 | 1.24 | 0.09 |
| CPU | fill | conv1d 順伝播の和 | 7.03 | 6.98 |
| Metal | add | relu＋マスク＋max | 4.98 | 4.95 |
| Metal | add | backward 全体 | 23.09 | 17.99 |
| Metal | add | embedding 順伝播 | 2.55 | 1.16 |
| Metal | add | conv1d 順伝播の和 | 7.81 | 6.41 |
| Metal | fill | relu＋マスク＋max | 17.97 | 7.15 |
| Metal | fill | backward 全体 | 23.99 | 19.61 |
| Metal | fill | embedding 順伝播 | 2.55 | 1.16 |
| Metal | fill | conv1d 順伝播の和 | 8.07 | 6.39 |

### 22.4 層 d の主要な VJP（ms・回数は 1 step あたり）

| 機体 | mode | ラベル | 基準 | 最新 |
| --- | --- | --- | --- | --- |
| CPU | add | Reshape | 1.49（10 回） | 0.25（10 回） |
| CPU | add | Max | 1.94（3 回） | 1.50（3 回） |
| CPU | add | Relu | 1.25（3 回） | 0.35（3 回） |
| CPU | fill | MaskedFill | 1.27（3 回） | 1.36（3 回） |
| CPU | fill | Amax | 4.61（3 回） | 2.14（3 回） |
| CPU | fill | Relu | 1.25（3 回） | 0.40（3 回） |
| Metal | add | Reshape | 1.30（10 回） | 0.26（10 回） |
| Metal | add | Max | 1.68（3 回） | 1.29（3 回） |
| Metal | add | Relu | 1.17（3 回） | 0.35（3 回） |
| Metal | fill | MaskedFill | 1.13（3 回） | 1.16（3 回） |
| Metal | fill | Amax | 3.93（3 回） | 1.83（3 回） |
| Metal | fill | Relu | 1.09（3 回） | 0.39（3 回） |

`total_inner.deferred_recompute` は add で基準 6 回（CPU 1.87 ms・Metal 1.16 ms）、最新 3 回（3.3 µs・1.8 µs）。fill は基準・最新とも 3 回で 0 に近い。

### 22.5 未達の項目（値と見立て。起票はしていない）

- #4966（add の Max の VJP を基準の 1/2 以下）: CPU 0.773・Metal 0.765 で未達。値は 1.94→1.50 ms・1.68→1.29 ms で約 0.4 ms 短くなった。同じ変更が入る `fill` の `Amax` は 4.61→2.14 ms（比 0.46）・3.93→1.83 ms（比 0.47）で 1/2 に近い。見立て: `Max` の VJP には複製の削減で消えない部分（NaN 伝播の判定を含む比較・scatter の本体）が残り、複製分だけでは 1/2 に届かない。この見立ては本計測の範囲では検証していない。
- #4965 は「0 回」ではなく「1 ms 以上短い」で達成した。最新でも 3 回残るが、合計は数 µs で、残りの回数は時間としては無視できる。0 回を条件に読むなら未達になるため、所有者の判断が要る。

### 22.6 制約

- 1 機体（Mac mini・Apple M4）・1 日・T=135 の結果。M5 の絶対値は測っていない。M5 の絶対条件を同日の比に置き換えたのは解釈である。
- 各変更（#4975・#4977〜#4980）の単独の寄与は分離していない。層 0 の step の短縮にはそのすべてが含まれる。
- 層 C（`sample`）・テストの実機実行は範囲外で測っていない。T=256 の過去節（§18・§21）との直接比較はできない。
- 基準は `v0.17.1` に #4976 の example だけを当てたもの。#4966 は add の `Max` だけで判定し、fill の `Amax` は参考値である。

## 23. Metal の 1 step の GPU 計算と完了待ちの内訳（Metal System Trace・#4972）

- 目的: #4962 の根拠（Apple M5 で GPU 計算 38.5%・メインスレッドの完了待ち 57.7%。差の約 6.9 ms は割合の差からの推定で直接測っていない）を、Mac mini（M4）で事実として揃える。兄弟 #4973（VJP の GPU 化の決定記録）の材料にする。
- リビジョン: `ca51ffb55`（#4962 Phase 1 が入った後の `origin/main`）。測定条件: Mac mini（Apple M4）・macOS 27.0.1・T=135・batch 64・warmup 10・計測 40 step。マスクの書き方は `add` と `fill`。
- 道具: `xctrace`（Xcode 27.0〈27A266a〉。`xcode-select` は Command Line Tools を指したままで、コマンドごとの環境変数 `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` だけで使った。グローバル設定・導入は何も変えていない）。関門（ssh 越しの記録）は通った（`gpu-trace-4972/env/`）。
- 主データは Metal System Trace だけ（`plain/`）。層 0 は add・fill を ABBA で 3 ラウンド（各 6 run）、層 A・層 d は add・fill 各 3 run。表の `step` は run 内の中央値 → run 間の中央値。
- 補助データ: Thread Activity を足した記録（`ta/`。メインスレッドの Blocked を直接見る）。観測負荷が大きく（23.7）、判定には使わない。
- 生データ・手順・集計: `docs/perf/logs/train-c3-breakdown-4701/gpu-trace-4972/`（`PROCEDURE.txt`〈計測前に固定〉・`plain/`・`ta/`〈run ごとの `cb.tsv.gz`〈コマンドバッファ別の時刻〉・`example.jsonl`・`env_info.txt`〉・`summary.txt`〈`summarize_gpu_trace_c3_4972.py` の出力。表の値の出典〉・`checks.txt`〈hard 条件・周期の突合〉・`env/`）。`.trace` バンドルは未匿名のため消し、コミットしていない。
- 検証: 全 run で loss 有限・padding 行ゼロ・初回 loss が一致。trace から切り出した step の周期の中央値は、同じ run の jsonl の step 中央値と ±0.5% 以内で一致した（plain の 24 run。`checks.txt`）。見つけた step 数は 50（warmup 10 + 40）で欠落なし。他ジョブの確認: 各記録の前後に ps ゲートを通し、発火は 0 回（`gate_outer.log`）。

### 23.1 層 0 の 1 step の分解（ms・括弧内は step に対する割合）

| 区間 | add | fill |
| --- | --- | --- |
| step の周期 | 32.60 | 36.67 |
| GPU 稼働（コマンドバッファの GPU 区間の和） | 17.73（54.4%） | 15.49（42.2%） |
| ホストの処理（直前の完了通知〜次の commit） | 9.23（28.3%） | 13.49（36.8%） |
| commit 呼び出し自体 | 0.22（0.7%） | 0.27（0.7%） |
| **完了待ち**（commit 後〜完了通知） | 23.15（71.0%） | 22.91（62.5%） |
| 　GPU が計算している間 | 17.73（54.4%） | 15.49（42.2%） |
| 　GPU が空いている間（commit 後〜GPU 開始前） | 3.04（9.3%） | 4.41（12.0%） |
| 　GPU が空いている間（GPU 終了後〜完了通知） | 2.39（7.3%） | 3.00（8.2%） |
| コマンドバッファ数／step | 16 | 22 |

- 分解の根拠: 次の commit は直前の完了通知より常に後で、ホストはコマンドバッファごとに完了を待ってから次を作る（層 0 の 1 run で 799／799 組〈add〉・1099／1099 組〈fill〉。`cb.tsv.gz` から確認できる）。このため周期 = ホスト処理 + commit + 完了待ちが成り立ち、完了待ちを「GPU が計算している間」と「GPU が空いている間」に分けられる。Thread Activity 付きの記録では、メインスレッドの Blocked が GPU 稼働の時間を 100% 覆っていた（`summary.txt` の `ta` 節）。
- GPU が空いている時間は add 14.87 ms（45.6%）・fill 21.18 ms（57.8%）。内訳は、ホスト処理＋commit（add 9.45・fill 13.76 ms）と、完了待ちのうち GPU が空いている分（add 5.43・fill 7.41 ms）。
- M5 の 38.5%／57.7% との対比: M4 の add では GPU 計算 54.4%・完了待ち 71.0%、完了待ちのうち GPU が空いている分は 16.7%（M5 の差からの推定は約 19%）。機体が違うため値の直接比較はしない。

### 23.2 コマンドバッファの数と提出の間隔（層 0・add）

- 1 step は 16 個のコマンドバッファ（fill は 22 個）。各 1 encoder。ラベルの扱いは訂正（#4992）: #4995 以降はラベルあり。ラベルの有無で値が変わらないことは §24.3 で確かめた。
- 隣り合う commit の間隔（= 1 個あたりの周期への寄与。次の commit は直前の完了通知の後）は、大きい 11 個で 1.48〜5.65 ms、小さい 5 個で 0.23〜0.47 ms。最大は位置 0〜2（5.65・5.19・4.40 ms）。
- 完了通知は GPU 終了の 0.07〜0.18 ms 後（小さい cb で 0.07〜0.11 ms、大きい cb で 0.14〜0.18 ms）。commit から GPU 開始までは 0.11〜0.54 ms。

### 23.3 GPU の区間別の時間と周期への寄与（層 0・add・ms）

コマンドバッファ単位の値で、カーネル名は付かない（23.7）。位置の対応は推定で、層 A（区間ごとに同期する計測）の同じ run 群の区間時間との一致で裏づけた（下の突合）。

| 区間（推定） | cb の位置 | GPU 時間 | ホスト処理 | 周期への寄与 |
| --- | --- | --- | --- | --- |
| conv1d の逆伝播（3 個） | 0〜2 | 9.02 | 4.37 | 15.24（46.8%） |
| 埋め込みの逆伝播 | 3 | 1.23 | 1.12 | 2.67（8.2%） |
| 埋め込みの順伝播 | 4 | 0.29 | 0.91 | 1.48（4.5%） |
| conv1d の順伝播（k=3・5・7） | 5・7・9 | 4.32 | 1.17 | 6.44（19.8%） |
| relu＋マスク＋max（k=3・5・7） | 6・8・10 | 2.82 | 1.25 | 5.08（15.6%） |
| cat・dropout・linear・loss・更新（小さい 5 個。訂正（#4992）: 実際は dropout の乗算・linear の gemm・バイアス加算・dX・dW の gemm。正は §24.1） | 11〜15 | 0.04 | 0.39 | 1.48（4.5%） |

- 突合（層 A・add の区間時間 → 層 0 の周期への寄与）: conv 順伝播 k=3・5・7 は 1.79・2.09・2.64 → 1.72・2.08・2.64、relu＋マスク＋max は 5.07 → 5.08、backward は 18.5 → 17.9（位置 0〜3 の和）、埋め込みの順伝播は 1.24 → 1.48。
- 層 d の `vjp_by_label` は Conv2d 3 回・Embedding 1 回（`Embedding` の VJP 1.86 ms）で、backward のコマンドバッファ数 4 と合う（訂正（#4992）: 逆伝播の窓の cb は 6 個で、`device_wait` も 6 回〈Conv2d 3・Embedding 1・MatMul 2〉。正は §24.1）。位置 3 を埋め込みの逆伝播とするのは、この数と逆伝播の順序からの推定である。
- fill の relu＋マスク＋max は 1 カーネルあたりコマンドバッファ 3 個（位置 6〜8・10〜12・14〜16）で、GPU 時間は 1 カーネルあたり 0.20 ms（3 カーネル計 0.60 ms。add は 2.82 ms）。周期への寄与は 1 カーネルあたり 2.65 ms（計 7.95 ms。add は 5.08 ms）で、うちホスト処理が 1.55 ms。

### 23.4 埋め込みの順伝播と逆伝播の待ち（層 0・add・M4）

| 区間 | ホスト処理 | commit 後〜GPU 開始 | GPU 計算 | GPU 終了後〜完了通知 | 完了待ち計 |
| --- | --- | --- | --- | --- | --- |
| 順伝播（位置 4。層 A の `fwd_embedding` は 1.24 ms） | 0.91 | 0.13 | 0.29 | 0.14 | 0.56 |
| 逆伝播（位置 3。推定） | 1.12 | 0.15 | 1.23 | 0.15 | 1.52 |

- 順伝播の約 6 割（0.91／1.48 ms）はホスト処理で、GPU の計算は 0.29 ms。逆伝播の待ち 1.52 ms は GPU の計算が 8 割（1.23 ms）を占める。issue の 1.97 ms・1.45 ms は M5 の値で、同じ値ではない。

### 23.5 MLX GPU

並べていない。この Mac mini の既存環境で `python3 -I -c 'import mlx'` は `ModuleNotFoundError` になる（`env/xctrace_version.txt`）。何も導入していない。

### 23.6 step の 10% を超える区間（事実のみ。起票はしていない）

層 0・add（10% = 3.26 ms）:

- 周期への寄与が 10% を超えるコマンドバッファ: 位置 0（5.65 ms・17.3%）・位置 1（5.19 ms・15.9%）・位置 2（4.40 ms・13.5%）。conv1d の逆伝播とされる 3 個。
- GPU 時間が 10% を超えるコマンドバッファ: 位置 0（4.11 ms・12.6%）。
- 区間のまとまりでは 10% を超えるもの: conv1d の逆伝播 46.8%・conv1d の順伝播 19.8%・relu＋マスク＋max 15.6%・ホスト処理の合計 28.3%・完了待ちのうち GPU が空いている分の合計 16.7%。
- 1 個のホスト処理の最大は 1.75 ms（5.4%）で、10% を超えるものはない。commit 呼び出しは合計 0.7%。

層 0・fill（10% = 3.67 ms）:

- 周期への寄与が 10% を超えるコマンドバッファ: 位置 0（6.44 ms・17.6%）・位置 1（5.68 ms・15.5%）・位置 2（4.85 ms・13.2%）。GPU 時間が 10% を超えるのは位置 0（4.12 ms・11.2%）。
- ホスト処理＋commit の合計は 37.5%（13.76 ms）。relu＋マスク＋max（3 カーネル）の周期への寄与は 7.95 ms（21.7%）で、GPU 時間は 0.60 ms（1.6%）。

### 23.7 制約

- 機体は Mac mini（M4）1 台・1 日。M5 の 38.5%／57.7% とは機体が違い、同じ割合の比較は成立しない。
- 粒度: backend-metal は 1 コマンドバッファに encoder 1 つで、当時はラベルがない（#4995 以降はラベルあり。§24.3。Shader Timeline は既定で無効）。GPU 時間はコマンドバッファ単位で、カーネル名・dispatch 単位の値は取れていない。表の区間名は層 A の突合と層 d のカウントからの推定で、確定ではない。ラベルを付ける変更は範囲外。
- 観測負荷: plain の step は同日の記録なしの層 0（add 31.68 ms・fill 35.38 ms）より +3.0%・+3.8%。Thread Activity を足すと add 49.56 ms（+56%）で、GPU 稼働も 17.7 → 31.1 ms に伸びた。そのため完了待ちの分解は plain の時刻だけから出し、`ta/` はメインスレッドの Blocked の裏づけにだけ使った。`ta/` は trace がデータを落とし（intact な step が 40 のうち 18〜30）、12 run のうち周期が jsonl と 5% を超えて外れた 1 run は集計から除いた。
- 完了待ちは「commit 後〜完了通知」の区間で、メインスレッドがこの間ずっと待っているという前提で分けた。plain の記録にはスレッド状態がなく、この前提は `ta/` の記録と commit の順序（23.1）で裏づけた。
- 記録中に `xctrace` が 1 回あたり数 GB の一時ファイルを残し、Mac mini のディスクが満杯になって 1 run（層 d・fill）が失敗した。自分の記録が残した一時ファイルだけを消して再実行した（記録スクリプトは以降、記録ごとの専用 TMPDIR〈`mktemp -d`〉を xctrace に渡し、終了時にそのディレクトリごと消す）。層 d の後半 4 run はこのため後から回した（順序の ABBA が一部崩れる）。
- 層 C（`sample`）・テストの実機実行は範囲外。

## 24. GPU の空き時間を減らす候補の見込みと影響（#4985 の調査のまとめ・#4992）

- 目的: 親 #4985 の調査（#4987〜#4991）の結果をまとめ、GPU が空いている時間（§23.1。add 14.87 ms・45.6%、fill 21.18 ms・57.8%）を減らす候補ごとに、減る時間の見込み（推定）と影響を並べる。**採否は所有者が決める。この節は採否を決めず、実装の issue も起票していない。**
- **新しい計測はしていない**（§24.10 だけは後日の #5000 の新しい計測）。値はすべてコミット済みのログから引き、出典を添える。見込みはすべて推定で、式と入力を本文に残す。
- 条件: Mac mini（Apple M4）・macOS 27.0.1・T=135・batch 64・層 0・マスクの書き方 add／fill。リビジョンは、trace が `ca51ffb55`（§23）、ラベル付きの記録が `0ea903275`（#4995 の後）、固定費の計測が `0f41bc4c8`。
- step の合計値の出典は `cb-idle-4991/summary.txt` の B arm（ラベルあり）に統一した。§23.1 との差は、GPU 稼働・空き時間の 2 項目で 0.02 ms 以内、ホスト処理で 0.11〜0.18 ms（別リビジョン・別の run 群のため合わせ込みはしていない。`IDLE_ANALYSIS.md` §2.2）。
- 生データと手順（すべて `docs/perf/logs/train-c3-breakdown-4701/` の下）:
  - `gpu-trace-4972/`: cb ごとの時刻（`cb.tsv.gz`）と集計（§23）
  - `cb-map-4985/CB_MAP.md`: cb と呼び出し元の対応表（#4987。静的な調査。Metal は実行していない）
  - `label-trace-4989/`: ラベル付き trace（`labels.txt`・`ab_judgement.txt`・`summary.txt`・`PROCEDURE.txt`。#4989）
  - `cmdbuf-fixed-cost-4990/`: 空・小さい cb の固定費（`summary.txt`・`compare.txt`・`PROCEDURE.txt`。#4990）
  - `cb-idle-4991/`: cb ごとの空き時間の切り分け（`IDLE_ANALYSIS.md`・`per_cb.tsv`・`summary.txt`・`fixed.txt`・`corr.txt`・`PROCEDURE.txt`。#4991）
- 集計スクリプトは `scripts/bench/framework-compare/summarize_cb_labels_c3_4989.py`・`summarize_cmdbuf_fixed_cost_4990.py`・`summarize_cb_idle_c3_4991.py`、固定費の計測 example は `crates/backend-metal/examples/cmdbuf_fixed_cost.rs`。`.trace` バンドルは未匿名のためコミットしていない。

### 24.1 コマンドバッファの対応表（#4987・#4989）

add の 1 step（16 個）を要約する。fill は同じ構造で、順伝播の「relu＋マスク＋max（融合 1 個）」が relu・masked_fill・amax の 3 個ずつになり 22 個になる。出典は `cb-map-4985/CB_MAP.md` §2・§3 と `cb-idle-4991/IDLE_ANALYSIS.md` §1。

| trace の位置 | コード順 | 区間 | 待つ理由 | 確度 |
| --- | --- | --- | --- | --- |
| 0・1・2 | 13・14・15 | conv1d の逆伝播 k=7・5・3 | ホストへの読み戻し（`download_many`） | 出どころは確定。k の順序は推定（同じラベルが続く） |
| 3 | 16 | 埋め込みの逆伝播 | 非常駐の演算の実体化（`dispatch_sync`） | 割り当ては GPU 時間と合う（確定とは書かない） |
| 4 | 1 | 埋め込みの順伝播 | 非常駐の演算の実体化 | 確定 |
| 5・7・9 | 2・4・6 | conv1d の順伝播 k=3・5・7 | ホストへの読み戻し | 確定 |
| 6・8・10 | 3・5・7 | relu＋マスク加算＋max（融合）k=3・5・7 | 非常駐の演算の実体化 | 確定。位置 10 はラベルだけでは判別不能 |
| 11・12・13 | 8・9・10 | dropout の乗算・linear の gemm・バイアス加算 | 非常駐の演算の実体化 | 先頭 3 個であることは確定。3 個の間の順序は推定 |
| 14・15 | 11・12 | linear 逆伝播の dX・dW の gemm | 非常駐の演算の実体化（`synchronize()` 直接） | 末尾 2 個であることは確定。dX と dW の順序は推定 |

- cb の数の閉じ方。add 16 = 順伝播 10（埋め込み 1・conv 3・融合 3・dropout・gemm・バイアス加算）+ 逆伝播 6（gemm 2・conv 3・埋め込み 1）。fill 22 = 順伝播 16 + 逆伝播 6。
- 回転規則。step の区切りは「GPU 時間 30 µs 未満の cb が 3 個以上続いた直後」なので、trace の位置 0〜3 はコード順 13〜16（fill は 19〜22）、位置 p≥4 はコード順 p−3 になる。ラベルで、期待列との一致は add・fill とも 240／240 step だった（`label-trace-4989/labels.txt`）。
- ラベルでは確かめられなかった順序（同じラベルが続くため）: 小さい 3 個の間、dX と dW、conv 逆伝播の k、fill の relu・masked_fill・amax の 3 個。
- cb の数と待ちの数は一致する（cb 1 個 = 完了待ち 1 回。trace で add 799／799 組・fill 1099／1099 組。§23.1）。
- **§23.3 の訂正（#4992）**: 「cat・dropout・linear・loss・更新（小さい 5 個）」は、コードでは dropout の乗算・linear の順伝播 gemm・バイアス加算・linear 逆伝播の dX・dW の gemm である。cat・loss・AdamW は cb を出さずホスト処理に入る。逆伝播の窓の cb は 4 個ではなく 6 個（位置 0〜3 と末尾 2 個）で、層 d の `device_wait` も 6 回（Conv2d 3・Embedding 1・MatMul 2）。§23.2・§23.7 の「ラベルなし」は #4995 以降は当てはまらない。測定値は変えていない。

### 24.2 1 個ごとに完了を待つ理由

- 根の理由: Tape は値をホストの `Tensor` で持つ。演算の出力は必ずホストへ戻る（`Tape::push_eager`。`cb-map-4985/CB_MAP.md` §1 の 5）。
- 待つ形は 2 つ。常駐の encode（待たない）で積んで結果を `download`／`download_many` で読み戻す経路（conv の順伝播・逆伝播）と、非常駐の演算を「ホスト入力 → バッファ → dispatch → 読み戻し」で実体化する経路（`dispatch_sync`。`docs/backend-metal-command-batching-design.md` §2.1・§2.2・§3.5）。
- 共有バッチ（#1017）は encode-only の部品と常駐経路の cb をまとめるが、ホストが値を読む同期点は残る。逆伝播を 1 回の読み戻しにまとめる案は、「`backward_impl` が勾配をホスト専用で持ち、次の VJP が即座に値を要求するため、単独では遅延できない」とされている（同 §7.4.2 (a)）。
- 同 §5 の代替案: (a) `waitUntilScheduled` のみは不採用（可視性 §3.6）。(c) `MTLDispatchTypeConcurrent` による並列化は保留。(d) `addCompletedHandler` は保留（block FFI の `unsafe` が増えることに見合う利点が明確でない）。
- 常駐チェーン（#3251。同 §7.7。1 step の wait が 1 回）を C3 が使わない理由（`cb-map-4985/CB_MAP.md` §6）:
  - 入口が `Sequential::train_step_resident` だけで、C3 の例は `Tape`・`Var` を直接呼ぶ
  - ノードが列（直列）で、3 本の並列分岐と `cat` を表せない
  - conv1d・時間軸の masked max・dropout(p>0) のノードがなく、`fit_on` の事前検査も拒否する
  - 損失と最適化が MSE と SGD（内部入口は CrossEntropy と一部の Adam／AdamW）に限られる

### 24.3 ラベルの A/B（#4988・#4989）

cb と encoder にラベルを付けた（`0ea903275`）影響を、ラベルなし（A）とあり（B）の ABBA・各 6 run で比べた。判定規則（|D| ≤ S。S は round 間のばらつき。計測前に固定）の結果は `label-trace-4989/ab_judgement.txt`。

| mode | 指標 | A 中央値 µs | B 中央値 µs | D = B−A µs | S µs | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| add | GPU 稼働 | 17739.7 | 17736.9 | −2.8 | 23.5 | 収まる |
| add | 周期 | 32879.2 | 32915.7 | +36.5 | 64.5 | 収まる |
| fill | GPU 稼働 | 15503.1 | 15495.5 | −7.6 | 19.9 | 収まる |
| fill | 周期 | 36945.1 | 36987.1 | +42.0 | 200.8 | 収まる |

- 結論: ラベル付きの記録は、ラベルなしと同じ値として扱える。§24.5 の値は B arm による。

### 24.4 固定費（#4990）

空き時間の 2 つの区間が、小さいカーネル 1 個の cb を 1 step 1 個ずつ投入したときにどれだけかかるかを測った（`cmdbuf-fixed-cost-4990/summary.txt`。sync・small。ms。5 round の中央値）。

| 直前の間隔 µs | trace: commit→GPU 開始 | trace: GPU 終了→完了通知 | trace: round_trip | host-plain: commit→GPU 開始 | host-plain: round_trip |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.213 | 0.122 | 0.383 | 0.176 | 0.309 |
| 250 | 0.211 | 0.121 | 0.380 | 0.176 | 0.309 |
| 1000 | 0.202 | 0.114 | 0.350 | 0.174 | 0.304 |
| 5000 | 0.655 | 0.169 | 0.827 | 0.533 | 0.686 |
| 20000 | 0.715 | 0.194 | 0.905 | 0.562 | 0.771 |

- 間隔 1000 µs 以下で commit→GPU 開始は 0.20〜0.21 ms（trace）、5000 µs 以上で 0.65〜0.72 ms に跳ねる。**跳ねる位置は未計測**（1000〜5000 µs の点がない）。
- burst（続けて K 個を commit し最後の 1 個だけ待つ）の 1 個あたりの round_trip は、K=16 で 0.076 ms・K=22 で 0.071 ms（trace。host-plain は 0.055・0.058 ms）。sync の間隔 0 は 0.383 ms で、差は約 0.31 ms。これを、1 個ずつ待つ代わりに続けて commit したときの節約の目安に使う。**no-op に近い小さいカーネルの値で、C3 の cb の値ではない。**
- `compare.txt` の比（固定費 × cb 数と §23.1 の比。0.8〜1.25 を一致とする）: 間隔 0〜1000 µs の commit→GPU 開始は add 1.06〜1.12・fill 1.01〜1.06 で、§23.1 と一致する。間隔 5000 µs 以上は 3.3〜3.8 で一致しない。
- 制約: empty（カーネルなし）の cb は GPU 側の時刻がなく n/a。R5 は撮り直した（`cmdbuf-fixed-cost-4990/failed-trace-R5`）。

### 24.5 空き時間の区間ごとの原因（#4991）

B arm の step 合計（ms／step。run 間の中央値）。固定費で説明できる分は、各 cb の build が 1000 µs 以下なら間隔 1000 の値、5000 µs 以上なら間隔 5000 の値で割り当てた（その間の cb は下限＝間隔 1000・上限＝間隔 5000 の両方）。

| 区間 | add | fill | 固定費で説明できる分（add／fill） | 原因 | 確かめられなかった理由 |
| --- | --- | --- | --- | --- | --- |
| ホスト処理（直前の完了通知〜次の commit） | 9.34 | 13.67 | 固定費の対象外 | 位置 0〜3 の前で走る逆伝播のホスト VJP（add は Max・Add・Relu、fill は Amax・MaskedFill・Relu）と conv 逆伝播の upload。位置 0〜3 の build の和は add 5.55 ms で step の build の約 59%。step の境界（AdamW・`make_batch`・Tape の作成・埋め込みの順伝播のホスト側）が 0.95 ms。**原因不明**: fill の masked_fill の前の 0.74 ms×3 | cb 間の区間に計測点がなく、内訳は別 run（層 d・層 A）のラベル別の合計との突き合わせにとどまる（`IDLE_ANALYSIS.md` §4・§5） |
| commit 呼び出し | 0.25 | 0.31 | 同上 | 1 回 8.8〜37.5 µs。cb が大きいほど長い（conv 逆伝播 33〜38 µs） | なし（事実のみ） |
| commit→GPU 開始 | 3.06 | 4.41 | 下限で 2.33／3.34・上限で 2.99／4.39。説明できない分は下限で 0.75／1.07、上限で 0.01／0.00 | 説明できない分は conv 逆伝播の 5 個（add の位置 1・2、fill の位置 0〜2。+291〜+350 µs）に集中する。**原因の候補**（確定ではない）: (1) 直前の GPU 空きが長いとき（build が 1.18〜1.48 ms の間）に GPU の状態が下がって起動が遅れる跳ね、(2) cb が束ねるバッファの数、(3) dispatch の数。別の事実として、C3 の cb の多くは固定費（下限）より 18〜102 µs 短い | 固定費の 1000〜5000 µs の点がない。`powermetrics` は sudo が要るため、この時点では使っていない（後日の #5000 の記録は §24.10。候補 (1) は支持〈間接〉で、C3 ではクロックは下がらず idle の状態への出入りが残る）。Shader Timeline が無効で cb 内の dispatch ごとの時間がない（`IDLE_ANALYSIS.md` §2.4・§5） |
| GPU 終了→完了通知 | 2.40 | 3.00 | 1.73〜1.91／2.40〜2.57。説明できない分は 0.49〜0.67／0.43〜0.61 | 説明できない分は大きい cb（観測 140〜185 µs。固定費は 114〜122 µs）に集まる。小さい cb（観測 75〜108 µs）は固定費より短い。**原因の候補**: 完了処理の量が GPU 時間・バッファ数・直前の空きに依る | GPU 時間が同じ 46〜47 µs の relu と amax でも 29 µs 違い、GPU 時間だけでは決まらない。バッファ数との関係は確かめていない（`IDLE_ANALYSIS.md` §3.3・§5） |

表の下の整理（候補の効き方がここで分かれる）:

- **待ち中の空き**（commit＋commit→GPU 開始＋GPU 終了→完了通知。位置ごとの中央値の和〈`per_cb.tsv` の SUM_POS〉で add 5.45・fill 7.58 ms）: cb を減らすか重ねれば減る。step 合計では 5.71・7.72 ms で、位置ごとの和とは 0.14〜0.26 ms ずれる。以降の式は位置ごとの値を使う。
- **ホスト処理中の空き**（add 9.34・fill 13.67 ms）: 待ちを消しただけでは減らない。減るのは、その間に独立した GPU の仕事が走るか、ホスト処理そのものが GPU へ移るか消えるときだけである。

### 24.6 候補の見込み（推定）

#### 共通の式と入力

- 1 個あたりの待ちのコスト: w_i = commit_i + (commit→GPU 開始)_i + (GPU 終了→完了通知)_i。`cb-idle-4991/per_cb.tsv` の B arm の位置ごとの値。add の w は位置 0〜15 で 378・693・769・304・282・325・337・313・333・309・331・207・234・209・208・215 µs（和 5.45 ms）。fill の位置 0〜2 は 739・753・774 µs、末尾の小さい 5 個は 202〜230 µs、和は 7.59 ms。
- 残る 1 回の待ちの下限: 0.21〜0.38 ms。出典は C3 の小さい cb の w の最小（約 0.21 ms）と add の位置 0 の w（0.38 ms）。参考: 常駐チェーンの host_fixed は 228 µs（`docs/compat-resident-train-step-decision.md` §17.6。2 層 MLP の train の値で C3 の値ではない）。
- 重ねて流すときの 1 個あたりの節約の目安: 0.31 ms（§24.4。sync の間隔 0 の round_trip 0.383 − burst の 0.076。no-op に近いカーネルの値）。
- 割合の分母（step の周期。B arm）: add 32.92 ms・fill 36.99 ms（`ab_judgement.txt`）。GPU 稼働は 17.74・15.50 ms。
- 候補どうしは同じ待ちを数えるため、**和を取らない**。
- 重ねられる組の独立性: conv 逆伝播 k=7・5・3 の入力は自分の分岐の VJP の出力で、互いの結果を使わない（埋め込みの逆伝播だけが 3 本の dX の和を要する）。linear 逆伝播の dX と dW も互いに独立（`docs/backend-metal-command-batching-design.md` §7.4.1 (a′) と同じ形）。順伝播の分岐 k=3・5・7 も互いに独立だが、Tape の eager 評価が値を即座に返すため、そのままでは重ねられない。以上はコードの構造からの読みで、各候補の実装時に依存解析が要る（推定）。

#### 候補の一覧

| 候補 | 内容 | 減る時間の見込み（add／fill。ms／step。推定） | 式と入力 |
| --- | --- | --- | --- |
| A | 学習 1 step を encode-only のチェーンへ寄せる（#3251・`train_step_device_chain`。wait 1 回） | 下限（待ち中の空きだけ）: 5.1〜5.2／7.2〜7.4。上限（ホスト処理もすべて GPU 上か encode に置き換わり GPU 時間が不変という非現実的な上限）: 約 15.0／約 21.3 | 下限 = Σw − 残る 1 回 = 5.45−(0.21〜0.38)、7.59−(0.21〜0.38)。上限 = 周期 − GPU 稼働 − 0.21 = 32.92−17.74−0.21、36.99−15.50−0.21。VJP を GPU へ移すと GPU 時間が増える（`docs/autodiff-metal-vjp-gpu-fusion-decision.md` §6.1 の 1 カーネル 0.05〜0.3 ms）ため上限は実現しない |
| B | Tape の逆伝播を encode-only にし、読み戻しを最後にまとめる（逆伝播の cb 6 → 1） | 待ちの部分: 2.2〜2.4／2.6〜2.8。ホスト VJP が GPU へ移る分は上の決定記録 §6.2 の C2 の範囲（add −0.2〜+1.3・fill +0.7〜+2.9）。conv の upload（`host_to_device` 計 1.29 ms）の一部も減りうる | 待ち = 逆伝播の 6 個の w の和（add 2.57・fill 2.99）−(0.21〜0.38)。ホスト VJP は層 d の値（add 1.64・fill 3.38。§22.4）。範囲の合計は出さない（項が別の決定記録の推定のため） |
| C | `addCompletedHandler` で完了を受け、独立な cb を重ねて流す | 待ちの部分: 1.6〜2.4／1.6〜2.4。重なったホスト処理の分はさらに別（D2 と同じ上限の考え方） | 重ねられる組を conv 逆伝播 2・dX／dW 1・順伝播の分岐 2 と数え（上限 5 個）、下限 = 5×0.31 = 1.6、上限 = 該当 cb の w の和（add: 位置 1・2 の 1.46＋dW の 0.21＋順伝播 2 個で約 0.66 ＝ 約 2.3。fill: 同 1.53＋0.21＋0.66 ＝ 約 2.4）。今の Tape（eager 評価）のままでは重ねられる組は 0 に近い。「複数 cb を出して最後だけ待つ」こと自体は、既存の `synchronize_coalesced`（`download_many`）で handler なしにできる。handler 固有の利点は、待たずにメインスレッドを進められる点だけ |
| D | conv 逆伝播 3 本の読み戻しを遅らせ、埋め込みの逆伝播の直前で 1 回だけ待つ（分析で見つかった候補） | D1（3 個を 1 個にまとめる）: 1.5〜1.6／1.5〜2.1。D2（commit して待たずに次の分岐のホスト VJP を進める）: D1 に加えて上限で約 3.2／約 4.1（合計の上限は約 4.9／約 6.2） | D1 = 位置 0〜2 の w の和（add 1.84・fill 2.27）−(add は 0.21〜0.38、fill は 0.21〜0.77)。D2 の加算分 = min(位置 1・2 の build の和, 先行する conv 逆伝播の GPU 時間) = add min(3.24, 7.15)、fill min(4.10, 7.15)。commit→GPU 開始の跳ね（+0.29〜0.35 ms×2〜3）も消えうる |
| E | fill の relu → masked_fill → amax を 1 cb に融合する（add の `run_fused_then_max` と同型。fill 22 → 16 cb。分析で見つかった候補） | 0／1.9〜2.9 | 下限 = masked_fill と amax の w の和（fill の位置 7・8・11・12・15・16）= 1.86。上限 = §23.3 の「relu＋マスク＋max の周期への寄与」の fill 7.95 − add 5.08 = 2.87（ホスト処理を含む）。add は融合済みで 0 |
| F | linear 逆伝播の dX・dW の gemm を 1 cb にまとめる（分析で見つかった候補） | 約 0.2／約 0.2 | 1 個分の w（add 位置 15 の 0.215・fill 位置 21 の 0.211） |
| G | 順伝播の小さい 3 個（dropout の乗算・gemm・バイアス加算）を 1 cb にまとめる（分析で見つかった候補） | 約 0.4／約 0.4 | 3 個の w の和から 1 個分を引く（add 位置 11〜13: 0.650−0.209 = 0.44、fill 位置 17〜19: 0.641−0.209 = 0.43）。ホスト側の準備は減らない |
| H | 起動の跳ねの回避（単独の施策ではなく副次効果として記録） | 上限で 0.75／1.07 | 下限側の説明できない分（§24.5）。conv 逆伝播の前の build が跳ねの位置（1.18〜1.48 ms）を下回れば消えうるが、仕組みは仮説のまま。ダミーの GPU 仕事で GPU の状態を保つ案は、電力を浪費するため候補にしない。仕組みの間接的な裏づけは §24.10（#5000） |

### 24.7 候補ごとの影響

「要確認」は、この調査では確かめていないことを指す。

| 候補 | facade の公開 API | 内部 trait | 数値契約 | `unsafe`・依存 | 既存の決定記録との関係 |
| --- | --- | --- | --- | --- | --- |
| A | 追加が要る見込み（C3 は `Tape`・`Var` を直接使うため、新しい入口か `Sequential` のノード拡張が要る。並列分岐の表現も要る） | `ResidentChainNode` に conv1d・masked max・cat・dropout を足す。encode-only の部品と `_tracked` 面を追加する（既定 `Unsupported` の追加のみの見込み。要確認） | チェーンと Tape 経路の一致の扱いは `docs/compat-resident-train-step-decision.md` §11 の実装記録を要確認。amax の `g/k` は `docs/autodiff-amax-grad-distribution-decision.md` §5 | 新規の見込みなし（要確認） | 同決定記録 §0・§3・§5、`docs/backend-metal-command-batching-design.md` §7.7、`cb-map-4985/CB_MAP.md` §6、`fit_on_precheck.rs` の拒否 |
| B | 変更なしの見込み | `TapeNode.value`・勾配（`Vec<Option<Tensor<f32>>>`）・全 VJP の型に波及する | VJP ごとの GPU 化は `docs/autodiff-metal-vjp-gpu-fusion-decision.md` §5 の分類に従う | `Tape` の `Send` の扱いが変わりうる。`MetalBuffer` に新規の `unsafe impl Send` が要る可能性（要確認） | 同 §7.3.3 (a)・§7.4.2 (a)、`docs/compat-resident-train-step-decision.md` §3 の案 B（不採用）、`docs/autodiff-metal-vjp-gpu-fusion-decision.md`（C2 は #4974 で見送り。再提案はしない）、`docs/perf/elementwise-vjp-backend-ops.md`（#1583 の REJECT） |
| C | 変更なしの見込み | handler で受ける完了状態の持ち方（エラー伝播 §3.7・可視性 §3.6 との整合） | 計算は同じで順序だけが変わる（bit 同一の見込み。要確認） | block FFI で `unsafe` が増える。`addCompletedHandler` は block を受け取り、`block2` は `Cargo.lock` で objc2-metal の推移的依存（0.6.2）にあるだけで、`crates/backend-metal` の直接依存ではない。直接依存にする場合は deps-policy の Metal 区分（`objc2`・`objc2-foundation`・`objc2-metal`）の外になりユーザー承認が要る（要確認）。handler は Metal 側のスレッドで走るため、捕捉する状態に `Send`／`Sync` が要る | `docs/backend-metal-command-batching-design.md` §5 (d)（保留の理由は `unsafe` の増加に見合う利点が明確でないこと）・§5 (a)（可視性） |
| D | 変更なし | `backward_impl` の内部の局所状態と conv 逆伝播の VJP（`conv_backward_resident.rs`）。局所状態に閉じれば `Tape: Send` には波及しない見込み（未確認） | 計算は同じで順序だけが変わる（bit 同一の見込み。要確認） | 新規の見込みなし（要確認） | 同 §7.4.2 (a) とぶつかる（勾配をホスト専用で持つ前提） |
| E | 変更なし | `fused_max.rs`・`relu_add_max` と同型の融合経路（既定 `Unsupported` の追加、または既存の融合入口の拡張） | masked_fill は選択、amax の順伝播は max で、bit 一致が見込める（要確認） | 新規の見込みなし（要確認） | #4962 で対象外とした masked_fill＋amax の融合、`docs/autodiff-metal-vjp-gpu-fusion-decision.md` §4 の C2 の記述、#4896 |
| F | 変更なし | `grad.rs` の `matmul_vjp` と `gemm_strided_nt_tn` の同期位置 | 独立した計算で、bit 同一の見込み | 新規の見込みなし | `docs/backend-metal-command-batching-design.md` §7.4.1 (a′)（#1563 の層内合流の前例） |
| G | 変更なし | `fused_elementwise.rs` の elementwise 融合（既定 OFF）、または gemm の bias epilogue | epilogue のバイアス加算が別演算の加算と bit 一致するかは要確認（FMA 契約） | 新規の見込みなし | 同 §7.6（#2113。opt-in・既定 OFF・未実測） |
| H | なし（他の候補の副次効果） | なし | なし | なし | `cb-idle-4991/IDLE_ANALYSIS.md` §2.4・§5 |

### 24.8 所有者へ戻す論点

- 候補 A〜G それぞれについて、採るかどうかの判断が要る。この節は採否を決めておらず、実装の issue も起票していない。
- `IDLE_ANALYSIS.md` §5 の、確かめられなかった項目を確かめるか。方法の案と、所有者の判断が要る点は次のとおり。

| 項目 | 確かめる方法（案） | 判断が要る点 |
| --- | --- | --- |
| 固定費の 1000〜5000 µs の点 | 4990 の sync-small に 1500・2000・3000 µs の間隔を足す | Mac mini の実機時間 |
| GPU のクロック・電力状態 | `powermetrics` を同時に記録する | 記録済み（#5000。§24.10） |
| Shader Timeline | 有効にした記録 | 観測負荷が大きい可能性（§23.7） |
| `dispatch_sync` の呼び出し元ラベル | 呼び出し元ごとのラベルを渡す | コード変更（実装 issue の起票） |
| gemm と conv の経路 | 計測用ログで経路を記録する | コード変更（同上） |
| cb 間の区間の内訳 | 各区間に計測点を入れる（example の変更） | 実装 issue の起票 |

### 24.9 制約

- 機体は Mac mini（Apple M4）1 台・1 日。M5・M4 Max・CUDA は測っていない。
- 見込みはすべて推定で、式の入力は上の出典の値。実測の A/B を経ていない。
- 固定費は no-op に近いカーネルの値で、C3 の多くの cb はその下限を下回る（§24.5）。burst の節約の目安 0.31 ms も同じ条件の値。
- 区間名の一部は推定のまま（§24.1）。候補の和は取らない。

### 24.10 GPU の周波数とアイドル率（powermetrics・#5000）

§24.5 の候補 (1)（直前の GPU 空きが長いと GPU の状態が下がり、起動が遅れる）を確かめるため、`powermetrics`（`--samplers gpu_power -i 100 -n 600`。100 ms 間隔・60 秒。所有者が sudoers で許可した固定引数だけ）を負荷と同時に記録した。**§24.1〜§24.9 と違い、これは新しい計測である。**

- 条件: Mac mini（Apple M4・macOS 27.0.1）・2026-12-08 22:22〜22:49 UTC（日本時間 12-09 朝）・リビジョン `09c81dd48`。(a) 無負荷、(b)(c) C3 学習の add／fill（層 0・T=135・§23 と同じ引数で 80 秒前後）、(d) #4990 の burst（K=16）、(e)(f) #4990 の sync・間隔 1000／5000 µs（跳ねの前と後。(f) は issue の条件に足した対照）。#4990 の cb は `cmdbuf_fixed_cost` の hold モード（1 条件を 80 秒流し続ける起動オプション）で流した。2 round を鏡像の順で取り、(a) は round の両端で取った。
- 値は先頭 50 サンプル（約 5 秒）を除いた 550 サンプルの時間加重平均（r1／r2）。全 600 サンプルの値もほぼ同じ（`gpu-power-5000/summary.txt` の all）。手順と判定規則は記録の前に `gpu-power-5000/PROCEDURE.txt` へ固定した。
- 出典: `docs/perf/logs/train-c3-breakdown-4701/gpu-power-5000/`（`summary.txt`・各記録の `powermetrics.txt.gz`・`timing.txt`・`example.jsonl`／`hold.jsonl`）。集計は `scripts/bench/framework-compare/summarize_gpu_power_c3_5000.py`。

| 条件 | idle residency % | active の周波数の分布（active 時間に占める割合） | active の平均周波数 MHz | 平均 GPU 電力 mW | 負荷側の値 |
| --- | --- | --- | --- | --- | --- |
| (a) 無負荷 | 99.38／99.50／99.52 | 796 MHz が 64〜74%（active は 0.5〜0.6% だけ） | 787／810／811 | 1.0／0.8／0.9 | なし |
| (b) C3 add | 2.50／2.51 | 1578 MHz 99.2%・338 MHz 0.8% | 1568／1568 | 6337／6448 | step 31.56／31.53 ms |
| (c) C3 fill | 5.85／5.83 | 1578 MHz 98.8%・338 MHz 1.1〜1.2% | 1564／1564 | 4846／4790 | step 35.49／35.48 ms |
| (d) burst K=16 | 0.00／0.00 | 1338 MHz 52〜53%・1470 MHz 29〜33%・1278 MHz 12〜15% | 1372／1363 | 519／468 | host の commit→GPU 開始 0.214／0.217 ms |
| (e) sync 間隔 1000 µs | 0.00／0.00 | 796 MHz 97%・928 MHz 3% | 800／800 | 165／157 | 同 0.136／0.134 ms |
| (f) sync 間隔 5000 µs | 89.86／90.07 | 796 MHz 72%・338 MHz 28% | 670／666 | 10.8／8.4 | 同 0.524／0.528 ms |

- 「負荷側の値」の commit→GPU 開始は hold モードの host 側の中央値で、記録中にも跳ね（間隔 1000 と 5000 の差 約 0.39 ms）があったことを示す。#4990 の値（host-plain 0.174・0.533 ms。§24.4）とは別の run で、同じ値ではない。
- powermetrics の active residency は、§23 の GPU 稼働（cb が GPU で走っている時間）とは別の量である。C3 add は active 97.5% だが、trace の GPU 稼働は step の約 54%（§23.1）。active は「GPU が idle の状態に入っていない時間」と読める（推定）。このため idle residency を §23.1 の空き時間と並べて比べない。

**判定（記録の前に固定した規則）: 支持（間接）。**

- 規則は (e) と (f) の比較（no-op に近いカーネルでの比較で、C3 そのものではない）。間隔 5000 µs では、active の平均周波数が 1000 µs より 131・134 MHz 低く、最低周波数（338 MHz）の割合が 28 ポイント高い。2 round とも同じ向きで、round 間の差（3 MHz・0.7 ポイント）を大きく超える。2 つの指標は同じ現象（338 MHz の割合）を見ている。
- 起動の跳ねがある間隔 5000 µs では GPU が idle の状態に入り（90%）、跳ねのない 1000 µs では idle に入らない（0.00%）。差はこれが最も大きい（規則の外の観察）。
- 規則の付記（C3 に burst より低い周波数の割合があるか）: ある。338 MHz が 0.8〜1.2%。ただし C3 の active の平均周波数（1564〜1568 MHz）は burst（1363〜1372 MHz）より高い。

規則の外の観察（事後。判定には使っていない）:

- **C3 ではクロックは下がらない。** active の 99% が 1578 MHz で、SW requested state も P10 が 99.8〜99.9%。候補 (1) のうち「クロックが下がる」部分は C3 では支持されない。
- **C3 で残るのは idle の状態への出入り。** idle residency は add 2.50%・fill 5.84% で、間隔 1000 µs（0.00%）と違って 0 ではない。step あたりに直すと add 約 0.79 ms・fill 約 2.07 ms（算出: idle residency × 同じ記録の step 中央値。`summary.txt` と各 `example.jsonl`）。fill が add より多いのは、跳ねる cb が fill 3 個・add 2 個（§24.5）であることと向きは合う。ただし 100 ms の集計では、どの cb の前で idle に入ったかは分からない。
- idle に入るまでの時間は、一定の時間切れでは説明できない。間隔 5000 µs では 1 周期約 5.69 ms のうち active が約 0.57 ms（算出: 80 秒 ÷ cb 数 14061 × active 10.0%）で、GPU は仕事の後すぐに idle に入る。一方、間隔 1000 µs では 1 周期約 1.25 ms（80 秒 ÷ cb 数 63973〜64075）の間ずっと active のままである。投入の間隔の履歴で idle に入るかが決まる、などの仕組みは推定で、確かめていない。
- 固定費の cb と C3 の cb の違い（`IDLE_ANALYSIS.md` §2.3 の候補 (a)）: 間隔 1000 µs の固定費の cb は 796 MHz（P3）で走り、C3 は 1578 MHz（P10）で走る。hold モードの記録での事実で、#4990 の記録そのものではない。

制約:

- **100 ms 集計の限界**: cb ごとの 0.3 ms の跳ねは直接とらえられない。結果は状態の分布からの間接的な証拠にとどまり、跳ねる cb と idle に入った時刻を対応づけていない。
- 候補 (2)（cb が束ねるバッファの数）と (3)（dispatch 数）は、この記録では除外していない。
- 機体は Mac mini 1 台・1 日・各条件 2 round。

## 25. conv 逆伝播 3 本の読み戻しを遅らせる（候補 D1・#5006）

- 目的: §24.5 の位置 0〜2（conv 逆伝播 3 本の完了待ち）を 1 回にまとめる。結果は bit 一致のまま。
- 実装: `Tape::backward` の走査（`backward.rs`）が conv の積む段だけを行い、寄与を走査ローカルの保留リストへ積む。読み戻しは `conv2d_backward_resident_finish_many`（`download_many` 1 回）。
- 設計上の要点:
  - 3 本の dX・dW の行き先は conv ごとの `reshape`（x4・w4）で、共有の `Contiguous` はその下にある。行き先の view を保留せず即処理すると、次の conv を積む前に読み戻して待ちが減らない。
  - そこで勾配が未確定の view を保留し、最初の非 view ノード（C3 では `Contiguous`）の前で一括して読み戻す。保留した view は id 降順で処理し直す。
  - 保留中の行き先へ別経路の寄与が来るときは、先に読み戻して加算順（f32 の結合順）を保つ。
  - hook・checkpoint・resident resolver がある走査、能力ゲートが false のバックエンドは遅らせない。
- 検証: `crates/backend-cpu/tests/conv_backward_defer.rs`（`download_many` 回数 3 → 1・全 Var の bit 一致）。Metal 実機は `crates/facade/tests/metal_conv_backward_defer_real_device.rs`（`#[ignore]`）。
- step 時間の測り直しは Phase 2（#5012）で行い、結果は §26 に記録した。
- D2（#5007）: 積む段のたびに `BackendOps::submit_device_work`（待たずに commit。既定 no-op）を呼ぶ。読み戻しの位置・加算順は変えず、次の分岐のホスト VJP・upload と GPU 実行を重ねる狙い。
  - 置き場所は `BackendOps`（`synchronize_device` の隣）。`MemoryOps` へ置くと `PooledMemory` などのパススルーの転送漏れで既定 no-op に黙って落ちる。no-op でも後続の同期が commit と完了待ちを行うため正しさは不変。
  - 次の分岐の upload（`new_with_data`）はキューにも `synchronize` にも触れず待たない（コードの読み。実機の待ち回数は未検証）。
  - 寿命: encode 時の `in_flight` retain と `defer_pool_return`（committed を in_flight と判定）により、commit 済みで未完了の cb があってもバッファは返却されない。
  - 検証: CPU の計数テスト（`conv_backward_defer.rs`。呼び出し 3 回・遅延 off は 0 回）。Metal は `context.rs` の `commit_open_batch_commits_without_waiting`（実機・`#[ignore]`）。効果の実測は #5012（§26）。

## 26. 候補 D・E の効果の測り直し（#5012）

> 訂正: E の判定（§26.2・§26.5）は誤りだった。修正後の測り直しは §26.7（#5024）。

§24.6 の見込み（推定）に対し、Phase 1 の実装（#5016・#5017・#5018）を同じ日に Mac mini で測り直した。**§24.1〜§24.9 と違い、これは新しい計測である。** issue 本文は「§25 に記録」だが、§25 は #5006・#5007 の実装メモが使っているため、最終節の次の番号の §26 とした。

- 条件: Apple M4（Mac mini・macOS 27.0.1）・2026-12-09 05:08〜06:34 UTC（同じ暦日の連続した作業）・T=135・batch 64・層 0・5 round・warmup 10・計測 60 step・Metal と CPU（対照）・マスク add と fill。
- 4 つのコミット（`origin/main` の最初の親を辿って確定）:

| 記号 | sha | 内容 |
| --- | --- | --- |
| (0) | `c48fb72b7` | Phase 1 の最初のマージの親（D・E なし） |
| (1) | `41b1525e3` | D1（#5016） |
| (2) | `8a94c9213` | D2（#5017） |
| (3) | `09fed1f2e` | E の配線（#5018） |

- (0)→(1) には D1 のほかに挙動を変えない 3 件（決定記録・E の融合カーネル #5015〈この時点で配線なし〉・積む段と読み戻す段の分離 #5014）が入る。(1)−(0) はそれらを含む。
- 測定器・スクリプトは 4 つとも同じ。手順・閾値・判定規則は計測前に `remeasure-5012/PROCEDURE.txt` へ固定した（コミット `2012a5487`）。
- 出典: `docs/perf/logs/train-c3-breakdown-4701/remeasure-5012/`（`summary.txt`・`rev*-T135/`・`gpu-power/`）。集計は `scripts/bench/framework-compare/summarize_candidates_c3_5012.py`。
- hard 条件（all_finite・pad_row_zero・loss_first の rev 間一致・round >= 3）は全 device・mode で成立した。

### 26.1 層 0 の step 時間（ms。5 round の中央値、括弧は min–max）

| device | mode | (0) | (1) | (2) | (3) |
| --- | --- | --- | --- | --- | --- |
| Metal | add | 31.793（31.756–31.862） | 30.982（30.955–31.055） | 28.070（28.014–28.102） | 28.074（28.001–28.139） |
| Metal | fill | 35.958（35.584–36.054） | 34.760（34.718–34.782） | 31.023（30.930–31.157） | 31.053（30.998–31.095） |
| CPU | add | 27.734（27.663–27.823） | 27.733（27.602–27.788） | 27.734（27.686–28.003） | 27.758（27.712–27.762） |
| CPU | fill | 31.561（31.521–31.712） | 31.426（31.234–31.566） | 31.834（31.692–31.883） | 32.963（31.738–33.152） |

出典: `remeasure-5012/summary.txt`。

### 26.2 候補ごとの寄与と判定（Metal・層 0。Δ = 前 − 後、正なら短縮）

| 候補 | mode | 見込み（§24.6・推定） | 実測 Δ ms | S_pair ms | 閾値 T ms | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| D1（(1)−(0)） | add | 1.5〜1.6 | +0.810 | 0.106 | 0.75 | 効果あり |
| D1 | fill | 1.5〜2.1 | +1.198 | 0.469 | 0.75 | 効果あり |
| D2（(2)−(1)） | add | 上限 +3.2 | +2.912 | 0.099 | 0.50 | 効果あり |
| D2 | fill | 上限 +4.1 | +3.736 | 0.227 | 0.50 | 効果あり |
| E（(3)−(2)） | add | 0（対照） | −0.004 | 0.138 | 判定しない | 対照（|Δ| < S_pair） |
| E | fill | 1.9〜2.9 | −0.029 | 0.227 | 0.95 | 効果なし |

- 総合判定: **D1 は効果あり、D2 は効果あり、E は効果なし。**（E の判定は §26.7 で訂正）
- D1 は mode 両方で閾値を超えたが、見込みの下限（1.5 ms）は下回った（add 0.81・fill 1.20）。(1)−(0) には挙動を変えない 3 件も含まれる。
- D2 の実測は見込みの上限（add 3.2・fill 4.1）の約 91%（add）・91%（fill）で、上限に近い。D1 と D2 の合計は add 3.72 ms・fill 4.93 ms で、§24.6 の D の合計の上限（約 4.9／約 6.2）の内側。
- E は fill で Δ が S_pair の範囲に収まり、見込み（1.9〜2.9 ms）が出なかった。add の対照は S_pair 以内でドリフトは見えない。
- 参考（判定に使わない）: 層 a の `fwd_relu_mask_max`（fill）は (2) 7.47 ms → (3) 4.16 ms と 3.3 ms 縮む（add は 5.01 → 5.03 で不変）。層 a は区間ごとに区切って測る構成で、層 0 の step には反映されていない。この食い違いの原因は未確認（出典: `remeasure-5012/rev{2,3}-*-fill-T135/r*_metal_a.jsonl` の `sections_us_median` の 5 round の中央値）。

### 26.3 CPU の対照

CPU は 3 候補とも経路が変わらない見込みで、add の Δ は 3 区間とも 0.03 ms 以内（S_pair 以内）。fill は D2 の区間（(1)→(2)）に −0.408 ms（S_pair 0.332）の増加が出て、「ドリフトの疑い」の注記が付く。(2)→(3) は −1.129 ms だが round のばらつきが大きく（(3) の範囲 31.74〜33.15）S_pair（1.414）以内。Metal の fill の判定（D2 の +3.736 ms）に比べて CPU のずれは 1/9 以下で、判定は変えない。

### 26.4 GPU の idle residency（powermetrics・(0) と (3)）

- 条件・算出は §24.10 と同じ（550 サンプルの時間加重平均）。負荷は c3 の step 3200 を (0)・(3) で固定。2 round。
- 出典: `remeasure-5012/gpu-power/summary-compare.txt`・`gpu-power/rev0-c48fb72b7/summary.txt`・`gpu-power/rev3-09fed1f2e/summary.txt`・`gpu-power/idle/summary.txt`。

| 条件 | rev | idle residency %（r1／r2） | step ms（r1／r2） | step あたり idle ms（r1／r2） |
| --- | --- | --- | --- | --- |
| c3-add | (0) | 2.53／2.53 | 31.51／31.56 | 0.80／0.80 |
| c3-add | (3) | 2.40／2.47 | 27.90／27.90 | 0.67／0.69 |
| c3-fill | (0) | 5.92／5.87 | 35.55／35.49 | 2.11／2.08 |
| c3-fill | (3) | 3.52／3.55 | 30.79／30.76 | 1.09／1.09 |

- 判定（S = max(|(0) の r1−r2|, |(3) の r1−r2|)）: add は (0)−(3) = +0.13・+0.07、S = 0.06 で「減った」（ただし 2 round 目は S を 0.01 超えただけ）。fill は +2.40・+2.32、S = 0.05 で「減った」。
- この比較は (0) と (3) の全体で、D1・D2・E の寄与は分けられない。fill の step あたり idle は 2.1 → 1.1 ms（約 1 ms 減）、add は 0.80 → 0.68 ms（約 0.12 ms 減）。step 時間の短縮（add 3.72 ms・fill 4.93 ms）に比べて idle の減りは小さい。
- 100 ms 集計のため、cb ごとの空きは直接とらえられない（§24.10 と同じ）。

### 26.5 効果なしの候補（所有者への論点）

> 訂正: E は §26.7 の測り直しで効果あり。以下は当時の記述。

- E（fill の relu → masked_fill → amax の融合・#5009・#5010）は、層 0 の step 時間で効果が見えなかった。**戻すかどうかを所有者に判断してほしい。この issue では戻す変更をしていない。**
  - 残す場合の根拠: 層 a の `fwd_relu_mask_max` は 3.3 ms 縮み、設計上は fill の cb が 22 → 16 に減る（§24.6）。融合の効果が step に現れない原因は未確認。
  - 戻す場合の根拠: 見込みの 1.9〜2.9 ms が出ていない。コードとテストが増えた分の保守コストが残る。
  - 先に確かめる案: 層 d（`backward_breakdown`）や Metal System Trace で、E の後も fill の周期のどこで待っているかを確かめる（この issue の範囲外）。
- 悪化した候補はない。

### 26.6 制約と手順上の差

- 機体は Mac mini（M4）1 台・1 日・5 round（powermetrics は各条件 2 round）。M5・M4 Max・CUDA は測っていない。
- 手順上の差: rev0 fill の 1 回目は、round 3 の後の ps ゲートが他ジョブ（Docker の仮想マシンの起動。自分の負荷ではない）で発火したため中断し、その数値は使っていない。同じ日に rev0 fill だけを全 round やり直し、続けて powermetrics を取った。1 回目の生ログは `remeasure-5012/aborted-gatefired-rev0-c48fb72b7-fill/`、1 回目の driver のログは `driver-1.log`。再実行により rev0 fill は ABBA の順序（rev0 add を最初・rev0 fill を最後）から外れ、rev0 fill の中央値は他の 3 つより時間的に後ろにずれた。
- 閾値 T は PROCEDURE.txt で計測前に固定した（D2 は見込みが上限しかないため固定値）。

### 26.7 訂正: E の修正前後の測り直し（#5024）

§26.2 の「E は効果なし」は誤りだった。層 0 では融合が一度も通っていなかった（conv1d が返す reshape の view が融合条件で外れていた）。層 a は `c.to_tensor()` で実体化するため融合が通り、§26.2 の参考が示した層 0 と層 a の食い違いはこれが原因だった。#5022（PR #5025）が view の入力を判定の前に実体化する修正を入れたので、修正の前後を測り直した。§26.1〜§26.6 の測定値と当時の判定は履歴として残す。

- 条件: Apple M4（Mac mini・macOS 27.0.1）・2026-12-09 09:58〜10:28 UTC（同じ暦日・連続した作業）・T=135・batch 64・層 0 と層 a・5 round・warmup 10・計測 60 step・Metal と CPU（対照）・マスク add と fill。powermetrics は使っていない。
- 2 リビジョン: before = `4bf296a30`（#5019 マージ時点）、after = `d534894d2`（#5025 マージ時点の main）。差分は `fused_fill_max.rs`・`var.rs`・そのテスト 2 件・決定記録だけで、測定器とスクリプトは同一。2 つのバイナリの sha256 は異なる。
- 手順・閾値・判定規則は計測前に `remeasure-5024/PROCEDURE.txt` へ固定した（T = 0.95 ms は #5012 の E の fill と同じ）。計測順は before-add → after-add → after-fill → before-fill。ps ゲートの発火はなく、中断・やり直しはない。
- 出典: `docs/perf/logs/train-c3-breakdown-4701/remeasure-5024/`（`summary.txt`・`*-T135/`・`gate_outer.log`・`driver.log`）。集計は `scripts/bench/framework-compare/summarize_fix_c3_5024.py`。
- hard 条件（all_finite・pad_row_zero・loss_first の before/after 一致・round >= 3）は全 device・mode で成立した。

#### 26.7.1 Metal・層 0 の判定（Δ = before − after、正なら短縮）

| mode | before ms（min–max） | after ms（min–max） | 見込み（診断の推定） | 実測 Δ ms | S_pair ms | 閾値 T ms | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fill | 30.726（30.646–30.777） | 27.779（27.701–27.816） | 約 −2.9 | +2.947 | 0.131 | 0.95 | 効果あり |
| add（対照） | 27.981（27.955–28.042） | 27.944（27.898–27.989） | 0 | +0.037 | 0.091 | 判定しない | S_pair 以内 |

- **E は効果あり。§26.2 の「効果なし」を訂正する。** 実測 Δ は診断の推定（約 2.9 ms）とほぼ一致した。修正後の fill の層 0 は add と同水準（27.78 ms 対 27.94 ms）になった。

#### 26.7.2 層 0 と層 a の差 G（同じ round の対。ms の中央値と min–max）

| mode | before G | after G | 縮んだ |
| --- | --- | --- | --- |
| fill | +2.998（+2.941–+3.110） | +0.030（−0.059–+0.075） | 縮んだ |
| add（対照） | +0.033（+0.012–+0.054） | −0.061（−0.084–+0.018） | 縮んでいない（元から約 0） |

fill の G は約 3.0 ms から 0 付近へ消え、add の G と同じ水準になった。層 0 と層 a の食い違いは解消した。

#### 26.7.3 対照

- 層 a（#5025 は経路を変えない）: Metal の Δ_a は add −0.014・fill −0.022 ms で S_pair（0.089・0.113）以内。ドリフトは見えない。
- CPU の層 0: add −0.066 ms（S_pair 0.144）・fill +1.321 ms（S_pair 1.664）でともに S_pair 以内。CPU fill の before は round のばらつきが大きい（層 0 は 31.52〜33.19 ms）。

#### 26.7.4 §26.5 の論点への結論

- 「戻すかどうか」: E は修正後に層 0 の step を約 2.9 ms 縮めると実測できたので、戻す根拠はなくなった。所有者の「戻さずに直す」判断のとおり残す。
- §26.5 の「先に確かめる案」（層 d・Metal System Trace）は、E の原因の確認としては不要になった。
- §26.4 の powermetrics は修正前の (0) と (3) の比較で、E の寄与は含まない。修正後の idle residency は未取得。

#### 26.7.5 制約

- 機体は Mac mini（M4）1 台・1 日・5 round。M5・M4 Max・CUDA・powermetrics・Metal System Trace は未測定。
- 融合の通過回数を直接数える計測は入れていない。通過の裏づけは #5022 の単体テストと、G の消失による。

## 27. 段 1 の 3 件の後の測り直しと MLX との比（#5043）

段 1（ツリー #5038 の Phase 1。契約に触れないカーネル改善）の 3 件、#5051（broadcast 二項演算の添字を 32bit に・#5042）・#5052（im2col・col2im の添字を 32bit に・#5041）・#5055（conv の順伝播と dX を k-major im2col と統合 simdgroup GEMM で流す・#5040）の前後を Mac mini で測り直した。続けて入った #5066＋#5068（Metal の embedding 逆伝播を行走査カーネルにする・#5047）と #5067（CPU の conv 逆伝播 dW・db の f64 縮約の並列化・#5050）も同じ日に測り、MLX との比を同じ日に取り直した。

- 条件: Apple M4（Mac mini・macOS 27.0.1）・2026-12-11 00:12〜01:06 UTC（同じ暦日の連続した作業）・T=135・batch 64・層 0 と層 a・5 round・warmup 10・計測 60 step・Metal と CPU・マスク add と fill。計測順は rev0-add → rev1-add → rev2-add → rev2-fill → rev1-fill → rev0-fill（熱のずれを add と fill で打ち消す）、続けて MLX。ps ゲートの発火・やり直しはなかった。
- 3 つのリビジョン:

| 記号 | sha | 内容 |
| --- | --- | --- |
| rev0 | `b2b4d631b` | 段 1 の最初のマージ（#5051）の親（0.17.3 のバンプ時点） |
| rev1 | `d66d69ef7` | 段 1 の 3 件の後（間の #5053・#5054 は docs のみ） |
| rev2 | `93beee77d` | rev1 ＋ #5065（ps ゲートのスクリプト）・#5066＋#5068・#5067 |

- 測定器 `crates/facade/examples/c3_train_breakdown.rs` は 3 つで差分なし。手順・判定規則は計測前に `remeasure-5043/PROCEDURE.txt` へ固定した（コミット `7af0c5e6b`）。
- 判定: Δ = 前 − 後（正なら短縮）、S_pair = 前後それぞれの round の範囲（最大 − 最小）の大きい方。Δ > S_pair を短縮、Δ < −S_pair を悪化、それ以外を差なしとする。閾値は置いていない。
- hard 条件（all_finite・pad_row_zero・loss_first のリビジョン間一致・round >= 3）は全 device・mode で成立した。
- 出典: `docs/perf/logs/train-c3-breakdown-4701/remeasure-5043/`（`summary.txt`・`rev*-T135/`・`mlx/`）。

### 27.1 層 0 の step 時間（ms。5 round の中央値、括弧は min–max）

| device | mode | rev0 | rev1 | rev2 |
| --- | --- | --- | --- | --- |
| Metal | add | 28.269（28.104–28.291） | 21.838（21.713–21.876） | 21.804（21.646–21.870） |
| Metal | fill | 28.089（28.044–28.133） | 23.652（23.619–23.738） | 23.647（23.589–23.698） |
| CPU | add | 27.640（27.562–27.722） | 27.723（27.621–27.871） | 26.709（26.563–26.714） |
| CPU | fill | 31.461（31.160–31.709） | 31.863（31.175–34.201） | 31.839（30.522–32.004） |

### 27.2 対ごとの差と判定（層 0）

| 対 | device | mode | Δ ms | S_pair ms | 判定 |
| --- | --- | --- | --- | --- | --- |
| rev0→rev1（段 1） | Metal | add | +6.431 | 0.187 | 短縮 |
| rev0→rev1（段 1） | Metal | fill | +4.436 | 0.119 | 短縮 |
| rev0→rev1（段 1） | CPU（対照） | add | −0.084 | 0.251 | 差なし |
| rev0→rev1（段 1） | CPU（対照） | fill | −0.401 | 3.026 | 差なし |
| rev1→rev2 | Metal | add | +0.034 | 0.224 | 差なし |
| rev1→rev2 | Metal | fill | +0.005 | 0.119 | 差なし |
| rev1→rev2 | CPU | add | +1.014 | 0.251 | 短縮 |
| rev1→rev2 | CPU | fill | +0.024 | 3.026 | 差なし |

- 段 1 は Metal の 1 step を add で 6.43 ms（−22.8%）、fill で 4.44 ms（−15.8%）縮めた。段 1 は Metal だけを変えるので、CPU の差なしは対照として整合する。
- 層 a も層 0 と同じだけ縮んだ（Metal の Δ_a は add +6.435・fill +4.446 ms）。層 0 と層 a の差 G は前後とも 0 付近（±0.16 ms 以内）で、段 1 の効果は融合の通り方に関係なく両方の層に出た。
- 3 件ごとの寄与は測っていない（rev0 と rev1 の間に 3 件をまとめて入れた）。

### 27.3 段 1 の見込み（21〜22 ms）との差

| mode | 見込み（推定） | rev1 の実測 | 差 |
| --- | --- | --- | --- |
| add | 21〜22 ms | 21.838 ms | 見込みの範囲内 |
| fill | 21〜22 ms | 23.652 ms | 上限を 1.65 ms 超える |

- 見込みは試作の GPU 時間の合計を step に置き換えた推定で（#5039 の本文「1 step の見込みは 28.0 → 21〜22 ms（M4。試作の補正見込み）」）、add と fill を分けていない。
- add は見込みの範囲に入った。
- fill は上限を超えた。rev0 では fill と add がほぼ同じ（fill − add = −0.18 ms）だったが、rev1 では fill が add より 1.81 ms 長い。段 1 の縮み方が mode で違い、add のほうが 2.0 ms 多く縮んだ。
  - 候補（未検証）: #5051 は broadcast 二項演算を速くする。add はマスクを broadcast の加算で足すが、fill はマスクを E の融合カーネル（#5018・#5025）で書くので、その加算を通らない。この差が add だけに効いた可能性がある。3 件ごとの寄与を測っていないので、この説明は確かめていない。

### 27.4 rev1→rev2: embedding 逆伝播の行走査カーネル（#5047）は step に出ない

- Metal の層 0 は add・fill とも差なし（Δ +0.03・+0.005 ms）。行走査カーネル単体では C3 形（m=8640・v=257・d=64）の GPU 時間が 6051.4 → 314.5 µs に縮んだ（`embedding_backward_rowscan_real_device_tests_5047.rs::gpu_time_c3_diag`。診断値）が、C3 の eager の学習 step はそのカーネルを通らない。
  - 置き換えたのは常駐チェーンの経路（`BackendOps::embedding_backward_device_tracked`。呼び出し元は `crates/autodiff/src/optim/device_store/train_chain.rs`・`train_chain/mha_train.rs`）。
  - C3 の eager の逆伝播は `crates/autodiff/src/grad.rs` の `ops.embedding_backward` を呼び、Metal では CSR カーネル（`crates/backend-metal/src/ops.rs::embedding_backward`。#4842 で導入済み・§10）を使う。
  - 行走査カーネルが効くのは、常駐部品で 1 step を組む段 2（`docs/metal-train-step-single-wait-design.md`）の経路である。
- CPU の層 0 は add で 1.01 ms 縮んだ（#5067）。fill は round のばらつき（rev1 の範囲 31.18〜34.20 ms）が大きく、差は S_pair の内側だった。

### 27.5 MLX との比（同じ日・同じ機体）

MLX 0.32.2・`~/mlx-c3/c3_bench.py`（2026-12-10 の 0.17.2 との比較と同じスクリプト）・5 round の中央値。

| MLX | ms |
| --- | --- |
| GPU step | 6.606（6.598–6.616） |
| GPU step（`mx.compile`） | 5.218（5.212–5.222） |
| CPU step | 20.099（20.082–20.438） |
| CPU step（`mx.compile`） | 21.602（21.521–21.853） |

| fandhe-ai（rev2・層 0） | ms | ÷ MLX GPU step | ÷ MLX GPU compile |
| --- | --- | --- | --- |
| Metal add | 21.804 | 3.30 | 4.18 |
| Metal fill | 23.647 | 3.58 | 4.53 |

| fandhe-ai（rev2・層 0） | ms | ÷ MLX CPU step |
| --- | --- | --- |
| CPU add | 26.709 | 1.33 |
| CPU fill | 31.839 | 1.58 |

- 0.17.2 の時点（2026-12-10 の同じ機体の計測。Metal add 28.01 ms・MLX GPU 6.58 ms）では Metal は MLX GPU の 4.26 倍だった。段 1 で 3.30 倍（add）になった。
- 残りの差は、1 step の中で完了を何度も待つ実行フロー（§23）が大きい。段 2（待ちを 1〜2 回にする）は #5045 の設計記録と #5060（§11 の判断）で扱う。

### 27.6 制約

- 機体は Mac mini（M4）1 台・1 日・5 round。M5・M4 Max・CUDA・powermetrics・Metal System Trace は測っていない。
- 段 1 の 3 件ごとの寄与と、fill が見込みを超えた理由は分けて測っていない（§27.3 の候補は未検証）。

## 28. CPU の dX 融合と Metal の relu→マスク→max 融合の後の測り直しと MLX との比（#5063・#5064）

ツリー #5038 の Phase 4（CPU）の #5072（conv 逆伝播 dX を d_col 全体を作らずスクラッチへ融合する・#5062）と、Phase 1 の残りの #5073（Metal の relu→マスク→時間方向 max を simdgroup 融合カーネル 1 dispatch にする・#5059）の前後を Mac mini で測り直し、MLX GPU・MLX CPU との比を同じ回に取り直した。段 2a（#5061）は #5060（§11 の判断）の承認待ちで未実装のため、この測り直しには入っていない。

- 条件: Apple M4（Mac mini・macOS 27.0.1）・2026-12-11 07:51〜08:40 UTC（同じ暦日の連続した作業）・T=135・batch 64・層 0 と層 a・5 round・warmup 10・計測 60 step・Metal と CPU・マスク add と fill。計測順は rev0-add → rev1-add → rev2-add → rev2-fill → rev1-fill → rev0-fill、続けて MLX（cpu と gpu を round ごとに入れ替える）。ps ゲートは run・MLX round の前後 22 回と round ごとの 60 回がすべて通り、発火・やり直しはなかった（`gate_outer.log`・`rev*/gate_rounds.log`）。
- 3 つのリビジョン:

| 記号 | sha | 内容 |
| --- | --- | --- |
| rev0 | `a2fbb2573` | §27 の記録の時点（§27 の rev2 `93beee77d` からは docs だけの差） |
| rev1 | `e809fc132` | rev0 ＋ #5072（CPU だけを変える） |
| rev2 | `882c05c79` | rev1 ＋ #5073（Metal だけを変える） |

- 測定器 `crates/facade/examples/c3_train_breakdown.rs` と `scripts/bench/framework-compare/` は 3 つで差分なし。3 つのバイナリの sha256 は互いに異なる。手順・判定規則は計測前に `remeasure-5063/PROCEDURE.txt` へ固定した（コミット `f0d35c4d7`）。
- 判定は §27 と同じ（Δ = 前 − 後、S_pair = 前後の round の範囲の大きい方。Δ > S_pair を短縮、Δ < −S_pair を悪化、それ以外を差なし。閾値なし）。CPU は rev0→rev1 が #5062 の効果で rev1→rev2 が対照、Metal は rev0→rev1 が対照で rev1→rev2 が #5059 の効果。
- hard 条件（all_finite・pad_row_zero・loss_first のリビジョン間一致・round >= 3）は全 device・mode で成立した（loss_first は 6 run・2 device とも 2.198837）。
- 出典: `docs/perf/logs/train-c3-breakdown-4701/remeasure-5063/`（`summary.txt`・`rev*-T135/`・`mlx/`）。

### 28.1 層 0 の step 時間（ms。5 round の中央値、括弧は min–max）

| device | mode | rev0 | rev1 | rev2 |
| --- | --- | --- | --- | --- |
| Metal | add | 21.489（21.373–21.506） | 21.454（21.371–21.504） | 20.834（20.775–20.884） |
| Metal | fill | 23.184（23.110–23.282） | 23.171（23.095–23.268） | 21.286（21.223–21.313） |
| CPU | add | 26.626（26.570–26.824） | 25.466（25.443–25.642） | 25.456（25.373–25.597） |
| CPU | fill | 31.996（31.579–32.255） | 33.784（28.918–34.062） | 29.837（29.362–32.667） |

### 28.2 対ごとの差と判定（層 0）

| 対 | device | mode | Δ ms | S_pair ms | 判定 |
| --- | --- | --- | --- | --- | --- |
| rev0→rev1（#5062） | CPU | add | +1.160 | 0.254 | 短縮 |
| rev0→rev1（#5062） | CPU | fill | −1.788 | 5.144 | 差なし |
| rev0→rev1 | Metal（対照） | add | +0.035 | 0.134 | 差なし |
| rev0→rev1 | Metal（対照） | fill | +0.013 | 0.173 | 差なし |
| rev1→rev2（#5059） | Metal | add | +0.620 | 0.134 | 短縮 |
| rev1→rev2（#5059） | Metal | fill | +1.885 | 0.173 | 短縮 |
| rev1→rev2 | CPU（対照） | add | +0.011 | 0.224 | 差なし |
| rev1→rev2 | CPU（対照） | fill | +3.947 | 5.144 | 差なし |

- #5062 は CPU の add を 1.16 ms（−4.4%）縮めた。層 a の逆伝播の区間は add 16.96 → 15.80 ms・fill 18.44 → 17.32 ms で、どちらの mode でも同じだけ縮んだ。
- CPU の fill は rev1・rev2 の round が 2 つに分かれ（層 0 で rev1 は 28.9〜29.3 ms と 33.8〜34.1 ms、rev2 は 29.4〜29.8 ms と 32.6〜32.7 ms）、S_pair が 5 ms を超えたので差なしになった。rev0 は層 0・層 a の 10 run とも 30.5〜32.3 ms に収まり、分かれていない。
  - 層 a では、分かれ方が `fwd_relu_mask_max`（CPU の順伝播）の round ごとの値に出ている。rev0 は 4.41〜6.08 ms、rev1 は 4.25〜4.31 ms と 8.98〜9.17 ms、rev2 は 4.58〜4.61 ms と 7.40〜10.80 ms。逆伝播の区間は各リビジョンの中で round ごとに ±0.1 ms 以内で、揺れていない。
  - `fwd_relu_mask_max` の CPU のコードは 3 つのリビジョンで同じである。それでも分かれたのは #5072 の後の rev1・rev2 だけで、#5062 の検証（PR #5072）でも前は揺れが小さく後で大きい同じ形を見ている。#5062 の間接的な影響（スレッドプール・メモリの状態など）か、日内の揺れかは分けていない。
  - 層 0 と層 a は別の run なので、層 0 の分かれ方の原因を層 a から決めることはできない。
- #5059 は Metal の add を 0.62 ms（−2.9%）、fill を 1.89 ms（−8.1%）縮めた。層 a の `fwd_relu_mask_max` は add 2.76 → 2.12 ms・fill 4.05 → 2.13 ms で、fill は add と同じ時間になった。§27.3 で fill が add より 1.81 ms 長かった差は、rev2 では 0.45 ms まで縮んだ。
- 対照の側（CPU の rev1→rev2・Metal の rev0→rev1）は 4 つとも差なしで、変更が別の device に漏れていないことと整合する。
- 層 a の Metal の `fwd_conv1d_k5`・`fwd_conv1d_k7` は rev2 で 0.03〜0.06 ms 長い（add 1.30 → 1.33・1.46 → 1.52 ms）。conv のコードは変わっておらず、層 0 の判定には影響しない大きさのため、原因は調べていない。
- 回をまたいだずれ: §27 の rev2（`93beee77d`）の Metal add は 21.804 ms、今回の rev0（docs だけの差）は 21.489 ms で、同じ日の別の回で 0.32 ms 違う。リビジョン間の比較は同じ回の値だけで行う。

### 28.3 MLX との比（同じ回・同じ機体）

MLX 0.32.2・`~/mlx-c3/c3_bench.py`（§27.5 と同じスクリプト）・5 round の中央値。

| MLX | ms |
| --- | --- |
| GPU step | 6.567（6.555–6.577） |
| GPU step（`mx.compile`） | 5.186（5.172–5.187） |
| CPU step | 20.110（20.037–20.463） |
| CPU step（`mx.compile`） | 21.561（21.525–21.599） |

| fandhe-ai（rev2・層 0） | ms | ÷ MLX GPU step | ÷ MLX GPU compile |
| --- | --- | --- | --- |
| Metal add | 20.834 | 3.17 | 4.02 |
| Metal fill | 21.286 | 3.24 | 4.10 |

| fandhe-ai（rev2・層 0） | ms | ÷ MLX CPU step | ÷ MLX CPU compile |
| --- | --- | --- | --- |
| CPU add | 25.456 | 1.27 | 1.18 |
| CPU fill | 29.837 | 1.48 | 1.38 |

- Metal は 0.17.2 の時点（2026-12-10・add 28.01 ms・MLX GPU の 4.26 倍）から add で 7.18 ms（−25.6%）縮み、MLX GPU の 3.17 倍になった（§27.5 の 3.30 倍から）。
- CPU は 0.17.2 の時点（#5036 の本文。利用側の C3 学習全体の時間で MLX CPU の 1.3 倍）と §27.5（同じハーネス・add で 1.33 倍）に対し、add は 1.27 倍（MLX CPU の step 比）になった。fill は 1.48 倍で、§28.2 の 2 つに分かれる揺れの影響を含む（揺れの少ない側の 3 round の中央値 29.495 ms では 1.47 倍）。

### 28.4 #5038 の「段階ごとの見込み」と #5036 の目安との突き合わせ

見込み・目安は推定・目標で、実測とは別の列に書く。推定で実測の穴は埋めない。

| 段 | #5038 の見込み（M4・add） | 実測（M4・add） | 出典 |
| --- | --- | --- | --- |
| 現状（0.17.2） | 28.01 ms（実測） | 28.01 ms | 2026-12-10 の計測 |
| 段 1（eager） | 未測定（#5039 の本文では 21〜22 ms の推定） | 21.838 ms（段 1 の 3 件）→ 20.834 ms（＋ #5059） | §27・本節 |
| 段 2 単独 | 19.11 ms（試作の実測） | 未実装 | #5045 の設計記録 |
| 段 1 ＋段 2a | 10.4〜11.4 ms 前後（推定） | 未実装（#5061 は #5060 の承認待ち） | — |
| 段 3 | 6〜8 ms（未承認・対象外） | 対象外 | — |

| #5036 の目安 | 実測（rev2） |
| --- | --- |
| CPU が MLX CPU の 1.3〜1.4 倍（0.17.2）→ 差の解消 | add 1.27 倍・fill 1.48 倍（MLX CPU step 比） |

- 段 1 の eager（＋ #5059）は、§27.3 の見込み（21〜22 ms）に対し、add は下回り（20.834 ms）、fill は範囲に入った（21.286 ms。§27.3 では上限を 1.65 ms 超えていた）。
- CPU の差は add で 1.3 倍を下回ったが、解消（1.0 倍）にはまだ遠い。fill は揺れの少ない側の round でも 1.47 倍である。

### 28.5 残る差と次の候補

- Metal（MLX GPU の 3.17 倍）: 残りの大半は、1 step の中で完了を何度も待つ実行フロー（§23）である。待ちを 1〜2 回にする段 2a（#5061）が次の候補で、§11 の判断（#5060。所有者）が先に要る。段 2a を入れた後の測り直しは本節に含まない。
- CPU（MLX CPU の 1.27〜1.48 倍）: rev2 の層 a（add）では逆伝播が 15.8 ms で step の 62% を占め、順伝播の conv が k3・k5・k7 の合計 6.9 ms、`fwd_relu_mask_max` が 2.1 ms である。fill は `fwd_relu_mask_max` の round ごとの揺れ（4.6〜10.8 ms）が step の揺れの大半を占める。§28.2 のとおり、揺れが #5062 の後にだけ出た理由は分けていない。
- 契約の変更（段 3。精度・決定性・tolerance の変更を伴うもの）は対象外で、所有者に戻す。

### 28.6 利用者向けの答えの材料（fandhe-edge-model#895・#5035・#5036）

ここでは材料だけを書く。#895 への投稿は所有者が行う。

- M4（Mac mini）の Metal の C3 学習 step（T=135・batch 64・add）は、0.17.2 の 28.01 ms（2026-12-10 の計測）から main（`882c05c79`）で 20.83 ms（2026-12-11）になった（−25.6%。別の日の値の比較）。MLX GPU との比は 4.26 → 3.17 倍。
- CPU の add は #5067（§27.4）と #5062（本節）で、同じ回の対の差としてそれぞれ 1.01 ms・1.16 ms 縮んだ。MLX CPU との比は 1.27 倍（add）・1.48 倍（fill）。
- M5 の値はない（#5035 の利用者の結果待ち）。M4 の比を M5 へ当てはめた推定は書かない。
- 段 2a（待ちの回数を減らす）は #5060 の判断の後で、今回の値には入っていない。

### 28.7 制約

- 機体は Mac mini（M4）1 台・1 回・5 round。M5・M4 Max・CUDA・powermetrics・Metal System Trace は測っていない。
- CPU の fill の 2 つに分かれる揺れの原因と、Metal の層 a の conv 区間の小さな増加の原因は調べていない。

## 29. 融合 Op 段 0 の測定（CPU: C1・#5086、本判定・#5089、改善後の測り直し。CUDA: #5095。Metal: #5093）

ツリー #5098 の段 0（内部 Op `Op::Conv1dReluAddMax`。設計は `docs/autodiff-conv-pool-fused-op-design.md`）の CPU を Mac mini（Apple M4）で測った。判定規則は計測前に `docs/perf/logs/train-c3-breakdown-4701/fused-pool-stage0/RULE.txt` へ固定してあり、本節はその結果の記録である。CPU の判定は「所有者の判断」の帯に入り、所有者は 2026-12-12 に段 0 を続けると決めた（29.3）。CPU は改善（#5113・#5114）の後に同じ規則で測り直し、「進む」の帯に入った（29.8）。CUDA は基準に届かず能力を外した（29.7）。Metal も基準に届かなかった（29.9）。`x` の並べ直しを 1 回にまとめた後（#5121）に CPU と Metal を測り直し、CPU は「進む」、Metal は「所有者の判断」の帯に入った（29.11）。全体のまとめと段 1 の判断材料は 29.13。実データの結果は `docs/perf/logs/train-c3-breakdown-4701/fused-pool-stage0/realdata-5096/RESULT.md`。29.1〜29.5 の条件・ログ・hard 条件は次のとおり（CPU の測定）。

- 条件: Apple M4（Mac mini）・2026-12-11・層 0・T=135・batch 64・mask add・warmup 10・計測 60 step・5 round。off と on は同じバイナリの `--fused-pool off|on`、ctrl は融合のない `d349bf233`。奇数 round は off→on→ctrl、偶数 round は ctrl→on→off。フラグの渡し方・実施記録は `PROCEDURE.txt` の末尾。
- ログ: `docs/perf/logs/train-c3-breakdown-4701/fused-pool-stage0/`（`c1-760260428/`・`cpu-9f936dfd5/`・`k1-9f936dfd5/`・`gate_outer.log`・`driver.log`・`driver.sh`・`bin-sha256.txt`）。
- hard 条件: 全 run で all_finite・pad_row_zero が true、loss_first は off・on・ctrl の 30 run すべてで 2.1988368（bit 一致）、発火 3 回/step・順伝播の戻り 0・round 5（3 以上）。ps ゲートは 60 回（run の前後）すべて通過し、取り直しは 0。

### 29.1 K1（正しさ）

| 項目 | 結果 |
| --- | --- |
| backend-cpu の parity（`--include-ignored`。SME 向けを含む） | 23 件 pass |
| backend-cpu の lib（fused） | 7 件 pass |
| autodiff（conv_pool） | 24 件 pass |
| tensor-core（conv_pool・fusion） | 8 件・72 件 pass |
| example（c3_train_breakdown の単体） | 6 件 pass |
| `--verify-fused 60`（`760260428`・`9f936dfd5`） | 両方で不一致 0・発火 3 回/step・戻り 0・逆伝播 180 回すべて疎（backend） |

K1 に当たらなかったので段 0 は止まらない。K1 の 1 回目の実行は `--include-ignored` を付けておらず（ignore の 2 件を実行しない）、採らずに取り直した（採用は上の結果）。

### 29.2 C1（`760260428`・#5086）

step 時間（µs。round ごとの値は 29.4）:

| 区分 | 中央値 | min–max |
| --- | --- | --- |
| off | 25306.9 | 25300.4–25487.4 |
| on | 18822.1 | 18790.7–18906.8 |
| ctrl | 25486.5 | 25392.0–25582.2 |

- Δ = 6484.8 µs（6.48 ms）、S_pair = 187.0 µs。off と ctrl の差は −179.6 µs で S_pair 以内。
- RULE の C1 行は「Δ >= 8.0 ms なら #5087 へ」「試作の参考値 5.58 ms を S_pair を超えて下回ったら #5087 の前に逆伝播を見直す」の 2 つだけで、5.58〜8.0 ms の帯には規定がない（本値はこの帯に入る）。
- #5087・#5088 は C1 の測定より前にマージ済みだった。そのため C1 は記録だけとし、判定には使わない。

### 29.3 本判定（`9f936dfd5`・#5089）

| 区分 | 中央値 | min–max |
| --- | --- | --- |
| off | 25494.9 | 25433.9–25611.1 |
| on | 13484.5 | 13427.5–13572.5 |
| ctrl | 25537.8 | 25440.3–25929.9 |

- Δ = 12010.4 µs（12.01 ms）、S_pair = 177.2 µs。off と ctrl の差は −42.9 µs で S_pair 以内。hard 条件は成立。
- RULE の表では 8.0 ms <= Δ < 13.0 ms の「所有者の判断」に当たる。「進む」（Δ >= 13.0 ms）には届かず、「打ち切る」（Δ < 8.0 ms）でもない。
- on の 13.48 ms は MLX CPU の 20.11 ms（§28.1・§28.3 と同じ値）より 1.49 倍速い（現行の off は 1.27 倍遅い側）。
- 見積もり（RULE が写す親 #5098 の記載。推定で判定には使わない）は段 0 の CPU 4.2〜7.2 ms（詰め物の省略あり）・Δ は約 16〜21 ms だった。実測の Δ 12.01 ms はこれより小さく、on の step は見積もりより遅い。残り 13.5 ms の内訳は 29.6。
- 所有者の判断（2026-12-12）: 段 0 を続ける。Metal（#5090〜#5092）と CUDA（#5094）の実装へ進み、並行して CPU の残り時間の内訳を測る。段 1 に進むかは含まず、Metal の結果と内訳を見てから改めて判断する。

### 29.4 round ごとの値（µs）

C1（`760260428`）:

| round | off | on | ctrl |
| --- | --- | --- | --- |
| 1 | 25300.4 | 18790.7 | 25392.0 |
| 2 | 25372.8 | 18799.8 | 25454.0 |
| 3 | 25487.4 | 18906.8 | 25582.2 |
| 4 | 25302.3 | 18839.3 | 25486.5 |
| 5 | 25306.9 | 18822.1 | 25534.7 |

本判定（`9f936dfd5`）:

| round | off | on | ctrl |
| --- | --- | --- | --- |
| 1 | 25611.1 | 13427.5 | 25929.9 |
| 2 | 25594.1 | 13558.8 | 25558.5 |
| 3 | 25433.9 | 13572.5 | 25440.3 |
| 4 | 25467.6 | 13484.5 | 25537.8 |
| 5 | 25494.9 | 13456.7 | 25450.9 |

### 29.5 制約

- 29.1〜29.4 は Mac mini（M4）1 台・1 回・5 round の CPU の値。M5 は測っていない。改善後の CPU は 29.8・29.11、Metal は 29.9・29.11、CUDA は 29.7、実データは `realdata-5096/RESULT.md`。

### 29.6 CPU の融合 on に残る時間の内訳（`9f936dfd5`・診断用）

2026-12-12 に Mac mini（Apple M4）で、本判定と同じ条件（T=135・mask add・warmup 10・計測 60 step・5 round の中央値）の層 a（区間別）と層 d（逆伝播の段別）を off／on で測った。判定には使わない。ログは `fused-pool-stage0/cpu-breakdown-9f936dfd5/`（集計は `analyze.py`）。

- 層 0 は off 25524.0・on 13504.7 µs で、本判定（25494.9・13484.5）と 0.2% 以内で一致した。層 a・層 d の step（on 13502.2・13431.7 µs）も層 0 と 1% 以内で、区間計時の上乗せは小さい。
- 事後の ps ゲートが 4 回発火し、その run は値を捨てて取り直した（`discarded-*.jsonl`）。採用した round 1 の層 a・on だけ 14969.2 µs と高い（残り 4 本は 13411.7〜13516.9）。

| 区間（µs） | off | on |
| --- | --- | --- |
| 順伝播 conv1d＋relu＋mask＋max（層 a。off は 4 区間の和） | 9096.6 | 5878.3 |
| 逆伝播 融合 Op（層 d。off は Conv2d・Max・Add・Relu の和） | 14623.1 | 5975.2 |
| 逆伝播 勾配の足し込み（accumulate_add。2 回） | 631.5 | 556.1 |
| 逆伝播 Reshape | 226.5 | 219.9 |
| 逆伝播 Embedding | 182.8 | 181.3 |
| AdamW 更新（層 a） | 244.7 | 241.9 |
| step 全体（層 a） | 25472.0 | 13502.2 |

- 順伝播と逆伝播の内訳は別の run の中央値なので、足しても step とぴったりは合わない。
- on の step の約 88% が融合 Op の順伝播と逆伝播にある。見積もり（4.2〜7.2 ms）を超えた分もこの 2 つにある。
- 次は未測定で、コードを読んだ推定。改善は #5113（逆伝播）・#5114（順伝播）で行う。
  - 逆伝播: dW は x を `C*T` 要素おきに読み、dX は空の時間位置も毎回なめる。どちらも 1 要素ずつの計算で、メモリの連続した向きに並べ替えられる。
  - 順伝播: 窓の詰め込みは 1 要素ごとに範囲を検査し、relu・mask・max も 1 要素ずつ処理する。

### 29.7 CUDA の測定（#5095・`20335eff9`）

2026-12-12 に DGX Spark（GB10）で測った。`20335eff9` は CUDA の順伝播（#5094・PR #5110。既存カーネルの合成）を含み、疎な逆伝播は参照核（ホストの 1 スレッド）を使う。

- 条件: 層 0・T=135・batch 64・mask add・release・warmup 10・計測 60 step・5 round。同じバイナリの `--fused-pool off|on` を、奇数 round は off→on、偶数 round は on→off の順に流した。
- 対照（ctrl）はない。融合のない `d349bf233` の測定用 example が `--device cuda` に対応していないため。「off と main の差が S_pair 以内」は確かめていない。
- ゲート: 各 run の前は load1 < 1.0 かつ compute-apps 0。後は自分の負荷が load1 に残るため、load1 < 20 かつ compute-apps 0 とした（実際の事後の load1 は 0.83〜1.03）。取り直しは 0。
- 正しさ: `--verify-fused 60` は不一致 0・発火 3 回/step・順伝播の戻り 0・逆伝播 180 回すべて疎（参照核）。K2 には当たっていない。
- 上の対照を除く hard 条件は成立（全 10 run で all_finite・pad_row_zero が true、loss_first は 2.1988368 で一致、発火 3 回/step・戻り 0・round 5）。

| 区分（µs） | 中央値 | min–max |
| --- | --- | --- |
| off | 46526.3 | 44946.5–46906.6 |
| on | 59662.8 | 57174.9–60358.2 |

| round | off | on |
| --- | --- | --- |
| 1 | 45158.8 | 60265.9 |
| 2 | 46663.6 | 59662.8 |
| 3 | 46526.3 | 57174.9 |
| 4 | 46906.6 | 60358.2 |
| 5 | 44946.5 | 58001.5 |

- Δ = −13136.5 µs（−13.14 ms。on の方が遅い）、S_pair = 3183.3 µs。
- 暫定の基準（Δ >= 8.0 ms かつ Δ > S_pair なら能力を残す）に届かないため、RULE の「それ以外 → `Unsupported` のまま」を適用した。CUDA の順伝播の実装（PR #5110）は取り外し、CUDA では融合入口を呼んでも eager の合成で計算する。

内訳（診断用。判定には使わない。3 round の中央値。`cuda-20335eff9/breakdown/`。この 3 round は run の前後のゲートを通していない）:

| 区間（µs） | off | on |
| --- | --- | --- |
| 順伝播 conv1d＋relu＋mask＋max（層 a。off は round ごとの 4 区間の和） | 18325.1 | 27376.9 |
| 逆伝播 融合 Op（層 d。off は round ごとの Conv2d・Max・Relu・Add の和） | 23060.2 | 26869.8 |
| 逆伝播 全体（層 d） | 27009.8 | 30499.1 |

- 逆伝播: on は CUDA に疎な逆伝播の能力がないため、ホストの 1 スレッドの参照核で計算した。off の対応する 4 つの VJP の和より約 3.8 ms 遅い。
- 順伝播: on は off より約 9.1 ms 遅い。主因は特定していない。GPU の呼び出しは off と同じ 6 つ（im2col・行列積・bias 加算・relu・mask 加算・max）で、融合しても減っていない（relu と mask 加算をまとめる CUDA の elementwise 融合は既定 OFF で、測定でも有効にしていない）。コードで確かめた on だけの処理は次の 3 つで、どれが効いているかは測っていない。
  - 入口の検査: x・w・b・mask の全要素をホストの 1 スレッドで調べる。
  - 最大値の位置の探索: 全 lane をホストの 1 スレッドで調べる。
  - 転置された x の並べ直し: off は 3 枝で 1 回の結果を共有するが、on は枝ごとに行う。
- 専用カーネルや GPU での逆伝播は本測定の対象外で、効果は分からない。

### 29.8 CPU の測り直し（`a92ca7ae3`・#5113 と #5114 の後）

29.6 の内訳を受けて、逆伝播（#5113・PR #5117）と順伝播（#5114・PR #5116）を改善した。2026-12-12 に Mac mini（Apple M4）で、29.3 と同じ条件・同じ規則（`RULE.txt`。変更なし）で測り直した。ログは `fused-pool-stage0/cpu-a92ca7ae3/`。

- K1: backend-cpu の parity 23 件・疎な逆伝播 3 件・後段 5 件・lib（fused）15 件、autodiff 24 件、tensor-core 8 件・72 件、example 6 件が pass。`--verify-fused 60` は不一致 0・発火 3 回/step・戻り 0・逆伝播 180 回すべて疎（backend）。
- hard 条件は成立（15 run すべてで all_finite・pad_row_zero が true、loss_first は 2.1988368 で一致、発火 3 回/step・戻り 0・round 5）。run の前後の ps ゲートによる取り直しは 0。
- 測定の開始前に、ゲートが自分の起動に付けた `caffeinate` を他ジョブと数えて約 50 分待った（`driver.log`）。止めてから始めたので、測定値には入っていない。

| 区分（µs） | 中央値 | min–max |
| --- | --- | --- |
| off | 25446.1 | 25409.7–25525.8 |
| on | 7849.5 | 7820.8–7880.9 |
| ctrl（`d349bf233`） | 25471.1 | 25426.0–25535.2 |

| round | off | on | ctrl |
| --- | --- | --- | --- |
| 1 | 25525.8 | 7853.0 | 25463.0 |
| 2 | 25446.1 | 7843.0 | 25535.2 |
| 3 | 25433.9 | 7849.5 | 25426.0 |
| 4 | 25484.2 | 7820.8 | 25486.4 |
| 5 | 25409.7 | 7880.9 | 25471.1 |

- Δ = 17596.6 µs（17.60 ms）、S_pair = 116.1 µs。off と ctrl の差は −25.0 µs で S_pair 以内。
- RULE の CPU の行は「進む」（Δ >= 13.0 ms かつ Δ > S_pair）に当たる。段 1 に進むかは所有者が決める（#5097）。
- on の 7.85 ms は、MLX CPU の 20.11 ms（§28.1・§28.3 と同じ値。今回は測り直していない）の 2.56 倍速い。

### 29.9 Metal の測定（#5093・`74fdf0fd6`）

`74fdf0fd6` は Metal の順伝播（#5090）と疎な逆伝播（#5091・#5092）を GPU で計算する。2026-12-12 に Mac mini（Apple M4）で、CPU と同じ条件（`--device metal`）・同じ規則で測った。ログは `fused-pool-stage0/metal-74fdf0fd6/`。

- K2 に当たらない: parity 10 件（`--include-ignored`）と backend-metal の既定のテストがすべて pass。`--verify-fused 60` は不一致 0・発火 3 回/step・戻り 0・逆伝播 180 回すべて GPU。
- hard 条件は成立（15 run すべてで all_finite・pad_row_zero が true、loss_first は 2.1988368 で一致、発火 3 回/step・戻り 0・round 5）。ps ゲートの発火は 0。

| 区分（µs） | 中央値 | min–max |
| --- | --- | --- |
| off | 20925.4 | 20846.2–20938.0 |
| on | 18834.1 | 18807.4–18863.2 |
| ctrl（`d349bf233`） | 20915.3 | 20865.5–21000.6 |

| round | off | on | ctrl |
| --- | --- | --- | --- |
| 1 | 20925.4 | 18834.1 | 20944.9 |
| 2 | 20938.0 | 18863.2 | 20886.1 |
| 3 | 20898.9 | 18812.4 | 20915.3 |
| 4 | 20927.8 | 18838.8 | 21000.6 |
| 5 | 20846.2 | 18807.4 | 20865.5 |

- Δ = 2091.3 µs（2.09 ms）、S_pair = 91.8 µs。off と ctrl の差は 10.1 µs で S_pair 以内。
- RULE の Metal の行は「打ち切る」（Δ < 3.0 ms → 能力は `Unsupported` のまま）に当たる。Metal の結果は段 1 を止める条件ではない。実装の取り外しはまだ行っていない。29.10 の無駄が見つかったため、取り外すか、直して測り直すかを所有者に確かめる。
- コマンドバッファ数は 1 step あたり off 16・on 13 で、見込み（16 → 約 13）どおり。dispatch（`encode`）は 37 → 13、完了待ちは 14 → 13。`fixed_cost_diag` のカウンタにコマンドバッファ数がないため、`MetalContext` の診断カウンタ（`__diagnostic_batch_counters_snapshot`）で数えた。表示を足した測定用の写しを使い、判定のバイナリには入れていない（`diag/cb-count.patch`）。完了待ちの回数は 1 回しか減っていない。

内訳（診断用。判定には使わない。3 round の中央値。`breakdown/`。この 3 round は run の前だけゲートを通した）:

| 区間（µs） | off | on |
| --- | --- | --- |
| step 全体（層 a） | 20886.0 | 18795.2 |
| 順伝播 conv1d＋relu＋mask＋max（層 a。off は区間ごとの中央値の和） | 6384.6 | 7519.7 |
| 逆伝播 融合 Op（層 d。off は Conv2d・Max・Add・Relu の中央値の和） | 9064.2 | 6218.7 |
| 逆伝播 Embedding（層 d） | 2127.3 | 1761.0 |
| 逆伝播 全体（層 d） | 12358.3 | 9089.3 |

- 逆伝播は約 3.3 ms 縮んだが、順伝播は約 1.1 ms 遅くなった。

### 29.10 融合 Op が `x` を何度も並べ直している（診断用）

C3 の `x` は embedding の出力を転置した view で、連続していない。融合 Op は 3 枝で同じ `x` を使うのに、枝ごと・段ごとにホストで並べ直している。`74fdf0fd6` の写しに計時を足し、Mac mini で層 0・on を 1 run（60 step）流して確かめた（`metal-74fdf0fd6/diag/`。計時の差し込みは `host-copy-patch.py`）。1 run だけの値で、計時のために 1 枝あたり 1 回余分に並べ直しているため、判定や前後比較には使わない。

1 回の並べ直しは約 0.2 ms（Metal の run で 1 step の 3 回の和 593.3 µs、CPU の run で 646.8 µs）。

| 区間（1 step の 3 枝の和・µs。60 step の中央値） | Metal | CPU |
| --- | --- | --- |
| 入口の前提検査（`precheck`。並べ直し 1 回と複製 1 回、有限性などの検査） | 1186.5 | 1339.3 |
| 順伝播の入力の用意（並べ直し 1 回と複製 1 回） | 603.8 | 未分離 |
| 逆伝播の前提検査（並べ直し 1 回） | 626.8 | 未分離 |
| 逆伝播の入力の用意（並べ直し 1 回） | 530.8 | 未分離 |
| 合計 | 2947.9 | — |

- コードで数えると、`x` の並べ直しと複製は Metal で 1 枝 6 回（1 step 18 回）、CPU で 1 枝 4 回（1 step 12 回）ある。結果は毎回同じで、必要なのは 1 step に 1 回である。
- Metal の on には、ほかに順伝播の GPU 時間が 3 枝で約 4.2 ms、逆伝播が約 3.4 ms ある（同じ run のコマンドバッファの GPU 区間。枝との対応は並び順からの推定）。並べ直しをなくしても、この部分は残る。
- 並べ直しを 1 回にまとめれば、Metal は最大で約 2.7 ms、CPU は約 2 ms 縮む見込み（いずれも推定。測っていない）。値を変えない変更なので、等級 1 の契約には影響しない見込みである。

### 29.11 `x` の並べ直しをまとめた後の測り直し（`fcb0bf7bf`・#5121）

29.10 の無駄を #5121（PR #5122）でなくした。`x` を入口で 1 回だけ連続にし、3 枝と疎な逆伝播で共有する。2026-12-12 に Mac mini（Apple M4）で、29.8・29.9 と同じ条件・同じ規則（`RULE.txt`。変更なし）で CPU、Metal の順に測り直した。ログは `fused-pool-stage0/cpu-fcb0bf7bf/`・`metal-fcb0bf7bf/`。

- K1（CPU）: backend-cpu の parity 23 件・疎な逆伝播 3 件・後段 5 件・lib（fused）15 件、autodiff 25 件、tensor-core 8 件・72 件、example 6 件が pass。K2（Metal）に当たらない: parity 10 件と backend-metal の既定のテストが pass。`--verify-fused 60` は CPU・Metal とも不一致 0・発火 3 回/step・戻り 0・逆伝播 180 回すべて疎（backend）。
- hard 条件は成立（CPU・Metal の各 15 run すべてで all_finite・pad_row_zero が true、loss_first は 2.1988368 で一致、発火 3 回/step・戻り 0・round 5）。ps ゲートの発火と取り直しは 0。

| 区分（µs） | CPU 中央値 | CPU min–max | Metal 中央値 | Metal min–max |
| --- | --- | --- | --- | --- |
| off | 25468.2 | 25411.4–25590.4 | 20900.5 | 20868.5–20934.3 |
| on | 5549.8 | 5522.4–5560.7 | 16202.0 | 16167.9–16239.3 |
| ctrl（`d349bf233`） | 25427.9 | 25407.7–25589.7 | 20905.1 | 20876.7–20962.9 |

| round | CPU off | CPU on | CPU ctrl | Metal off | Metal on | Metal ctrl |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 25411.4 | 5560.7 | 25589.7 | 20900.5 | 16199.2 | 20876.7 |
| 2 | 25438.0 | 5522.6 | 25411.2 | 20924.7 | 16202.0 | 20913.5 |
| 3 | 25503.0 | 5555.2 | 25427.9 | 20934.3 | 16225.4 | 20962.9 |
| 4 | 25590.4 | 5522.4 | 25433.2 | 20868.5 | 16167.9 | 20902.2 |
| 5 | 25468.2 | 5549.8 | 25407.7 | 20870.7 | 16239.3 | 20905.1 |

| 対象 | Δ | S_pair | off と ctrl の差 | RULE の判定 |
| --- | --- | --- | --- | --- |
| CPU | 19918.4 µs（19.92 ms） | 179.0 | 40.3 | 進む（Δ >= 13.0 ms かつ Δ > S_pair） |
| Metal | 4698.5 µs（4.70 ms） | 71.4 | −4.6 | 所有者の判断（3.0 <= Δ < 6.0） |

- on は 29.8・29.9 の値（別のビルド・同じ日）から、CPU が 7849.5 → 5549.8 µs、Metal が 18834.1 → 16202.0 µs になった。
- Metal のコマンドバッファ数は 1 step あたり off 16・on 13、dispatch（`encode`）は 37・13、完了待ちは 14・13 で、29.9 と同じ。

Metal の内訳（診断用。判定には使わない。3 round の中央値。`metal-fcb0bf7bf/breakdown/`。この 3 round は run の前だけゲートを通した）:

| 区間（µs） | off | on |
| --- | --- | --- |
| step 全体（層 a） | 20871.2 | 16245.4 |
| 順伝播 conv1d＋relu＋mask＋max（層 a。off は区間ごとの中央値の和） | 6332.2 | 6046.8 |
| 逆伝播 融合 Op（層 d。off は Conv2d・Max・Add・Relu の中央値の和） | 9042.9 | 5128.7 |
| 逆伝播 Embedding（層 d） | 2120.8 | 1769.2 |
| 逆伝播 全体（層 d） | 12351.7 | 8080.3 |

- 29.9 で off より約 1.1 ms 遅かった順伝播は、off より約 0.3 ms 速くなった。Δ の大半は逆伝播の短縮である。

### 29.12 MLX との比と、on に残る時間（参考値・`fcb0bf7bf`）

判定には使わない。29.11 の後の同じ日に、融合 on の fandhe-ai（層 0）と MLX 0.32.2 を同じ round の中で交互に 5 round 測った（奇数 round は fandhe-ai → MLX、偶数 round は MLX → fandhe-ai。round の前後に ps ゲート。発火 0）。MLX 側は §28.3 と同じスクリプト。ログは `fused-pool-stage0/ref-mlx-fcb0bf7bf/`。

| 測定 | ms（min–max） |
| --- | --- |
| fandhe-ai CPU（融合 on） | 5.531（5.513–5.539） |
| fandhe-ai Metal（融合 on） | 16.340（16.261–16.375） |
| MLX CPU step | 20.108（20.058–20.385） |
| MLX CPU step（`mx.compile`） | 21.497（21.466–21.540） |
| MLX GPU step | 6.561（6.545–6.596） |
| MLX GPU step（`mx.compile`） | 5.205（5.193–5.210） |

- fandhe-ai の CPU（融合 on）は、MLX CPU の step の 3.64 倍速い。MLX GPU の step より 1.19 倍速く、`mx.compile` 付きの MLX GPU より 1.06 倍遅い。
- fandhe-ai の Metal（融合 on）は、MLX GPU の step の 2.49 倍、`mx.compile` 付きの 3.14 倍の時間がかかる。
- この比は、fandhe-ai 側だけが 4 演算を 1 つの Op にまとめ、mask の詰め物位置を省き、逆伝播を疎に計算している前提の値である。MLX 側は普通の書き方のままで、同じ書き換えを手で入れれば MLX も速くなりうる（測っていない）。
- この on は非公開の入口を使う測定用 example の値で、公開 API の利用者はまだ使えない。

CPU の on に残る時間（層 a・d。5 round の中央値。`ref-mlx-fcb0bf7bf/breakdown/`）:

| 区間（µs） | on |
| --- | --- |
| step 全体（層 a） | 5549.2 |
| 順伝播 融合 Op（層 a） | 2194.1 |
| 逆伝播 融合 Op（層 d） | 1742.6 |
| 逆伝播 勾配の足し込み（accumulate_add。2 回・層 d） | 556.4 |
| 逆伝播 Reshape（層 d） | 240.3 |
| AdamW 更新（層 a） | 229.7 |
| 逆伝播 Embedding（層 d） | 180.3 |
| 順伝播 Embedding・cat・dropout・Linear の和（層 a） | 278.5 |

- 融合 Op が step の約 71%、それ以外が約 1.6 ms である（層 a と層 d は別の run なので概算）。
- Metal の on には、13 回の完了待ちを伴うコマンドバッファ 13 個が残る。固定費は計画時の見積もりで 3.9〜4.9 ms（推定。今回は分離して測っていない）。待ちの回数を減らすのは段 2a（#5061）の範囲で、段 0 では扱わない。

### 29.13 段 0 のまとめと段 1 の判断材料（#5097）

判断は所有者が行う。ここでは材料だけを書く。

| 対象 | Δ | RULE の判定 | 出典 |
| --- | --- | --- | --- |
| CPU（Apple M4） | 19.92 ms（25.47 → 5.55） | 進む | 29.11 |
| Metal（Apple M4） | 4.70 ms（20.90 → 16.20） | 所有者の判断 | 29.11 |
| CUDA（DGX Spark GB10） | −13.14 ms（46.53 → 59.66） | `Unsupported` のまま（能力は取り外し済み） | 29.7 |
| 実データ（CPU・5040 呼び出し） | 疎な逆伝播 100% | 進む（90% 以上） | `realdata-5096/RESULT.md` |

- 段 1 に進む条件（CPU が「進む」）は満たした。Metal は条件ではなく、段 1 の対象に含めるかを別に決める。
- 段 1 の案: 4 演算（conv1d・relu・マスク加算・時間方向 max）の複合演算を `Var` のメソッド 1 つとして公開する（`facade` からは `Var` の再エクスポートで届く）。`Var::scaled_dot_product_attention` は専用の Op を持たず既存カーネルの合成だけなので、FUSE-6 に対する前例としては弱い（所有者は FUSE-6 に当たらないと読んだ。理由と反対側の読みは `docs/autodiff-conv1d-relu-masked-max-decision.md` §2）。使えない形・backend（CUDA など）では同じ結果を通常の合成で返す。結果は同じ backend の通常の合成と bit 一致する（等級 1 のまま）。

段 1 に要る承認:

| 項目 | 内容 |
| --- | --- |
| 公開 API の追加 | `Var` の公開メソッド 1 つ（`facade` の公開面に入る）。名前・引数（mask の形、stride などの対応範囲）は段 1 の計画で決める |
| 旧 REQ-12（FUSE-6）との整合 | FUSE-6 は利用者が融合を直接制御する API を出さないと定める。複合演算の公開はこれに当たらないという読みでよいか |
| Metal の扱い | 残して段 1 の対象に含めるか、外すか |
| crates.io への公開 | 次のリリースに含めるか（リリースそのものの承認は別） |

承認を求めないもの（今のまま）: CUDA の専用カーネル（新しい unsafe が要る）、事前合成（B4）、段 2a（#5061）、許容誤差の変更、依存の追加。

## 30. 融合 Op 段 1（公開メソッド `conv1d_relu_masked_max`）の測定（#5130・`c09c9d084`）

2026-12-12 に、公開メソッド `Var::conv1d_relu_masked_max`（#5127）を Mac mini（Apple M4）と DGX Spark（GB10）で測った。判定規則は測定前に固定した `fused-pool-stage1/RULE.txt` で、測定後に変えていない。4 行すべて合格した。

条件は §29.11 と同じ（層 0・系列長 135・バッチ 64・mask 加算・release・暖機 10・60 step・5 round の中央値。順序は奇数 round と偶数 round で逆）。経路は同じバイナリの引数で切り替える。

- 通常の合成（`--fused-pool off`）: conv1d → relu → マスク加算 → max
- 段 0 の入口（`on`）: 非公開の `__conv1d_relu_add_max`
- 公開メソッド（`public`）: bool の mask を渡して `conv1d_relu_masked_max` を呼ぶ
- 対照: 融合 Op を入れる前の `d349bf233` の通常の合成（CPU・Metal の C3 の形だけ）

ログは `fused-pool-stage1/` の `cpu-c09c9d084/`・`metal-c09c9d084/`・`metal124-c09c9d084/`・`cuda-c09c9d084/`、driver とゲートの記録は `mac-run-c09c9d084/`・`cuda-run-c09c9d084/`、集計は `judge.py` の出力 `judge.txt`。

### 30.1 正しさ

測定の前に、同じ版で確かめた。

- テスト: Mac mini で backend-cpu の 27 件（parity 23・能力の問い合わせ 2・公開メソッド 2）、backend-metal の parity 11 件、facade の 3 件（CPU 2・Metal 1）、測定プログラムの 11 件、DGX Spark で facade の 3 件（CPU 2・CUDA 1）が pass（`tests.txt`）。
- `--fused-pool public --verify-fused 60`: 通常の合成・段 0 の入口・公開メソッドの loss・勾配・更新後パラメータを `to_bits` で比べ、CPU・Metal・Metal の融合できない形・CUDA のすべてで不一致 0（`verify-summary.jsonl`）。
- hard 条件は全行で成立（全 run で all_finite・pad_row_zero が true、loss_first は行の中の全経路で bit 一致、round 5）。ゲートの発火と取り直しは 2 台とも 0。

### 30.2 結果と判定

| 対象 | 公開メソッド（µs） | 比べる経路（µs） | 差 | S_pair | 融合／合成へ（回/step） | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| CPU | 5545.8（5531.5–5568.2） | 段 0 の入口 5520.0（5506.8–5558.5） | +25.8 | 51.7 | 3／0 | 合格 |
| Metal | 16232.5（16216.3–16253.7） | 段 0 の入口 16228.9（16176.7–16248.5） | +3.6 | 71.8 | 3／0 | 合格 |
| Metal（融合できない形・出力チャネル 124） | 23478.6（23404.1–23496.2） | 通常の合成 23446.1（23424.0–23512.9） | +32.5 | 92.1 | 0／3 | 合格 |
| CUDA | 47509.8（45304.9–50227.6） | 通常の合成 47024.8（46200.1–53689.3） | +485.0 | 7489.2 | 0／3 | 合格 |

差は「公開メソッド − 比べる経路」の中央値の差（正なら公開メソッドが遅い）、括弧は min–max。合格は「S_pair を超えて遅くない」。

対照との比較（通常の合成が、融合 Op を入れる前から変わっていないことの確認）:

| 対象 | 通常の合成（µs） | 対照（µs） | 差 | 許す幅 |
| --- | --- | --- | --- | --- |
| CPU | 25379.6（25360.6–25466.0） | 25435.9（25406.4–25520.2） | −56.3 | 113.8 |
| Metal | 20899.1（20819.1–20973.2） | 20915.2（20838.3–20965.6） | −16.1 | 154.1 |

通常の書き方から公開メソッドへ書き換えたときの step 全体の時間:

| 対象 | 通常の合成 | 公開メソッド | 比 |
| --- | --- | --- | --- |
| CPU（Apple M4） | 25.38 ms | 5.55 ms | 4.58 倍速い |
| Metal（Apple M4） | 20.90 ms | 16.23 ms | 1.29 倍速い |
| CUDA（DGX Spark GB10） | 47.02 ms | 47.51 ms | 差は round のばらつきの中 |

### 30.3 round ごとの値（µs）

| round | CPU off | CPU on | CPU public | CPU ctrl | Metal off | Metal on | Metal public | Metal ctrl |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 25372.6 | 5520.0 | 5535.8 | 25435.9 | 20899.1 | 16248.5 | 16249.5 | 20899.7 |
| 2 | 25360.6 | 5510.0 | 5531.5 | 25434.9 | 20822.0 | 16228.9 | 16253.7 | 20838.3 |
| 3 | 25379.6 | 5558.5 | 5547.1 | 25479.6 | 20819.1 | 16202.5 | 16217.0 | 20915.2 |
| 4 | 25466.0 | 5506.8 | 5568.2 | 25406.4 | 20948.3 | 16243.9 | 16216.3 | 20949.1 |
| 5 | 25429.1 | 5546.5 | 5545.8 | 25520.2 | 20973.2 | 16176.7 | 16232.5 | 20965.6 |

| round | Metal 124 off | Metal 124 public | CUDA off | CUDA public |
| --- | --- | --- | --- | --- |
| 1 | 23512.9 | 23486.5 | 46689.4 | 48387.5 |
| 2 | 23445.7 | 23410.9 | 53689.3 | 45886.2 |
| 3 | 23446.1 | 23404.1 | 47845.2 | 50227.6 |
| 4 | 23447.4 | 23478.6 | 46200.1 | 45304.9 |
| 5 | 23424.0 | 23496.2 | 47024.8 | 47509.8 |

### 30.4 制約

- CUDA は round のばらつきが大きく（S_pair 7.49 ms は step の約 16%）、この測定で分かるのは「それを超える遅れはない」ことまでで、小さな遅れの有無は分からない。融合できない形で通る処理は Metal の出力チャネル 124 と同じ（能力を問い合わせて通常の合成へ進む）で、そちらの差は +32.5 µs（ばらつきの中）だった。
- CUDA は公開メソッドを使っても速くならない。融合の能力を持たず、通常の合成で計算する（§29.7）。
- 値は C3 の形（conv 64 → 128・カーネル 3／5／7・有効位置の後ろに詰め物がある mask）の学習 1 step 全体のもので、別の形やモデルの速さは測っていない。
- 公開メソッドを含む版は crates.io に公開していない。

## 31. CPU の fill の step が実行ごとに 2 つに分かれる原因（#5075）

§28.2 で原因を残した揺れ（#5072 の後の `e809fc132` だけ、CPU・fill の step が約 29 ms と約 34 ms に分かれる）を調べた。

**原因は relu のカーネルの作業用バッファのキャッシュラインの奪い合い（false sharing）とみられる。** バッファの間隔だけを広げた版では、遅い回が 20 回中 7 回から 0 回になった（§31.4）。製品コードはこの調査では変えていない。

条件は Mac mini（Apple M4・macOS 27.0.1・rustc 1.100.0）、2026-12-12、CPU・mask fill・T=135・warmup 10・計測 60 step。同じ回の中で 2 つの版を交互に測り、hw-lock を全体で持ち、各 run の前に ps ゲートを通した（次の run の前のゲートが後ろの確認を兼ねる）。データ・driver・診断用のパッチは `docs/perf/logs/train-c3-breakdown-4701/fill-bimodal-5075/`（1 行が 1 run）。

### 31.1 再現（5 round・`e1-reproduce.jsonl`）

| 層 | 版 | step の中央値（min–max） ms |
| --- | --- | --- |
| 0 | `a2fbb2573`（#5072 の前） | 31.94（31.65–35.50） |
| 0 | `e809fc132`（#5072 の後） | 29.12（28.84–34.02） |
| a | `a2fbb2573` | 31.91（30.59–32.10） |
| a | `e809fc132` | 28.85（28.80–29.10） |

- `e809fc132` の層 0 の round 3 が 34.02 ms で、§28.2 の遅い側（33.8〜34.1 ms）と合う。5 round では 10 run 中 1 回しか出なかったので、次から 20 round にした。
- `a2fbb2573` の層 0 の round 3（35.50 ms）は Spotlight の索引処理と重なったので、揺れの根拠に使わない。

### 31.2 遅い回で増えるのはサイクルだけ（20 round・層 a・`e2-counters.jsonl`）

`/usr/bin/time -l` の値を並べた。遅い回は `fwd_relu_mask_max` が 6.5 ms を超えた run とする（値は 4.9 ms 以下と 9.0 ms 以上に分かれ、間に run はない）。

| `e809fc132` | 回数 | step ms | `fwd_relu_mask_max` ms | 逆伝播 ms | 命令数 G | サイクル G | page reclaims |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 速い回 | 13 | 29.19 | 4.30 | 17.32 | 211.54 | 50.64 | 11464 |
| 遅い回 | 7 | 34.15 | 9.14 | 17.35 | 211.63 | 61.06 | 11462 |

命令数と page reclaims は同じで、サイクルだけが約 21% 多い。メモリの確保し直しや余分な計算ではなく、待ちが増えている。

### 31.3 伸びるのは relu を含む部分だけ（20 round・層 a・`e4-stage-memory.jsonl`）

`masked_fill` と `max` の時間とバッファの番地をメモリに記録し、終了時に書き出す診断版で測った。「relu ほか」は、`masked_fill` の呼び出しから `amax` の終わりまでの時間から `masked_fill` と `max` のカーネルを引いた残りで、遅延していた relu の計算と mask の `bool → f32` の変換などを含む。値は 3 つの conv の合計（1 step あたり・ms）。

| `e809fc132` | 回数 | step | relu ほか | `masked_fill` | `max` |
| --- | --- | --- | --- | --- | --- |
| 速い回 | 12 | 29.48 | 2.35（2.30–2.37） | 0.88 | 1.32 |
| 遅い回 | 8 | 32.53 | 5.44（4.57–8.22） | 0.88 | 1.33 |

- `masked_fill` の入力・出力・mask のバッファの相対位置は 40 run すべてで同じ並びだった。大きなバッファの配置は遅い回の原因ではない。
- `a2fbb2573` の round 10（35.51 ms）は、測定中に Spotlight と別のプロセスが動いていたので除いた。残りの 19 回に遅い回はない。
- 同じ記録を毎回 stderr へ書き出す版（`e3-stage-stderr.jsonl`）では、2 つの版の 40 run に遅い回が 1 回も出なかった。観測の仕方で現象が消えるので、この段を計測するときは書き出しを挟まない。

### 31.4 原因の確認（20 round・層 a・`e5-regs-padding.jsonl`）

CPU の relu は、融合 elementwise の実行器 `run_fused_elementwise`（`crates/backend-cpu/src/fused_elementwise.rs`）を通る。この実行器は 4096 要素のチャンクごとに `vec![0.0f32; ops.len()]` の作業用バッファ（`regs`）を確保し、1 要素ごとに読み書きする。relu だけの連鎖では 8 バイトしかないので、別のスレッドの `regs` が同じキャッシュライン（M4 は 128 バイト）に載りうる。

`regs` の長さを `ops.len().max(64)`（256 バイト以上）にしただけの版（`e809pad`）と比べた。

| 版 | 遅い回 | step の中央値（min–max） ms | `fwd_relu_mask_max` の中央値（min–max） ms |
| --- | --- | --- | --- |
| `e809fc132` | 7／20 | 29.23（28.85–34.19） | 4.30（3.98–9.32） |
| `e809pad` | 0／20 | 28.93（28.85–29.08） | 4.05（4.02–4.09） |

- 遅い回がなくなり、速い回どうしの小さな差（3.98〜4.35 ms）も消えた。命令数は同じ（211.6 G と 211.5 G）。
- 変えたのは `regs` の間隔だけなので、揺れの原因は `regs` の配置にある。false sharing という機構は、この結果・サイクルだけの増加・コードの構造からの判断で、キャッシュの一貫性のカウンタは読んでいない。

### 31.5 分かっていないことと、直し方

- **#5072 の後だけに出た理由は未検証。** `a2fbb2573` にも `fwd_relu_mask_max` が 4.6〜4.7 ms の回と 5.6〜6.3 ms の回があり（§31.2 の測定）、同じ原因の可能性があるが、`regs` を広げた版では測っていない。#5072 は逆伝播の一時バッファの確保を減らしたので、小さなバッファの並び方が変わったことが候補になる。
- main（`01cb48bb0`）の `fused_elementwise.rs` は `e809fc132` と同じなので、同じ揺れが起こりうる。main での頻度は §31.6 で測った（20 回中 0 回）。
- add で分かれない理由も調べていない。公開メソッド `conv1d_relu_masked_max` の CPU の融合経路はこの実行器を通らない。
- 直し方: `regs` をスレッドごとに別のキャッシュラインへ置く（上の 1 行か、スタック上の配列か、スレッドごとの使い回し）。計算の式と順序は変わらず、契約（丸め・結合順）に触れない。実装は #5141（§31.6）。

### 31.6 直した版の確認（#5141・20 round・層 a）

`regs` の末尾に 128 バイトの使わない余白を足した（`ops.len() + REGS_PAD`。並列経路だけ）。§31.4 の `ops.len().max(64)` と違い、64 演算以上の連鎖でも使う領域どうしが 1 ライン以上離れる。遅い回の判定は §31.2 と同じ。データの `rev` は、`base` が main、`fix` が main + 修正、`e809fix32` が `e809fc132` + 修正。

**遅い回が出る `e809fc132` に当てると、遅い回はなくなった**（`e7-fix-on-e809.jsonl`・fill）。

| 版 | 遅い回 | step の中央値（min–max） ms | `fwd_relu_mask_max` の中央値（min–max） ms | サイクル G |
| --- | --- | --- | --- | --- |
| `e809fc132` | 5／20 | 29.22（28.83–34.88） | 4.31（3.99–9.55） | 50.76 |
| `e809fc132` + 修正 | 0／20 | 28.94（28.87–29.43） | 4.06（4.04–4.28） | 49.99 |

**main（`01cb48bb0`）では、直す前から遅い回が出なかった**（`e6-main-fix.jsonl`）。修正で main の中央値は変わらない。

| mask | 版 | 遅い回 | step の中央値（min–max） ms | `fwd_relu_mask_max` の中央値（min–max） ms | サイクル G |
| --- | --- | --- | --- | --- | --- |
| fill | main | 0／20 | 29.02（28.96–29.19） | 4.15（4.12–4.18） | 50.18 |
| fill | main + 修正 | 0／20 | 29.05（28.97–29.20） | 4.17（4.14–4.19） | 50.19 |
| add | main | 0／20 | 25.47（25.36–25.66） | 2.14（2.11–2.18） | 45.87 |
| add | main + 修正 | 0／20 | 25.45（25.40–25.58） | 2.14（2.12–2.16） | 45.82 |

- この修正は再発を防ぐもので、main の高速化ではない。揺れはバッファの並び方で出たり消えたりするため、実行器が同じ main でも、ほかの変更で再び出うる。
- main で出ない理由は調べていない。
- 両方の表とも、loss は版によらず一致した。
- main の round 1 は、測定機の状態を見る操作と重なった。round 1 を除いても、遅い回の数は同じで、中央値の差は 0.01 ms 以内。

## 32. 0.18.0 の Metal の GPU 稼働と、段 2a の見送り（#5060）

段 2a（記録と再生で 1 step の完了待ちを 2 回にする。`docs/metal-train-step-single-wait-design.md` §9.2）に着手するかを決めるため、v0.18.0（`be9a4ffd6`）の公開メソッド `conv1d_relu_masked_max` の経路で、GPU が動いている時間を測った。

**結論: 段 2a は見送る（所有者判断・2026-12-13）。** Apple M4 では GPU 稼働だけで 1 step 9.17 ms かかり、CPU の公開メソッドの 1 step 5.55 ms（§30.2）を超える。待ちとホストの処理をすべてなくしても CPU より速くならない。

条件は Mac mini（Apple M4・macOS 27.0.1）、2026-12-12、T=135・batch 64・層 0・mask add・warmup 10・計測 40 step。Metal System Trace（Thread Activity なし）を、新しい経路（public）と通常の合成（off）で交互に 6 回ずつ記録した。判定規則は測定前に固定し（`RULE.txt`）、測定後に変えていない。12 回とも有効条件を満たした（intact 40/40、周期と step の実測の差は 0.7% 以内、`all_finite`・`pad_row_zero` は true、`loss_first` は全 run で一致）。規則・driver・データ・集計は `docs/perf/logs/train-c3-breakdown-4701/gpu-busy-5060/`。

### 32.1 結果（6 run の中央値と min–max・ms）

| 1 step | public | off |
| --- | --- | --- |
| 周期 | 16.66（16.38–17.03） | 21.58（21.37–21.79） |
| GPU 稼働（重なりを除く） | **9.17（9.13–9.22）** | 10.04（10.02–10.06） |
| GPU の空き | 7.53（7.23–7.80） | 11.52（11.31–11.70） |
| cb の数 | 13 | 16 |
| トレースなしの step（60 step・3 run） | 16.20（16.16–16.26） | 20.81（20.75–20.86） |

- 判定: public の GPU 稼働 9.17 ms は、規則の境目 5.55 ms を超える（「M4 では着手を勧めない」）。
- 段 2a で減らせるのは最大でも GPU の空きの約 7.5 ms で、待ちが 2 回残る分だけこれより小さい。
- MLX GPU の 1 step（6.56 ms・§29）より GPU 稼働だけで長い。M4 の Metal をさらに速くするには、待ち方ではなくカーネルの GPU 時間を減らす必要がある。
- public の GPU 稼働の内訳は、融合 Op の順伝播 3 本が約 4.2 ms、逆伝播 3 本が約 3.4 ms、embedding の逆伝播が約 1.2 ms・順伝播が約 0.3 ms。cb の並び順と時間から割り当てた推定で、ラベルでは確かめていない。

### 32.2 制約

- 「待ち方を変えても GPU 稼働は縮まない」を前提にしている。根拠は 0.17.2 のカーネルを使った試作（eager 17.41 ms と、1 cb にまとめた 17.61 ms。設計記録 §2.1）で、0.18.0 の経路では確かめていない。結論が変わるには、GPU 稼働が約 4 割縮む必要がある。
- M4 だけの結果で、ほかの機体（M5 など）には当てはめない。
- CPU の 5.55 ms は §30 の値で、今回は測り直していない。
- 見直すのは、カーネルの改善で GPU 稼働が CPU の step を下回る見込みが立ったとき、または GPU の比率が違う機体での実測が得られたとき。

## 33. #5147・#5148 の後の Metal の GPU 時間（カーネル別、#5149）

Phase 8 の残りの改善（#5150〜#5153）に進むかを決めるため、main `82d8610a8`（#5147 の順伝播の展開と #5148 の padding 行の加算の省略を含む）で、公開メソッド `conv1d_relu_masked_max` の経路の GPU 時間をカーネル別に測った。

**結論: #5150（dX）・#5151（dW + db）・#5152（融合順伝播）は、対象が 1 step あたり 0.5 ms 以上で進む。#5153 は割合を記録するだけで、#5150・#5151 の後に判断する。** 進む基準（対象カーネルの GPU 時間の合計が 0.5 ms 以上。2026-12-13 ユーザー決定）と、#5153 は割合の記録だけにすることは、測定前に `RULE.txt` に固定した。

条件は Mac mini（Apple M4）、2026-12-13、T=135・batch 64・層 0・mask add・public。

- 実 step: Metal System Trace（Thread Activity なし・warmup 10・計測 40 step）を 6 回記録した。6 回とも有効条件を満たした（intact 39〜40、周期と step の実測の差は 0.3% 以内、`all_finite`・`pad_row_zero` は true、`loss_first` は全 run で一致、cb は 13 個/step）。
- dX・dW・db は実 step では 1 つの cb（1 エンコーダ・3 dispatch）に入っていて分けられない。そこで、診断用のプローブ `kernel_probe_5149.rs`（リポジトリの `crates/` には入れていない）で、`conv1d_relu_add_max_backward` を `need` を 1 つずつ立てて単独で呼び、同じトレースで cb ごとの GPU 時間を読んだ。
  - 入力は `c3_train_breakdown` と同じ乱数・初期化・バッチ。`arg` は同じ `x`・`w` の順伝播の実出力。
- 規則・driver・データ・集計は `docs/perf/logs/train-c3-breakdown-4701/kernel-gpu-5149/`。トレースの原本は残していない。

### 33.1 結果（1 step あたり・ms）

| カーネル | GPU 時間 | GPU 稼働比 | 出典 |
| --- | --- | --- | --- |
| 融合順伝播 k=3・5・7 | 0.49・0.77・0.96（計 **2.22**） | 35.7% | 実 step の cb |
| 疎な逆伝播 dX k=3・5・7 | 0.42・0.69・0.95（計 **2.06**） | 33.1% | プローブ |
| 疎な逆伝播 dW k=3・5・7 | 0.25・0.39・0.56（計 **1.20**） | 19.3% | プローブ |
| 疎な逆伝播 db k=3・5・7 | 0.06・0.06・0.06（計 **0.17**） | 2.8% | プローブ |
| embedding 逆伝播 | **0.31** | 4.9% | 実 step の cb |
| embedding 順伝播 | **0.29** | 4.7% | 実 step の cb（対応は推定） |
| ほか 5 個の cb | 0.03 | 0.5% | 実 step の cb |
| GPU 稼働（13 cb の和） | **6.22**（6.18–6.22） | 100% | 実 step |

行の合計は 6.28 ms で、GPU 稼働より約 1% 多い。プローブの値が実 step の cb より約 1% 大きいため（33.1 の照合）。

- 実 step の値は 6 run の中央値、プローブの値は 3 run の中央値。
- 周期は記録ありで 13.86 ms、記録なし（60 step・3 run）で 13.18 ms（13.13–13.19）。GPU 稼働は §32 の 9.17 ms から 2.95 ms 縮んだ。
- 逆伝播の cb は k=7・5・3 の順に 1.54・1.12・0.71 ms で、§32 と同じ。

照合（`RULE.txt` の (a)(b)。どちらも 10% 以内なら dX・dW・db の値をそのまま使う）:

| k | プローブの 3 本同時 | 実 step の逆伝播の cb | (a) 差 | dX+dW+db | (b) 差 |
| --- | --- | --- | --- | --- | --- |
| 3 | 0.718 | 0.709 | +1.2% | 0.729 | +1.5% |
| 5 | 1.127 | 1.119 | +0.8% | 1.136 | +0.8% |
| 7 | 1.556 | 1.541 | +1.0% | 1.566 | +0.6% |

プローブの順伝播（0.49・0.77・0.96 ms）も、実 step の cb と 1% 以内で一致した。

### 33.2 後続の issue の判断

| issue | 対象 | GPU 時間 | 判断 |
| --- | --- | --- | --- |
| #5150 | dX | 2.06 | 進む |
| #5151 | dW + db | 1.37 | 進む |
| #5152 | 融合順伝播 | 2.22 | 進む |
| #5153 | dX・dW・db・embedding 逆伝播（soft-f64 の加算を使う経路） | 3.74（カーネル全体の時間で、加算の分ではない） | 割合の記録だけ。#5150・#5151 の後の配置に重ねて測ってから判断する |

各 issue の「速くならなければ採用せず閉じる」の検査は別にある。この判断はそれを置き換えない。

### 33.3 位置とカーネルの対応の確かめ方

- 実 step の cb の並びは、逆伝播 k=7・5・3 → embedding 逆伝播 → embedding 順伝播 → 融合順伝播 k=3・5・7 → 小さな cb 5 個の順。step の区切りの回転により、逆伝播が先頭に来る。
- §32（v0.18.0）から縮んだ位置は 2 つ。
  - 4 番目（1.22 → 0.31 ms）を embedding 逆伝播とした（#5148）。
  - 6〜8 番目（0.91・1.43・1.91 → 0.49・0.77・0.96 ms）を融合順伝播 k=3・5・7 とした（#5147）。
- 1〜3 番目は、プローブの 3 本同時と 1% 以内で合う。
- 5 番目（0.29 ms）は、残りから embedding 順伝播と推定した。ラベルでは確かめていない。

### 33.4 制約

- **プローブの測り直し**:
  - 1 回目（ブロックの間に 100 ms 休む）と 2 回目（休止 100 ms と 0 ms）は、同じカーネルの GPU 時間がブロックごとに約 1.0・0.68・0.5 の 3 つの水準に分かれ、run の間で揃わなかった。GPU のクロックの状態の違いとみている。
  - 3 回目は、休止をなくし、先に順伝播を 1500 回流してから測った。3 run とも k ごとの値が揃い、照合 (a)(b) も通った。
  - 規則に後から足した変更は `RULE.txt` の末尾に書いた。進む基準と照合の条件は変えていない。
- プローブの入力は実 step と同じではない。
  - 上流勾配 `g` は、損失の勾配を全結合の重みで戻した近似で、dropout のマスクも別物。
  - conv の重みは学習前の初期値。
  - 影響を受けやすいのは dX（当たり表の形）だが、3 本同時の照合は 1% 以内で合っている。
- **値の扱い**: M4 だけの結果。値は `82d8610a8` の時点のもので、未マージの試作の A/B（16.21 → 13.14 ms など）とは比べない。

## 34. Phase 8 の後の C3 学習 step の測り直しと MLX との比、GPU 稼働（#5154）

Phase 8（#5146。#5147〜#5153）の Metal カーネル高速化を入れた後の main `d97a525f5`（#5160 のマージ後）と、入れる前の v0.18.0（`be9a4ffd6`）を、CPU の公開メソッド・MLX と同じ回に Mac mini で測り直した。あわせて new の GPU 稼働を Metal System Trace で測った。

**結論: Metal の 1 step は 16.16 ms から 11.18 ms になり（−30.8%）、判定は短縮。CPU（対照）は差なし。GPU 稼働は 4.31 ms で、同じ回の CPU の step 5.53 ms を下回った。** 採否（段 2a の再検討など）はここでは決めない。

- 条件: Apple M4（Mac mini）・2026-12-13 UTC 16:26Z〜17:15Z（hw-lock を 1 回取って保持）・T=135・batch 64・層 0・mask add・`--fused-pool public`・warmup 10・60 step・5 round（奇数 round は順、偶数 round は逆順）。1 round は new-metal・new-cpu・old-metal・old-cpu・MLX 4 種の 8 run。MLX は 0.32.2。
- 手順・判定規則は計測前に `remeasure-5154/PROCEDURE.txt` へ固定した。判定規則は後から変えていない（手順との違いは同ファイルの実施記録）。駆動は `driver.sh d97a525f5`。2 つのバイナリの sha256 は異なる（`bin-sha256.txt`）。
- 正しさ（Step 0）: `conv_pool_fused_parity`・`embedding_backward_csr_parity`（ignored 込み）は rc=0。`--verify-fused 60` は cpu・metal とも rc=0（`k/summary.txt`）。
- 事後ゲートで捨てて取り直した run は 0 件。
- hard 条件（all_finite・pad_row_zero・loss_first の new と old の一致・round >= 3）は成立した（loss_first は device ごとに 2.198837。MLX は別実装で 2.19276 のため比較対象外。pad_row_zero は new・old だけの項目）。
- 出典: `docs/perf/logs/train-c3-breakdown-4701/remeasure-5154/`（`steps/`・`k/`・`trace/`・`driver.log`・`bin-sha256.txt`）。

### 34.1 step 時間（ms。5 round の中央値、括弧は min–max）

| device | old（v0.18.0） | new（`d97a525f5`） |
| --- | --- | --- |
| Metal | 16.160（16.071–16.260） | 11.183（11.168–11.199） |
| CPU | 5.543（5.497–5.565） | 5.533（5.522–5.545） |

### 34.2 対ごとの差と判定

| device | Δ = old − new（µs） | S_pair（µs） | 判定 |
| --- | --- | --- | --- |
| Metal | 4977.0（−30.8%） | 189.3 | 短縮 |
| CPU（対照） | 10.6 | 68.3 | 差なし |

- S_pair は old・new の round の範囲の大きい方（Metal は max(189.3, 31.2)、CPU は max(68.3, 23.3)）。
- CPU は Phase 8 で変わらないので対照で、差なしだった。

### 34.3 MLX との比（同じ回・同じ機体）

| MLX 0.32.2 | ms（min–max） |
| --- | --- |
| GPU step | 6.536（6.530–6.549） |
| GPU step（`mx.compile`） | 5.199（5.182–5.209） |
| CPU step | 20.111（20.035–20.388） |
| CPU step（`mx.compile`） | 21.470（21.455–21.839） |

| fandhe-ai（new・層 0） | ms | ÷ MLX step | ÷ MLX step_compile |
| --- | --- | --- | --- |
| Metal（÷ MLX GPU） | 11.183 | 1.71 | 2.15 |
| CPU（÷ MLX CPU） | 5.533 | 0.28 | 0.26 |
| 参考: CPU（÷ MLX GPU） | 5.533 | 0.85 | 1.06 |

- 判定規則（`PROCEDURE.txt`）どおり、Metal は MLX GPU、CPU は MLX CPU で割った。CPU ÷ MLX GPU は規則に無い参考の行。
- new の CPU は MLX GPU の step より速く、step_compile より 0.33 ms 遅い。
- new の CPU は MLX CPU の step の 3.6 倍速い（20.111 ÷ 5.533）。
- Metal の MLX GPU 比は、§28.3（2026-12-11・`882c05c79`）の step 3.17 倍・step_compile 4.02 倍から、step 1.71 倍・step_compile 2.15 倍になった（別の日・別の版の値の比較）。

### 34.4 GPU 稼働（new・public・Metal System Trace）

条件は §32 と同じ（Thread Activity なし・warmup 10・計測 40 step）。6 run を記録し、`summarize_gpu_trace_c3_4972.py summary 10` で集計した（`trace/summary10.txt`）。

| 1 step | 値 |
| --- | --- |
| GPU 稼働 G（6 run の中央値） | **4.314 ms**（run 別 4.309・4.314・4.320・4.312・4.315・4.318） |
| wall（同じ trace） | 11.46〜12.00 ms |
| GPU の空き | 7.15〜7.65 ms |
| cb の数 | 13 |

- 上位の cb の GPU 時間（r1-a）: pos0 約 1.00 ms・pos1 約 0.73 ms・pos7 約 0.65 ms・pos6 約 0.50 ms・pos2 約 0.46 ms。
- G は §32 の 9.17 ms から縮んだ。G を同じ回の new-cpu（5.53 ms）と §30.2 の 5.55 ms と比べると、どちらも下回った。
- 段 2a（待ちとホスト処理を減らす。§32）の材料として、次の事実がある。段 2a は以前、GPU 稼働 9.17 ms が CPU の 5.55 ms を超えたため見送った。
  - G は CPU の step を下回った。
  - step 11.18 ms と G 4.31 ms の差の約 6.9 ms は、GPU の空き時間（cb の間の待ち・投入の間隔）である。
  - G と MLX GPU の step の比は 0.66（4.314 ÷ 6.536）。
- 採否は決めない。決めるのは所有者。

### 34.5 #5038 の「段階ごとの見込み」との突き合わせ

見込みは推定で、実測とは別の列に書く。推定で実測の穴は埋めない。

| 段 | #5038 の見込み（M4・add） | 実測（M4・add） | 出典 |
| --- | --- | --- | --- |
| Phase 8 | 約 12.9 ms（推定） | 11.18 ms | 本節 §34.1 |

### 34.6 Phase 8 の各段の A/B（参考）

各 PR の A/B の値で、本節と同じ回の測定ではない。本節の値とは比べない。

| 段 | Metal の step（ms） |
| --- | --- |
| 開始 | 16.21 |
| #5147・#5148 | 13.14 |
| #5150 | 12.74 |
| #5151 | 12.58 |
| #5152 | 11.78 |
| #5153 | 11.19 |

### 34.7 制約

- 機体は Mac mini（M4）1 台・1 回・5 round。M5・M4 Max・CUDA・fill・層 a・b・d・カーネル別のプローブは測っていない。
- 段 2a の試作は範囲外。採否と次の手は所有者が決める。
- MLX の loss_first は別実装のため new・old との一致は見ていない。

## 35. 段 2a の再生（記録と再生）の測定（#5182）

段 2a の本実装（`__ReplayTrainer`。Metal・下ろし方 A・非公開・既定 OFF）を、同じバイナリの eager（公開メソッド）・CPU の公開メソッド・MLX と同じ回に Mac mini で測った（設計 `docs/metal-train-step-single-wait-design.md` §11 の #2(b)）。main の `b7050b6f4`（#5208 のマージ後）。試作の値（3.47 ms など）は baseline にも目標にもしていない。

**結論: 再生の step は 5.991 ms で、eager の 11.124 ms から 5.133 ms 短く（−46.1%）、判定は短縮。ただし CPU の公開メソッド（5.463 ms）より 0.528 ms 遅く、MLX GPU の step（6.537 ms）より速く、step_compile（5.203 ms）より遅い。GPU 稼働 G は再生で 4.841 ms（eager は 4.313 ms）で、CPU の med と §30.2 の 5.55 ms をどちらも下回った。待ちは 2 回/step、cb は 2 個/step。** 採否と次の手は決めない（所有者が決める。#5183）。

- 条件: Apple M4（Mac mini）・2026-12-15 UTC 11:00Z〜12:10Z（hw-lock を 1 回取って保持）・T=135・batch 64・層 0・mask add・`--fused-pool public`・warmup 10・60 step・5 round（奇数 round は順、偶数 round は逆順）。1 round は eager-metal・replay-metal・cpu・MLX 4 種の 7 run。MLX は 0.32.2。eager と再生は同じバイナリで、フラグ `--replay on` だけが違う。
- 手順・判定規則は計測前に `replay-2a/PROCEDURE.txt` へ固定し、先にコミットした（後から変えていない）。駆動は `driver.sh b7050b6f4`（`driver.log`）。バイナリ・rec.sh・ps ゲートの sha256 は `bin-sha256.txt`。
- 正しさ（先行確認）: `replay_c3_metal`（Metal 実機の 6 ケース）は rc=0（`k/replay_c3_metal/`）。`--replay on --verify-replay 60` は cpu・metal とも rc=0・`"pass":true`（不一致要素 0・再生 59 step。`k/verify-replay-*.jsonl`）。
- 事後ゲートで捨てて取り直した run は 0 件。中断なし。ps ゲートは 2 本（リポジトリ版と Mac 上の `ps_gate_allusers.sh`）をすべての run の前後に通し、発火は 0 件。
- hard 条件はすべて成立した（`aggregate.txt`: 101／101）: all_finite・pad_row_zero・replay-metal と eager-metal の loss_first の一致（5 round とも 2.1988368。step 0 は seed 1234 の eager で記録するため一致する）・replay-metal の全 5 run で 60 step すべて再生・eager 戻り 0・待ち 2/step・batch 2/step・diverged 0・影の不一致 0・fallbacks は step 0 の `state_not_imported` 1 件だけ・round 5。
- 出典: `docs/perf/logs/train-c3-breakdown-4701/replay-2a/`（`steps/`・`k/`・`trace/`・`driver.log`・`bin-sha256.txt`・`aggregate.txt`）。

### 35.1 step 時間（ms。5 round の中央値、括弧は min–max）

| arm | ms |
| --- | --- |
| eager-metal（公開メソッド） | 11.124（11.087–11.147） |
| replay-metal（`--replay on`） | 5.991（5.962–6.020） |
| cpu（公開メソッド） | 5.463（5.430–5.492） |
| MLX GPU step | 6.537（6.528–6.552） |
| MLX GPU step（`mx.compile`） | 5.203（5.192–5.213） |
| MLX CPU step | 20.129（20.002–20.484） |
| MLX CPU step（`mx.compile`） | 21.510（21.465–21.853） |

### 35.2 対ごとの差と判定

| 対 | Δ = eager − replay（µs） | S_pair（µs） | 判定 |
| --- | --- | --- | --- |
| Metal（eager-metal と replay-metal） | 5133.1（−46.1%） | 59.8 | 短縮 |

- S_pair は eager-metal の round の範囲 59.8 µs と replay-metal の 58.4 µs の大きい方。Δ は S_pair の約 86 倍。
- round ごとの値は `aggregate.txt`。replay-metal は 5961.7〜6020.1 µs で、どの round も eager-metal（11086.8〜11146.6 µs）より短い。

### 35.3 MLX・CPU との比（同じ回・同じ機体。med ÷ med）

| fandhe-ai | ÷ cpu | ÷ MLX GPU step | ÷ MLX GPU step_compile |
| --- | --- | --- | --- |
| eager-metal | 2.036 | 1.702 | 2.138 |
| replay-metal | 1.097 | 0.916 | 1.151 |
| cpu | 1.000 | 0.836 | 1.050 |

- cpu は MLX CPU step の 0.271 倍・step_compile の 0.254 倍。
- replay-metal は cpu より 0.528 ms 遅く、MLX GPU の step より 0.546 ms 速く、step_compile より 0.788 ms 遅い。
- 参考（別の日・別の版の値。比べない）: §34 の new（`d97a525f5`）は Metal 11.183 ms・CPU 5.533 ms。

### 35.4 GPU 稼働と cb 数（Metal System Trace。warmup 10・計測 40 step・public・Thread Activity なし）

経路ごとに 6 run（3 round × 2）。eager は `summarize_gpu_trace_c3_4972.py summary 10`（`trace/summary10-eager.txt`）、再生は cb が 2 個/step で既存の step 区切りに当たらないため `summarize_replay_5182.py`（`trace/summary-replay.txt`。末尾 K×40 個の cb を K 個ずつ区切る）で集計した。全 12 run が有効（eager は intact 38〜40・step 数 50／50・周期と jsonl の差 5% 以内、再生は周期の一致が宣言した K=2 だけ・全 40 step 再生・待ち 2）。

| 1 step | eager | 再生 |
| --- | --- | --- |
| GPU 稼働 G（6 run の中央値） | **4.313 ms**（4.308–4.317） | **4.841 ms**（4.833–4.844） |
| wall／周期（trace 下） | 11.80〜11.96 ms | 6.15〜6.32 ms |
| cb 数/step | 13 | **2** |
| 待ち/step | cb ごと（13 回） | 2（jsonl の `replay_waits_per_step`） |
| G ÷ 同じ回の cpu med（5.463 ms） | 0.789 | 0.886 |
| G ÷ 5.55 ms（§30.2 の CPU） | 0.777 | 0.872 |
| G ÷ MLX GPU step（6.537 ms） | 0.660 | 0.740 |

- G は eager・再生とも、同じ回の CPU の med と §30.2 の 5.55 ms を下回った。
- 再生の G は eager より 0.528 ms 大きい。cb は 2 個で、GPU 時間は 1 個目が 1.75〜1.76 ms、2 個目が 3.08〜3.10 ms（6 run の位置別中央値の範囲）。
- wall／周期から G を引いた GPU の空きは、eager が約 7.5〜7.6 ms、再生が約 1.3〜1.5 ms（wall の範囲と G の中央値の差）。trace 下の周期は untraced の step（5.991 ms）より 0.16〜0.33 ms 長い。
- 再生の trace の cb は 1 run あたり計 113 個で、全 run で同じ（step 0 の記録などを含み、内訳は見ていない）。step 時間の判定には使わない。

### 35.5 制約

- 機体は Mac mini（M4）1 台・1 日・5 round。M5・M4 Max・CUDA・fill・層 a・b・d・カーネル別のプローブ・下ろし方 B（#5187）・CPU の再生は測っていない。
- **補正なし（AdamW の bias 補正を切る）の対照は実施していない（issue 5 の対照が未達）。** 測定器 `c3_train_breakdown.rs` に補正を切る切替がなく（`make_opt()` は既定の補正ありで固定。環境変数も読まない）、Mac 上で測定器を書き換えると別の測定器になるため行わなかった。補正なしの時間が要るなら、測定器へ切替を足す変更が別に要る（所有者へ戻す）。補正なしの正しさは `replay_c3_metal` の `*_without_bias_correction`（時間は測らない）で確かめた。MLX の AdamW は補正なしの式のため、MLX との比は補正の差を含む。
- 再生の trace の集計は `summarize_gpu_trace_c3_4972.py` の step 区切りが cb 2 個/step に対応しないため別スクリプトで行った（`scripts/` は変えていない。既存の集計の再生対応は範囲外）。
- eager の `step_us` は step 後の更新反映と padding 行のゼロ戻し（計時の外）を含まず、再生の `step_us` は step 全体を測る。この非対称の大きさは測っていない。
- eager は dropout を 1 回だけ設定し、再生は step ごとに設定するため、loss_last は比べていない。
- 採否と次の手（#5183）は決めていない。fandhe-edge-model#895 には投稿していない。

## 36. 段 2a の下ろし方 B の測定（#5187）

段 2a の再生（`__ReplayTrainer`。Metal・非公開・既定 OFF）の下ろし方 B を、同じバイナリの下ろし方 A・eager（公開メソッド）・CPU の公開メソッド・MLX と同じ回に Mac mini で測った。main の `24885aa9b`（#5219 のマージ後）。試作の値（3.47 ms など）は baseline にも目標にもしていない。

**結論: B の step は 14.442 ms で、A の 5.982 ms より 8.460 ms 長く（A の 2.41 倍）、主判定は悪化。eager（11.206 ms）よりも 3.236 ms 長い（副判定も悪化）。GPU 稼働 G は B が 13.539 ms で A（4.843 ms）より 8.696 ms 大きく、増えた分はほぼ 2 個目の cb の GPU 時間（A 3.08〜3.10 ms → B 11.29〜11.36 ms）。待ちは 2 回/step・cb は 2 個/step で A と同じ。全 step の bit 一致（`replay_c3_metal` の B 6 ケース・`--verify-replay 60`）は成立した。** 採否と次の手は決めない（所有者が決める。#5183）。

- 条件: Apple M4（Mac mini）・2026-12-16 UTC 12:33Z〜14:01Z（hw-lock を 1 回取って保持）・T=135・batch 64・層 0・mask add・`--fused-pool public`・warmup 10・60 step・5 round（奇数 round は順、偶数 round は逆順）。1 round は eager-metal・replay-a-metal（`--replay on`）・replay-b-metal（`--replay on --replay-lowering b`）・cpu・MLX 4 種の 8 run。MLX は 0.32.2（各 run の jsonl の `mlx`）。
- 手順・判定規則は計測前に `replay-2a-b/PROCEDURE.txt` へ固定し、先にコミットした（判定規則は後から変えていない）。集計スクリプト `aggregate_5187.py` は計測後に 1 か所だけ直した（無効・不一致のある経路の G を「不成立」として比と経路間差から外す。PROCEDURE の 2. に合わせた）。今回は無効な trace が 0 件で、`aggregate.txt` は修正の前後で一致した。規則を固める前の動作確認で B の約 14.5 ms を見たことは PROCEDURE に記した。駆動は `driver.sh 24885aa9b`（`driver.log`）。sha256 は `bin-sha256.txt`。
- 正しさ（先行確認）: `replay_c3_metal`（Metal 実機。A・B 各 6 ケース＝補正あり・なし × FreeRun／PerStepExport／Aligned、batch 64 と 53 を行き来）は rc=0・12 件 ok（`k/replay_c3_metal/`）。`--verify-replay 60` は cpu・metal × a・b の 4 本とも rc=0・`"pass":true`（不一致要素 0・再生 59 step。`k/verify-replay-*.jsonl`）。
- 事後ゲートで捨てて取り直した run は 0 件（step 時間・trace とも）。ゲートの発火 0 件。中断なし。
- hard 条件はすべて成立した（`aggregate.txt`: 136／136）: all_finite・pad_row_zero・計測 step 数 60・loss_first の一致（eager・A・B とも 5 round で 2.1988368）・A と B の全 run で 60 step すべて再生・eager 戻り 0・待ち 2/step・batch 2/step・diverged 0・影の不一致 0・fallbacks は step 0 の `state_not_imported` 1 件だけ・B の run だけに `"replay_lowering":"b"`・round 5。
- 出典: `docs/perf/logs/train-c3-breakdown-4701/replay-2a-b/`（`steps/`・`k/`・`trace/`・`driver.log`・`bin-sha256.txt`・`aggregate.txt`）。

### 36.1 step 時間（ms。5 round の中央値、括弧は min–max）

| arm | ms |
| --- | --- |
| eager-metal（公開メソッド） | 11.206（11.139–11.260） |
| replay-a-metal（`--replay on`） | 5.982（5.975–5.996） |
| replay-b-metal（`--replay on --replay-lowering b`） | 14.442（14.395–14.472） |
| cpu（公開メソッド） | 5.455（5.436–5.460） |
| MLX GPU step | 6.574（6.551–6.582） |
| MLX GPU step（`mx.compile`） | 5.222（5.212–5.234） |
| MLX CPU step | 20.088（20.045–20.433） |
| MLX CPU step（`mx.compile`） | 21.478（21.440–21.568） |

### 36.2 対ごとの差と判定

| 対 | Δ（µs） | S_pair（µs） | 判定 |
| --- | --- | --- | --- |
| 主: A − B（replay-a-metal − replay-b-metal） | −8460.3（A 比 −141.4%） | 77.0 | 悪化 |
| 副: eager − A | 5224.3（−46.6%） | 121.0 | 短縮 |
| 副: eager − B | −3236.0（+28.9%） | 121.0 | 悪化 |

- 主の S_pair は replay-a-metal の round の範囲 20.9 µs と replay-b-metal の 77.0 µs の大きい方。|Δ_AB| は S_pair の約 110 倍。
- round ごとの値は `aggregate.txt`。replay-b-metal は 14395.4〜14472.4 µs で、どの round も replay-a-metal（5975.1〜5996.0 µs）・eager-metal（11138.8〜11259.8 µs）より長い。
- A の値は §35（別の日、`b7050b6f4`）の 5.991 ms と近いが、比べない（判定は同じ回の値だけ）。

### 36.3 MLX・CPU との比（同じ回・同じ機体。med ÷ med）

| fandhe-ai | ÷ cpu | ÷ MLX GPU step | ÷ MLX GPU step_compile |
| --- | --- | --- | --- |
| eager-metal | 2.054 | 1.705 | 2.146 |
| replay-a-metal | 1.097 | 0.910 | 1.145 |
| replay-b-metal | 2.648 | 2.197 | 2.765 |
| cpu | 1.000 | 0.830 | 1.044 |

- cpu は MLX CPU step の 0.272 倍・step_compile の 0.254 倍。

### 36.4 GPU 稼働と cb 数（Metal System Trace。warmup 10・計測 40 step・public・Thread Activity なし）

経路ごとに 6 run（3 round × 2 枠。枠ごとに経路の順を回転）。eager は `summarize_gpu_trace_c3_4972.py summary 10`（`trace/summary10-eager.txt`）、A・B は `replay-2a/summarize_replay_5182.py`（`trace/summary-replay-a.txt`・`trace/summary-replay-b.txt`）で集計した。全 18 run が有効（eager は intact 39〜40・step 数 50／50・周期と jsonl の差 5% 以内、A・B は周期の一致が宣言した K=2 だけ・全 40 step 再生・待ち 2）。

| 1 step | eager | 再生 A | 再生 B |
| --- | --- | --- | --- |
| GPU 稼働 G（6 run の中央値） | 4.316 ms（4.312–4.317） | 4.843 ms（4.821–4.851） | **13.539 ms**（13.499–13.570） |
| wall／周期（trace 下） | 11.93〜12.04 ms | 6.06〜6.21 ms | 14.52〜14.61 ms |
| cb 数/step | 13 | 2 | 2 |
| cb の GPU 時間（位置別中央値の 6 run の範囲） | — | 1 個目 1.74〜1.76・2 個目 3.08〜3.10 ms | 1 個目 2.21 ms・2 個目 11.29〜11.36 ms |
| G ÷ 同じ回の cpu med（5.455 ms） | 0.791 | 0.888 | 2.482 |
| G ÷ 5.55 ms（§30.2 の CPU） | 0.778 | 0.873 | 2.439 |
| G ÷ MLX GPU step（6.574 ms） | 0.656 | 0.737 | 2.060 |

- G の差: B − A = 8.696 ms、A − eager = 0.528 ms、B − eager = 9.224 ms。B の step 時間の増分（8.460 ms）は G の増分とほぼ同じで、増えたのは GPU の実行時間。うち 2 個目の cb が約 8.2 ms、1 個目が約 0.46 ms。
- wall／周期から G を引いた GPU の空きは、eager が約 7.6〜7.7 ms、A が約 1.2〜1.4 ms、B が約 1.0〜1.1 ms。
- 再生の trace の cb は A・B とも 1 run あたり計 113 個で全 run で同じ。
- B の cb 内のどのカーネルが長いか（内訳）は見ていない（範囲外）。

### 36.5 制約

- 機体は Mac mini（M4）1 台・1 日・5 round。M5・M4 Max・CUDA・fill・層 a・b・d・カーネル別のプローブ・CPU の再生の時間は測っていない。
- 補正なし（AdamW の bias 補正を切る）の時間の対照は §35.5 と同じ理由で実施していない（測定器に切替がない）。補正なしの正しさは `replay_c3_metal` の `*_without_bias_correction`（A・B）で確かめた。MLX との比は補正の差を含む。
- eager の `step_us` は計時の外の処理を含まず、再生（A・B）の `step_us` は step 全体を測る。A と B の間にこの非対称は無い。
- loss_last は比べていない（eager は dropout を 1 回だけ設定し、再生は step ごとに設定する）。
- 採否と次の手（#5183）は決めていない。fandhe-edge-model には書いていない。

## 37. 下ろし方 B の再生 cb2 のカーネル別の GPU 時間（#5221）

段 2a の下ろし方 B の再生 step で、2 個目の cb（cb2。逆伝播・予備のコピー・AdamW・後処理）をカーネル別に Mac mini で測った。§36 で B が A より長かった分（cb2 の GPU 時間 A 約 3.1 ms → B 約 11.3 ms）が、どのカーネルにあるかを見るため。試作（`proto/c3-ideal-metal`）の値は baseline にも目標にもしていない（参考）。

**結論: cb2 の 11.37 ms のうち 10.96 ms（96.4%）が融合逆伝播 `conv_pool_multi_backward`（#5185）1 本。残りは embedding 逆伝播 0.33 ms・AdamW 0.07 ms で、GEMM・split・予備のコピー・行の埋め直しは 0.01 ms 未満。同じ回の A の cb2 は 3.10 ms。融合逆伝播の dX 役は 1 step に `info` を 8,322 万回読んで比べるが、当たり（fma の項）は 194 万回で、読む回数は当たりの 42.8 倍（決定的な数え上げ）。** 試作 v12 の対応カーネル（`ci_dxdw` の dX 0.56 ms・dW と db 0.38 ms。計り方が違う参考値）との差の原因候補は 37.5。直し方は後続の issue（#5222 ほか）。

- 条件: Apple M4（Mac mini）・2026-12-17 UTC 01:10Z〜01:53Z（hw-lock を 1 回取って保持）・T=135・batch 64・層 0・mask add・`--fused-pool public`・`--replay on`。Metal System Trace（Thread Activity なし）・warmup 10・計測 40 step。
- 版: main `b3b078f7b` に手順を足した `79dbae929`（測定器は同じ版の `c3_train_breakdown`）。3 つのバイナリは run.rs に Mac の作業コピーでだけパッチを当てたものとの違いだけ（base: なし、split: `split.patch`＝cb2 の部品の間で `ops.submit_device_work()` を 7 か所呼んで cb を分ける、count: `count.patch`＝info の読み出し回数を数える）。リポジトリの crates/ は変えていない。
- 手順・判定規則は計測前に `replay-2a-b-kernels/PROCEDURE.txt` へ固定し、先にコミットした（`a59d56803`）。1 回目の駆動はバイナリのファイル名を変えたため集計がプロセス名で cb を選べず、値を使う前に止めて駆動だけを直し（`79dbae929`）、全体を最初から取り直した（判定規則は変えていない）。
- 正しさ: base・split とも `--verify-replay 60`（metal・B）が rc=0・`"pass":true`（不一致要素 0・再生 59 step。`k/`）。
- 全 18 run が有効（全 step 再生・待ち 2・batch 2・diverged 0・影の不一致 0・40 組のラベルの並び・周期と jsonl の差 5% 以内）。loss_first は 3 経路とも 2.1988368。事後ゲートで捨てた run 0 件・取り直し 0 件。
- 出典: `docs/perf/logs/train-c3-breakdown-4701/replay-2a-b-kernels/`（`aggregate.txt`・`trace/`・`count/`・`k/`・`driver.log`・`bin-sha256.txt`）。

### 37.1 cb2 のカーネル別の GPU 時間（ms。run 内は 40 step の中央値、表は 6 run の中央値〔min–max〕）

#5221 の受け入れ条件は「5 回の中央値」だが、経路の順を回す 3 round × 2 枠に合わせて 6 run にした（PROCEDURE.txt で計測前に固定。中央値は 6 run の中央 2 つの平均）。

値は重なりを除いた GPU 時間（排他時間。cb 番号順に、それより前の cb の区間の和集合に含まれない部分だけを数える）。予備のコピーは依存が無いため前の cb と重なって走り、排他時間は 0 になる（区間の長さ 10.342 ms）。split も一部が重なる（区間の長さ 0.008 ms・排他 0.006 ms）。計測後に集計の誤りを直して再集計した（下の注）。

| cb（split の分割単位） | 排他時間 | cb2 に占める割合 |
| --- | --- | --- |
| linear の dX（GEMM） | 0.005（0.004–0.005） | 0.0% |
| linear の dW（GEMM） | 0.005（0.005–0.005） | 0.0% |
| split_dropout_bwd × 3 | 0.006（0.006–0.006） | 0.1% |
| **conv_pool_multi_backward** | **10.959（10.899–11.002）** | **96.4%** |
| embedding_bwd_csr | 0.326（0.323–0.328） | 2.9% |
| 予備のコピー（transpose × 3） | 0.000（0.000–0.000） | 0.0% |
| adam_step × 9 | 0.066（0.060–0.069） | 0.6% |
| fill_rows | 0.002（0.002–0.002） | 0.0% |
| cb2 の和集合（分割版） | 11.370（11.317–11.401） | 100% |

| 経路（非分割） | 1 個目の cb | cb2 | step_us_median（trace 下） |
| --- | --- | --- | --- |
| 下ろし方 B（bbase） | 2.210（2.206–2.214） | 11.333（11.313–11.360） | 14.553（14.476–14.594） |
| 下ろし方 A（abase。参考） | 1.752（1.747–1.792） | 3.098（3.074–3.101） | 6.181（6.114–6.269） |

- 分割の有効条件（計測前に固定）: cb2 の和集合は分割版 11.370・非分割 11.333 ms（差 +0.32%）、step 時間は 14.511・14.553 ms（差 −0.29%）で、どちらも 5% 以内。分割版のカーネル別の値を非分割の cb2 の内訳として使える。
- 集計の訂正（計測後）: 当初の集計は前の cb の終わりを 1 点だけ持って重なりを除いたため、後の番号の cb が先に始まると、その間の隙間まで重なりとして除いていた。計上済みの区間の和集合との差をとる形に直し（`kernels_5221.py` の `exclusive`）、コミット済みの trace から再集計した。変わったのは split の排他時間（0.000→0.006 ms）と和集合（11.364→11.370 ms）・有効条件の差（+0.27%→+0.32%）だけで、融合逆伝播の値・割合と判定は変わらない。
- B の cb2 から融合逆伝播を除くと約 0.4 ms。A の cb2（3.10 ms）は枝ごとの conv 逆伝播・dX の合流・転置を含む（A のカーネル別は測っていない）。

### 37.2 融合逆伝播の dX 役が読む回数（count。1 step あたり。70 呼び出しの中央値〔min–max〕。2 回の実行で全行が一致）

値はカーネル全体（dX 役のスレッド 64 × 16 × 135 = 138,240 本の和）。

| 項目 | 回数 |
| --- | --- |
| 当たり表の語の検査（枝 × 有効な kw × 64 本の塊） | 4,106,240（一定） |
| うちビットが立っていた | 1,300,280（31.7%） |
| `info` を読んで比べた回数 | **83,217,920**（79.8M–87.2M） |
| 当たり（fma の項。A の CSR・試作の `ctz` が回す回数と同じ） | **1,943,776**（1.93M–1.95M） |
| 読む回数 ÷ 当たり | **42.8**（41.2–44.7） |
| 1 スレッドあたり（読む・当たり） | 602.0・14.06 |
| 詰め物位置（id = 0）の数・そこで読む回数 | 3,340／8,640 位置・341,504 |
| 試作の方式で読む語の数（(枝, b, 32 本の塊, t)） | 8,212,480 |
| dW 役の積の項（ids の解読と table の gather を伴う） | 7,775,104 |

- 当たり数は arg から数えた値と全行で一致した。

### 37.3 試作 v12（`PROTO_CI_SPLIT=1`。ms。3 run の中央値〔min–max〕。参考）

| 区間 | ms |
| --- | --- |
| dx（`ci_dxdw` の dX 役） | 0.559（0.516–0.589） |
| dw_db（`ci_dxdw` の dW・db 役。conv の AdamW を同じスレッドで行う） | 0.375（0.346–0.376） |
| emb_sum（`ci_embsum`。embedding の AdamW を含む） | 0.037（0.035–0.037） |
| 順伝播 fwd2・頭部 head | 1.159・0.075 |

- 同じ hw-lock の中で 18 run の後に流した。試作の正しさの照合は省いた（`PROTO_CI_SKIP_VERIFY=1`）。値は cb の GPU 時間（GPUStartTime／GPUEndTime）で、37.1（Metal System Trace）と計り方が違う。v13_2a（段 2a の試作）は分割計測に対応していないため、同じ `ci_dxdw` を使う v12 で測った（dX の合流順の定義だけが違う）。試作の出力はコミットしていない。
- 参考の比: main の融合逆伝播 10.96 ms に対し、試作の dx + dw_db は 0.93 ms。

### 37.4 cb2 に積まれる dispatch（コードから読んだもの。main `79dbae929` 時点）

cb2 は commit 1 回・compute encoder 1 つで、cb2 の途中に待ちはない（待ちは `crates/autodiff/src/replay/run.rs:1268` の 1 回）。下ろし方 B は 12 回の encode・20 dispatch。

| # | 呼び出し（run.rs） | カーネル | grid × threadgroup（C3 の形） |
| --- | --- | --- | --- |
| 1 | linear の dX（`gemm_fp32_strict_into_device_tracked`。`[64,9]×[384,9]ᵀ`） | `gemm_tiled_bias_act`（`shaders/gemm.metal:349`） | 96 グループ × 256 |
| 2 | linear の dW（`[64,384]ᵀ×[64,9]`） | 同上 | 24 グループ × 256 |
| 3〜5 | `split_dropout_backward_tracked` × 3 枝 | `replay_split_dropout_bwd_f32`（`shaders/replay_small.metal:91`） | 各 32 グループ × 256 |
| 6 | `conv_pool_multi_backward_tracked` | `conv_pool_multi_backward`（`shaders/replay_c3_backward.metal:82`） | dW・db 役 384 グループ（枝 × o = 3 × 128）＋ dX 役 540 グループ（64 × 16 × 135 スレッド）、各 256 |
| 7 | `embedding_backward_csr_tracked` | `embedding_bwd_csr_f32`（`shaders/embedding_backward_csr.metal:329`） | 65 グループ × 256 |
| 8〜10 | `snapshot_reserve`（予備のコピー） | `replay_transpose_f32` × 3 | 各 560 グループ × 256 |
| 11 | grouped AdamW | `adam_step_f32` × 9 | 計 563 グループ × 256 |
| 12 | 埋め込みの行 0 のゼロ戻し | `replay_fill_rows_u32` | 1 グループ |

下ろし方 A は 6 の代わりに、枝ごとの `conv1d_relu_add_max_dx_f32`・`conv1d_relu_add_max_dwdb_tg_f32`（3 × 2）、dX の合流 `replay_residual_add_f32` × 2（各 552,960 スレッド）、転置 `replay_transpose_f32` × 1 を積む。

### 37.5 試作との差分（遅さの原因候補。直し方は後続の issue）

試作は `proto/c3-ideal-metal`（`14a96d0b9`）の `crates/backend-metal/src/proto_c3_stage2/ideal_msl.metal` の `ci_dxdw`（`dx4`・`dwdb_tg`）と `ci_embsum`。main は `crates/backend-metal/src/shaders/replay_c3_backward.metal`。

1. dX の当たりの探し方（最有力。37.2 の回数で裏づけ。読む回数は当たりの 42.8 倍）: main の当たり表は (n, 64 本の o の塊) ごとの tp のビットで、ビットが立つと塊の 64 本すべての `info` を読んで比べる（`replay_c3_backward.metal:316–349`。表は順伝播 `replay_c3_fused.metal:422` が書く）。試作は (枝, b, 32 本の塊, t) ごとに当たりの co の集合を語で持ち、`ctz` で当たりだけを回す（`ideal_msl.metal:1277–1290`）。A はホストの CSR の当たり表（`conv_pool_fused_backward.metal:258–298`）。`ctz` は塊昇順・ビット昇順＝o 昇順に回るので、bit 一致の制約（o 昇順の f32 fma の連鎖 → kw 昇順の soft-f64）は試作の方式でも保てる。
2. dX の書き込みがまとまらない: main は隣のスレッドが隣の s を受け持ち、出力 `[N,T,C]` へ c（64）要素おきに書く（`replay_c3_backward.metal:257–267`・`:383`）。試作は c を最も速く回し、隣のスレッドが隣のアドレスへ書く（`ideal_msl.metal:1255`・`:1310–1318`）。
3. 詰め物位置: 試作は id = 0 の位置に 0 を書いて返す（`ideal_msl.metal:1257–1260`）。main は全位置を計算する（行 0 の勾配は捨てられる）。
4. dW 役の読み方: main はスレッドが (c, kw)（c = e / k）を受け持ち、項ごとに ids を `rc3_decode_id` で解いて table を読む（`replay_c3_backward.metal:193–219`）。同じ id を 64 スレッドがそれぞれ解き、隣のスレッドは kw 違いで別の行を読む。threadgroup は 256 で、k=7（448 要素）は 2 周、k=3 は 64 スレッドが遊ぶ。試作は (b, j) ごとの id を threadgroup memory へ先に解き（`ideal_msl.metal:1131–1135`）、c を最も速く回して行を連続で読む（threadgroup 512）。`info` の並びも main は n が外側（`replay_c3_backward.metal:167`）、試作は b が最も速い。
5. 形が実行時の値: main は形・パラメータを `params[]` から実行時に読み、添字ごとに境界検査をする。試作は `#define` の定数で展開する。境界検査は REQ-8 で外せない。
6. 当たり 0 件の kw: main は +0 を soft-f64 へ足す（`replay_c3_backward.metal:365–368`）。試作は当たりが無ければ足さない（`ideal_msl.metal:1291`。初期値 +0 なので結果は同じ）。
7. 精度の扱いは差がない: どちらも正確和の高速経路（main `ebc_x_*`・試作 XACC）を持ち、dX の合流順は eager に合わせる（試作 v13_2a も同じ。v12 は合流順の定義だけが違う）。

### 37.6 制約

- 機体は Mac mini（M4）1 台・1 日。M5・M4 Max・CUDA・fill・層 a・b・d は測っていない。
- 融合逆伝播の中の dX 役と dW・db 役の時間は分けていない（1 dispatch のため。dX 役の仮説は #5222 の修正で確かめる）。37.2 は回数で、時間ではない。
- split は cb の数が増える（1 step 2 個 → 9 個）。有効条件（和集合と step 時間の差 5% 以内）は満たした。
- A のカーネル別は測っていない（cb2 の大きさだけ）。
- 採否と次の手は決めていない。fandhe-edge-model には書いていない。

## 38. 融合逆伝播を直した下ろし方 B の測り直し（#5222）

§36 で遅かった下ろし方 B（`__ReplayTrainer`・Metal・非公開・既定 OFF）を、融合逆伝播 `conv_pool_multi_backward` の修正（#5224。dX 役を当たり語の走査にし、dW 役の行 id を共有）の後の main `ea80d7fd9` で、同じバイナリの下ろし方 A・eager（公開メソッド）・CPU の公開メソッド・MLX と同じ回に Mac mini で測り直した。試作の値（3.47 ms など）と #5224 の PR で見た試しの値（B の step 5.88〜5.97 ms・cb2 2.66〜2.69 ms）は baseline にも目標にもしていない。判定は同じ回・同じバイナリで測った値だけで行った。

**結論: B の step は 5.753 ms で、A の 5.986 ms より 232.7 µs 短く（A 比 3.9%）、主判定は短縮（Δ_AB は S_pair 44.2 µs の約 5.3 倍）。eager（11.134 ms）より 5.381 ms 短く（副判定も短縮）、同じ回の CPU（5.445 ms）より 0.308 ms 長い（B ÷ cpu = 1.057）。GPU 稼働 G は B が 4.889 ms・A が 4.845 ms でほぼ同じ（B − A = +43.9 µs）。B の短縮は GPU の空き（wall − G）が A の約 1.35 ms から約 1.03 ms に減ったことに対応する。2 個目の cb の GPU 時間は §36 の 11.29〜11.36 ms から 2.67〜2.68 ms になった。待ちは 2 回/step・cb は 2 個/step で A と同じ。全 step の bit 一致（`replay_c3_metal` の B 6 ケース・`--verify-replay 60`）は成立した。** 採否と次の手は決めない（所有者が決める。#5183）。

- 条件: Apple M4（Mac mini）・2026-12-17 UTC 04:46Z〜06:20Z（hw-lock を 1 回取って保持）・T=135・batch 64・層 0・mask add・`--fused-pool public`・warmup 10・60 step・5 round（奇数 round は順、偶数 round は逆順）。1 round は eager-metal・replay-a-metal（`--replay on`）・replay-b-metal（`--replay on --replay-lowering b`）・cpu・MLX 4 種の 8 run。MLX は 0.32.2（各 run の jsonl の `mlx`）。
- 手順・判定規則は計測前に `replay-2a-b-fixed/PROCEDURE.txt` へ固定し、先にコミットした（`aba435e05`。判定規則は §36 と同じで、違いは版と出力先だけ。測った後に変えていない）。集計スクリプト `aggregate_5222.py` は `aggregate_5187.py` の写しで、読めない・欠けた trace を例外で落とさず無効として扱い G を推定で埋めない処理を計測前に足した（#5187 の既存データに当てて出力が一致すること、trace を壊した場合に「G 不成立」となり比と経路間差から外れることを確かめた）。駆動は `driver.sh ea80d7fd9`（`driver.log`）。バイナリ・rec.sh・ps ゲートの sha256 は `bin-sha256.txt`。
- 正しさ（先行確認）: `replay_c3_metal`（Metal 実機。A・B 各 6 ケース＝補正あり・なし × FreeRun／PerStepExport／Aligned）は rc=0・12 件 ok（`k/replay_c3_metal/`）。`--verify-replay 60` は cpu・metal × a・b の 4 本とも rc=0・`"pass":true`（不一致要素 0・再生 59 step。`k/verify-replay-*.jsonl`。metal の B は `max_abs_diff`=0・`max_ulp_diff`=0）。
- hard 条件はすべて成立した（`aggregate.txt`: 136／136）: all_finite・pad_row_zero・計測 step 数 60・loss_first の一致（eager・A・B とも 5 round で 2.1988368）・A と B の全 run で 60 step すべて再生・eager 戻り 0・待ち 2/step・batch 2/step・diverged 0・影の不一致 0・fallbacks は step 0 の `state_not_imported` 1 件だけ・B の run だけに `"replay_lowering":"b"`・round 5。
- 出典: `docs/perf/logs/train-c3-breakdown-4701/replay-2a-b-fixed/`（`steps/`・`k/`・`trace/`・`driver.log`・`bin-sha256.txt`・`aggregate.txt`）。

### 38.1 step 時間（ms。5 round の中央値、括弧は min–max）

| arm | ms | §36（参考。`24885aa9b`・別の日。判定には使わない） |
| --- | --- | --- |
| eager-metal（公開メソッド） | 11.134（11.127–11.142） | 11.206 |
| replay-a-metal（`--replay on`） | 5.986（5.970–6.008） | 5.982 |
| replay-b-metal（`--replay on --replay-lowering b`） | **5.753**（5.734–5.778） | 14.442 |
| cpu（公開メソッド） | 5.445（5.421–5.461） | 5.455 |
| MLX GPU step | 6.536（6.509–6.556） | 6.574 |
| MLX GPU step（`mx.compile`） | 5.203（5.166–5.383） | 5.222 |
| MLX CPU step | 20.075（20.006–20.097） | 20.088 |
| MLX CPU step（`mx.compile`） | 21.507（21.439–21.894） | 21.478 |

### 38.2 対ごとの差と判定

| 対 | Δ（µs） | S_pair（µs） | 判定 |
| --- | --- | --- | --- |
| 主: A − B（replay-a-metal − replay-b-metal） | 232.7（A 比 3.9%。正なら B が短い） | 44.2 | 短縮 |
| 副: eager − A | 5147.8（eager 比 46.2%） | 37.9 | 短縮 |
| 副: eager − B | 5380.5（eager 比 48.3%） | 44.2 | 短縮 |

- 主の S_pair は replay-a-metal の round の範囲 37.9 µs と replay-b-metal の 44.2 µs の大きい方。Δ_AB は S_pair の約 5.3 倍。
- round ごとの値は `aggregate.txt`。replay-b-metal は 5733.7〜5777.9 µs で、5 round とも replay-a-metal（5970.3〜6008.2 µs）より短い。

### 38.3 MLX・CPU との比（同じ回・同じ機体。med ÷ med）

| fandhe-ai | ÷ cpu | ÷ MLX GPU step | ÷ MLX GPU step_compile |
| --- | --- | --- | --- |
| eager-metal | 2.045 | 1.703 | 2.140 |
| replay-a-metal | 1.099 | 0.916 | 1.150 |
| replay-b-metal | 1.057 | 0.880 | 1.106 |
| cpu | 1.000 | 0.833 | 1.047 |

- cpu は MLX CPU step の 0.271 倍・step_compile の 0.253 倍。
- B は同じ回の cpu より 0.308 ms（cpu 比 5.7%）長い。MLX GPU step より 0.783 ms 短く、MLX GPU step_compile より 0.550 ms 長い。

### 38.4 GPU 稼働と cb 数（Metal System Trace。warmup 10・計測 40 step・public・Thread Activity なし）

経路ごとに 6 run（3 round × 2 枠。枠ごとに経路の順を回転）。eager は `summarize_gpu_trace_c3_4972.py summary 10`（`trace/summary10-eager.txt`）、A・B は `replay-2a/summarize_replay_5182.py`（`trace/summary-replay-a.txt`・`trace/summary-replay-b.txt`）で集計した。全 18 run が有効（eager は intact 39〜40・step 数 50／50・周期と jsonl の差 5% 以内、A・B は周期の一致が宣言した K=2 だけ・全 40 step 再生・待ち 2）。

| 1 step | eager | 再生 A | 再生 B |
| --- | --- | --- | --- |
| GPU 稼働 G（6 run の中央値） | 4.314 ms（4.304–4.318） | 4.845 ms（4.837–4.880） | **4.889 ms**（4.885–4.904） |
| wall／周期（trace 下） | 11.31〜11.97 ms | 6.16〜6.32 ms | 5.89〜5.97 ms |
| cb 数/step | 13 | 2 | 2 |
| cb の GPU 時間（位置別。6 run の範囲） | — | 1 個目 1.750〜1.759・2 個目 3.086〜3.117 ms | 1 個目 2.212〜2.227・2 個目 2.670〜2.683 ms |
| G ÷ 同じ回の cpu med（5.445 ms） | 0.792 | 0.890 | 0.898 |
| G ÷ 5.55 ms（§30.2 の CPU） | 0.777 | 0.873 | 0.881 |
| G ÷ MLX GPU step（6.536 ms） | 0.660 | 0.741 | 0.748 |

- G の差: B − A = +43.9 µs、A − eager = 0.532 ms、B − eager = 0.576 ms。B は 1 個目の cb が A より約 0.46 ms 長く、2 個目の cb が約 0.41 ms 短い（位置別中央値）。合計の G はほぼ同じ。
- wall／周期から G を引いた GPU の空きは、A が約 1.32〜1.44 ms（中央値 1.35 ms）、B が約 1.01〜1.07 ms（中央値 1.03 ms）。B の step が A より短いのは、この空きが減った分（約 0.3 ms）と対応する。空きが減った理由は見ていない。
- 2 個目の cb の前の gap_before: A は 0.687〜0.737 ms、B は 0.435〜0.485 ms（run の値は `trace/summary-replay-*.txt`）。
- 再生の trace の cb は A・B とも 1 run あたり計 113 個で全 run で同じ。
- B の 2 個目の cb の中のカーネル別の時間は測っていない（範囲外。§37 は修正前の値）。

### 38.5 事後ゲート・取り直し

- 事後ゲートで捨てて取り直した run は 2 件（step 時間）: round 1 の MLX CPU step_compile と round 2 の MLX GPU step。どれも同じ run を 1 回取り直して通った（捨てた値は 21514.2 µs と 6544.4 µs。`steps/discarded-*.jsonl`。集計には使っていない）。round 1 の再取得前のゲート出力に、別ジョブの cargo・rustc（STOP 行）が出ていた。ほかのジョブは止めていない。
- 事前ゲートの発火は 2 件（round 1 の MLX CPU step_compile の前、trace の eager-r2-b の前）。静まるまで待って流した。trace の取り直しは 0 件。中断なし。
- 計測後に集計で無効と判った trace は 0 件。

### 38.6 制約

- 機体は Mac mini（M4）1 台・1 日・5 round。M5・M4 Max・CUDA・fill・層 a・b・d・CPU の再生の時間は測っていない。
- 補正なし（AdamW の bias 補正を切る）の時間の対照は §35.5・§36.5 と同じ理由で実施していない（測定器に切替がない）。補正なしの正しさは `replay_c3_metal` の `*_without_bias_correction`（A・B）で確かめた。MLX との比は補正の差を含む。
- eager の `step_us` は計時の外の処理を含まず、再生（A・B）の `step_us` は step 全体を測る。A と B の間にこの非対称は無い。
- loss_last は比べていない（eager は dropout を 1 回だけ設定し、再生は step ごとに設定する）。
- 修正（#5224）は dX 役と dW 役の両方に手を入れており、cb2 の短縮のうちどちらがどれだけかは分けていない（§37.6 の dX 役の仮説は、修正全体の効果としてだけ確かめられた）。
- 採否と次の手（#5183）は決めていない。fandhe-edge-model には書いていない。

## 39. 段 2a の再生 1 step の時間軸と GPU の空きの内訳（#5228）

§38 で B の step が A より 0.23 ms 短かった差は、GPU 稼働 G ではなく GPU の空き（wall − G）にあった。その空きを、ホストの区間（Mac の作業コピーだけに当てた計測用パッチの時刻）と Metal System Trace の GPU 区間を同じ時計にそろえて、下ろし方 A・B の 1 step ぶんの時間軸に分けた。main `312cdcda4`（#5227 の後。下ろし方は A・B とも `--replay-lowering a|b` で明示）・Apple M4（Mac mini）・T=135・batch 64・層 0・mask add・`--fused-pool public`・5 round。コード（crates/・scripts/・公開面・依存・許容誤差）は変えていない。

**結論: B の空きが減ったのは、cb1 と cb2 の間のホスト処理が短くなったため。trace なしの run のホスト区間では、cb1 と cb2 の間が A 315.2 µs → B 90.0 µs（−225.3 µs）で、空きの差 −291.5 µs（A 1143.8 → B 852.3 µs）の約 8 割に当たる。内訳は「ホストの CE・勾配」の区間が −79.6 µs、cb2 の逆伝播の encode が −149.3 µs（区間ごとの中央値の差）。残りは cb1 の前のホスト −20.3 µs（うち cb1 の encode −19.9 µs）と、待ち 1・2 の上乗せ（GPU 時間を除いた完了待ちの固定的な遅れ）の −58.0 µs。待ちの上乗せが B で短い理由は不明。B に残る空き約 0.85 ms のうち、約 7 割（586 µs）は cb の境界ごとの固定的な遅れ（commit から GPU 開始・GPU 終了から完了通知・待ちの復帰）、約 3 割（258 µs）がホスト処理（encode・入力の検査・非有限の検査など）。** 数字の出典は `docs/perf/logs/train-c3-breakdown-4701/replay-2a-gap/aggregate.txt`。採否と次の手は決めない（所有者が決める。#5183）。

- 条件: Apple M4（Mac mini）・2026-12-17 UTC 09:54Z〜11:13Z（hw-lock〔owner `claude-5228`〕を全体で 1 回、取り直しごとに 1 回取得。ほかの owner はいなかった）・5 round。1 round は plain（パッチなし・trace なし）・stamp（パッチあり・trace なし）・tbase（パッチなし・trace）・tstamp（パッチあり・trace）の各 A・B の 8 run（奇数 round はこの順、偶数 round は逆順）。trace は warmup 10・計測 40 step・Thread Activity なし。
- 手順・区間の定義・有効条件は計測前に `replay-2a-gap/PROCEDURE.txt` へ固定し、先にコミットした（`5e38ed908`。測った後に規則を変えていない。集計に足した部分は 39.8 と PROCEDURE の実施記録に書いた）。駆動 `driver.sh`・集計 `aggregate_5228.py`・パッチ `stamps.patch`・`rec.sh.patch`・バイナリの sha256（`bin-sha256.txt`）・先行確認（`k/`）も同じ場所。
- 計測用パッチ（`stamps.patch`。`crates/autodiff/src/replay/run.rs` を Mac の作業コピーだけで変える）: `ReplayRunner::step` の区間の境界 16 点で `Instant` を読み、step ごとに 1 行をファイルへ書く。計算・待ちの回数・値は変えない。base と stamp の `--verify-replay 60`（A・B）はどれも pass、loss_first は全 run で一致した。
- 時計の合わせ方: 各 cb は encoder 1 個で、trace の encoders-list の「encoder の終了時刻」は cb1 の encode 後（S4）・cb2 の encode 後（S10）の直前に当たる。「encoder の終了 − S4」「同 − S10」の 80 個の中央値で、trace 時刻 = O + ホスト時刻 の O を run ごとに決めた。推定の中央値からの最大のずれは 0.33〜1.62 µs（tstamp の 10 run 中 1 本〔tstamp-b round 2〕だけ 4.62 µs。しきい値は 5 µs）、cb1 側と cb2 側の中央値の差は 0.04 µs 以内、範囲外の step は 0。待ちの復帰（S5・S11）が完了通知より 2 µs を超えて前になる step（順序の違反）は 0。区間の和は gap に 0.5 µs 以内で一致する（恒等式）。

### 39.1 step 時間（µs。5 round の中央値、括弧は min–max）

| 経路 | plain（パッチなし・trace なし） | stamp（パッチあり・trace なし） | tbase（パッチなし・trace） | tstamp（パッチあり・trace） |
|---|---|---|---|---|
| A | 5998.0（5975.3〜6007.0） | 5991.1（5946.1〜5996.0） | 6187.7（6120.0〜6225.8） | 6199.8（6160.2〜6310.2） |
| B | 5748.5（5744.9〜5762.7） | 5754.2（5737.4〜5772.9） | 5926.3（5912.8〜5933.8） | 5922.6（5915.3〜5960.5） |
| A − B | 249.5 | 236.9 | 261.4 | 277.2 |

- パッチの影響: stamp ÷ plain − 1 は A −0.12%・B +0.10%（5% を超えず、パッチの影響の特別な記録は不要）。trace の影響: tbase ÷ plain − 1 は A +3.2%・B +3.1%（約 180 µs）。trace を付けると encode の時間が伸びる（39.5）。trace の下の空き（周期 P − G1 − G2）は、trace なしの wall − G より約 0.2 ms 大きい。
- §38（plain 相当）は A 5.986・B 5.753 ms で、この回の A 5.998・B 5.749 ms と 12 µs 以内で一致した（別の日・別のバイナリの参考）。

### 39.2 時間軸の合計（µs。trace 下・tstamp の 5 run の中央値、括弧は min–max）

| 区間 | A | B | B − A |
|---|---|---|---|
| G1（cb1 の GPU 時間） | 1752.9（1751.9〜1772.3） | 2216.6（2215.3〜2221.0） | +463.7 |
| G2（cb2 の GPU 時間） | 3094.0（3079.2〜3116.1） | 2683.6（2674.9〜2688.6） | −410.4 |
| G1 + G2（step ごとの和） | 4844.1（4828.5〜4883.7） | 4901.9（4886.1〜4906.5） | +57.7 |
| cb1 の前の空き（cb2 の後の完了通知を除く gap0 の後半） | 296.2（295.5〜301.9） | 265.7（261.3〜272.5） | −30.5 |
| gap1（cb1 と cb2 の間） | 723.8（693.6〜741.1） | 441.7（433.3〜447.1） | −282.1 |
| cb2 の後の空き（完了通知・待ちの復帰・検査。gap0 の前半） | 330.8（330.3〜334.9） | 309.5（307.3〜315.8） | −21.2 |
| 空き合計（gap0 + gap1） | 1352.3（1309.4〜1443.1） | 1032.0（1003.3〜1040.2） | −320.3 |
| 周期 P（cb1 の GPU 開始の間隔） | 6194.4（6185.5〜6313.6） | 5920.8（5902.8〜5964.7） | −273.6 |

- §38 の空き（A 約 1.35・B 約 1.03 ms）はこの trace 下の値（P − G）に当たる。再現した（A 1.352・B 1.032 ms）。
- 周期と jsonl の step_us_median の差は全 run で 0.5% 以内（有効条件は 5%）。

### 39.3 cb1 と cb2 の間（gap1）の内訳（µs。tstamp の 5 run の中央値〔min〜max〕）

| 区間（時間順） | A | B | B − A |
|---|---|---|---|
| cb1 の GPU 終了 → 完了通知 | 150.3（147.5〜168.0） | 144.5（143.6〜146.9） | −5.8 |
| 完了通知 → 待ち 1 の復帰 | 62.5（60.1〜66.2） | 60.0（56.0〜64.2） | −2.5 |
| host_phase の読み出し | 4.4（4.4〜5.2） | 2.4（2.3〜2.8） | −2.0 |
| ホストの CE・勾配（A は当たり表の構築を含む） | 87.0（85.6〜95.2） | 7.6（6.9〜8.0） | −79.3 |
| dlogits・bias 勾配の書き込み | 0.8 | 0.8 | 0.0 |
| cb2 の encode: 逆伝播 | 219.1（217.9〜234.5） | 58.0（55.1〜60.4） | −161.1 |
| cb2 の encode: 予備・更新・後処理 | 32.5（32.2〜33.8） | 31.0（30.2〜32.0） | −1.5 |
| cb2 の encode 後 → GPU 開始 | 132.9（132.1〜135.2） | 127.4（126.3〜128.8） | −5.5 |
| 合計 gap1 | 723.8 | 441.7 | −282.1 |

### 39.4 cb2 の後と cb1 の前（gap0）の内訳（µs。tstamp の 5 run の中央値〔min〜max〕）

| 区間（時間順） | A | B | B − A |
|---|---|---|---|
| cb2 の GPU 終了 → 完了通知 | 196.3（194.3〜198.7） | 184.0（182.7〜185.1） | −12.3 |
| 完了通知 → 待ち 2 の復帰 | 83.9（82.2〜84.2） | 71.7（68.1〜73.6） | −12.2 |
| check_after_wait2 の読み出し | 29.8（29.3〜31.6） | 29.3（29.2〜29.5） | −0.5 |
| 非有限の検査 | 20.1（20.0〜20.7） | 21.8（20.0〜23.3） | +1.7 |
| commit_adamw | 0.2 | 0.2 | 0.0 |
| step の終わり → 次 step の入口（バッチ準備・シード設定・stamp の書き込み） | 19.1（19.0〜19.2） | 18.8（17.8〜20.0） | −0.3 |
| 入力の検査（begin） | 34.0（33.8〜35.7） | 35.0（33.5〜37.9） | +1.0 |
| AdamW 準備・dropout マスク | 41.6（41.5〜41.8） | 44.0（41.2〜44.6） | +2.5 |
| 入力のアップロード | 4.9（4.5〜6.2） | 7.0（5.3〜7.2） | +2.2 |
| cb1 の encode | 61.7（60.8〜64.1） | 39.5（38.3〜40.5） | −22.2 |
| cb1 の encode 後 → GPU 開始 | 134.5（132.4〜135.0） | 125.6（124.8〜126.9） | −8.9 |
| 合計 gap0 | 639.5 | 572.7 | −66.8 |

### 39.5 trace なしの run で見た空き（µs。stamp の 5 run の中央値〔min〜max〕。G は tstamp の中央値）

trace は encode を伸ばす（39.1）ため、空きの内訳は trace なしの stamp の run でも見た。待ち（S4→S5・S10→S11）から、その cb の G を引いた分を「待ちの上乗せ」（commit から GPU 開始・GPU 終了から完了通知・待ちの復帰の合計）とする。1 step は前 step の S15 から S15 まで（60 step のうち 59 個）。複数の区間を足した行（ホストの各区分・ホスト合計・上乗せ合計・空き・wall）は、step ごとに境界時刻から和を取り、run 内の中央値 → run 間の中央値にした（区間ごとの中央値の和ではないので、行どうしの足し算は数 µs ずれる）。

| 区間 | A | B | B − A |
|---|---|---|---|
| cb1 の前のホスト（前 step の S15 → S4。stamp の書き込み・バッチ準備・入力の検査・準備・アップロード・cb1 の encode） | 135.7（128.5〜137.8） | 115.4（113.7〜116.8） | −20.3 |
| cb1 と cb2 の間のホスト（S5 → S10。読み出し・CE・書き込み・cb2 の encode） | 315.2（302.8〜320.5） | 90.0（84.2〜90.5） | −225.3 |
| cb2 の後のホスト（S11 → S15。検査・commit_adamw・run の戻り） | 50.1（50.0〜53.1） | 61.6（53.2〜62.7） | +11.5 |
| ホスト合計 | 500.5（484.9〜507.9） | 257.6（256.6〜269.0） | −242.8 |
| 待ち 1 の上乗せ | 284.3（272.6〜290.2） | 268.4（258.3〜275.6） | −16.0 |
| 待ち 2 の上乗せ | 349.9（345.6〜358.6） | 315.7（311.7〜328.3） | −34.2 |
| 待ちの上乗せ合計 | 644.1（619.9〜645.4） | 586.1（566.4〜608.5） | −58.0 |
| 空き（wall − (G1 + G2) = ホスト + 待ちの上乗せ） | 1143.8（1101.9〜1149.0） | 852.3（831.1〜869.9） | −291.5 |
| wall（前 step の S15 → S15） | 5987.9（5946.0〜5993.2） | 5754.2（5733.0〜5771.8） | −233.7 |
| 参考: plain の step_us_median − (G1 + G2) | 1153.9 | 846.6 | −307.3 |

- 「空き」は、plain の step 時間から G を引いた §38 流の値（1153.9・846.6 µs）と約 10 µs 以内で一致する（A 10.1・B 5.7 µs の差）。
- ホストの区間（stamp）は、trace の有無で encode が長くなり、読み出し・CE は短くなる。encode（trace なし → trace 下）: cb1 は A 38.9 → 61.7・B 19.0 → 39.5 µs、cb2 の逆伝播は A 184.4 → 219.1・B 35.1 → 58.0 µs、更新は A 22.2 → 32.5・B 21.0 → 31.0 µs。読み出し・CE（同）: host_phase の読み出しは A 15.6 → 4.4・B 8.4 → 2.4 µs、CE・勾配は A 96.6 → 87.0・B 17.0 → 7.6 µs、cb2 の後の読み出しは B 38.4 → 29.3 µs（A は 29.4 → 29.8 で同じ）。短くなる理由は不明（stamp の run どうしの揺れも含む）。入力の検査・AdamW 準備・検査は 2 µs 以内で同じ。

### 39.6 B で空きが減った理由

測った区間から言えること（trace なしの 39.5 と trace 下の 39.3・39.4 は同じ向き）:

1. **cb1 と cb2 の間のホスト処理（−225.3 µs。空きの差 −291.5 µs の 77%）**: 内訳（区間ごとの中央値の差）は「ホストの CE・勾配」の区間（読み出しの後）−79.6 µs（96.6 → 17.0）と cb2 の逆伝播の encode −149.3 µs（184.4 → 35.1）、読み出し −7.2 µs。コードから読んだもの（区間を分けては測っていない）: A は host_phase で枝ごとの当たり表をホストで作る（`dx_hits_from_arg`。B は GPU の `bits` が持つ）ため CE の区間が長く、cb2 の encode も A は枝ごとに `conv1d_relu_add_max_backward_tracked`＋dX の合流を積むのに対し、B は融合逆伝播 1 回で済む。
2. **cb1 の前のホスト（−20.3 µs）**: ほぼ cb1 の encode（−19.9 µs。trace なしで 38.9 → 19.0）。B の cb1 は融合順伝播 1 回。
3. **待ちの上乗せ（−58.0 µs。待ち 1 −16.0・待ち 2 −34.2）**: trace 下でも、完了通知（−5.8・−12.3）・待ちの復帰（−2.5・−12.2）・encode 後 → GPU 開始（−5.5・−8.9）が B でどれも少し短い（step ごとの和で −46.0 µs。A 764.2 → B 718.2）。**なぜ短いかは不明**（B の cb の GPU 時間が cb1 は長く cb2 は短いこと以外に、今回の測りに手がかりはない）。
4. cb2 の後のホスト（検査）は B が +11.5 µs 長い（trace なしの stamp-b の読み出し 38.4 µs〔31.3〜40.5〕が、trace 下の 29.3 µs や stamp-a の 29.4 µs と合わない）。揺れとして扱い、原因は不明。
5. GPU 稼働 G の合計は B が約 +58 µs 大きい（4844.1 → 4901.9 µs。cb1 +464・cb2 −410）。空きの差 −291.5 µs と合わせて、wall の差は −233.7 µs（stamp の前 step の S15 → S15。5987.9 → 5754.2）。

空きは「cb の境界 2 回ぶんの固定的な遅れ」と「ホスト処理」の和で、B が減らしたのは後者が大半（−243 µs）。前者（待ちの上乗せ）は B でも約 586 µs 残る。

### 39.7 残る空き（B。約 0.85 ms）と減らす候補

残る空きの内訳（trace なし。B。和の行は step ごとの和、〔〕内は区間ごとの中央値）: 待ちの上乗せ 586 µs（待ち 1 が 268.4・待ち 2 が 315.7。trace 下ではこの部分が約 718 µs〔完了通知 330.9・待ちの復帰 123.1・commit から GPU 開始 253.2〕に伸びる）、ホスト 258 µs（cb1 の前 115〔step 間 17・begin 33・AdamW 準備と dropout マスク 41・アップロード 5・cb1 の encode 19〕、間 90〔読み出し・CE・書き込み 28・cb2 の encode 56〕、cb2 の後 62〔読み出し 38・検査 20〕）。

以下は測った値から見積もった上限の目安で、実装して測ったものではない（採否は所有者）。

| 候補 | 見込み（B・trace なしの区間から） | 条件・注意 |
|---|---|---|
| cb を 1 step 2 個から 1 個へ（CE・dlogits を GPU へ移す。段 2b 相当） | 最大 約 268 µs（待ち 1 の上乗せ 268.4）＋間のホスト約 28 µs（読み出し・CE・書き込み。S5 → S8 の step ごとの和 28.2）。step の約 5% | ホストの CE が cb をまたぐ依存で、GPU 側の CE・勾配が要る。encode 自体は残る。MLX GPU step_compile（5.203 ms）との差 0.55 ms の約半分に当たる |
| 次 step の入力の検査・AdamW 準備・dropout マスク・アップロード（約 97 µs）を、前の step の cb2 の GPU 実行中に済ませる | 楽観的な上限 約 80〜100 µs（前 step の S15 → S3 の step ごとの和 97.3。内訳は step 間 17・begin 33・準備 41・アップロード 5） | 全部は前倒しできない。cb2 の逆伝播が dropout マスク（`drop_mask`）と ids を読むため、先に書くには二重バッファが要る。`prepare_adamw` は前 step の `commit_adamw`（待ち 2 の後の検査の後）より後。非有限の検査の前に cb1 を commit しないこと（Diverged の復元の契約） |
| cb の encode の削減（事前に組んだコマンドの再利用など） | 最大 約 74 µs（encode の step ごとの和 73.7。内訳は cb1 19・cb2 の逆伝播 35・更新 21） | trace なしの値。dispatch 数を変えるカーネル構成の変更を伴う |
| 完了待ちの復帰の短縮（待ち方の変更） | trace 下の「完了通知 → 待ちの復帰」は 2 回ぶんの step ごとの和で 123.1 µs。trace なしの値は未測定 | 完了通知までの遅れ（330.9 µs）と commit から GPU 開始（253.2 µs）は OS・ドライバ側の固定的な遅れで、cb の個数を減らす以外に手がかりがない |
| 非有限の検査の読み出し（cb2 の後 62 µs） | 最大 約 62 µs | 完了後にしかできない検査。cb2 の GPU 側で済ませる設計が要る |

上の表の上 3 行（cb 1 個化 約 297 µs・次 step の準備の前倒し 80〜100 µs・encode の削減 約 74 µs）の上限の和は 450〜470 µs（B の step 5.75 ms → 約 5.3 ms）。検査の行（約 62 µs）と待ちの復帰の行は、設計・測定が要るため和に入れていない（検査を入れると 512〜532 µs）。MLX GPU step_compile の 5.203 ms は §38.3（2026-12-17 の同日の別 run）の値で、この回の run では測っていない。上限どうしの重なりや実装の費用は見ていないので、到達できる値ではない。

### 39.8 取り直し・パッチの影響・追加の集計

- 捨てて取り直した run: step 時間 1 件（round 1 の stamp-b。事後ゲートに別ジョブの Chrome ヘルパが出た。捨てた値 5746.2 µs。`steps/discarded-r1-stamp-b-0.jsonl`）。事前ゲートの発火 1 件（round 5 の plain-a の前。別ジョブの Chrome。静まるまで待った）。
- 計測後に集計で無効と判った trace: 3 本（tbase-a round 1・tbase-b round 2・tstamp-b round 2）。どれも「cb あたりの GPU 行が 1 でない」（cb の GPU 区間の行が 2〜3 に割れた cb が 1〜7 個ある）。規則どおり取り直した（tbase-a round 1・tbase-b round 2 は 1 回、tstamp-b round 2 は 2 回目で成立。捨てた trace は `trace-discarded/`）。割れを許して集計し直した感度確認（`sensitivity.txt`）では、捨てた 4 本の gap は A（tbase）1337.1・B 1030.2〜1060.8 µs で、成立した run の範囲と同程度だった。
- 中断なし。ほかのジョブは止めていない。
- 追加の集計（計測後に `aggregate_5228.py` へ足した。判定規則ではない）: 39.5 の trace なしの内訳（section 9）、39.2 の cb1 の前・cb2 の後の和（`r_pre`・`r_post`）、割れた cb の感度確認（`sensitivity`）。足す前の集計の判定値は変わっていない。
- レビュー指摘による集計の修正（判定規則は不変・再計測なし）: 複数の区間を足した値（39.2 の G1 + G2、39.5 の各行、39.6・39.7 の和）を区間ごとの中央値の和から step ごとの和の中央値に直した。あわせて有効な run が 3 未満を「不成立」にする規則・trace なしの stamp の run の下ろし方の hard 条件の検査を集計に入れた（どちらも今回の run では結果を変えない）。39.5 の値が数 µs〜12 µs 動いたが、結論（B の空きの減少の約 8 割が cb1 と cb2 の間のホスト処理、残る空きの約 7 割が cb の境界の固定的な遅れ）は変わらない。

### 39.9 制約

- 機体は Mac mini（M4）1 台・1 日・5 round。M5・M4 Max・CUDA・fill・層 a・b・d・eager・CPU・MLX は測っていない。MLX（5.203 ms）は §38 の値の再掲で、この回には測っていない。
- 区間はパッチ入りのホスト時刻と trace を結んだもので、「待ちの上乗せ」は待ち − G の差であり、G が trace 下と trace なしで同じとみなしている（trace なしの G は測れない）。
- 候補の見込みは上限の目安で、実装・測定していない。cb 内のカーネル別の時間は #5221（§37）の範囲で、ここでは見ていない。
- 「A の当たり表の構築・枝ごとの encode が B より長い」はコードの読みと区間の差で、dispatch 数・当たり表の構築時間は分けて測っていない。
- 採否と次の手（#5183）は決めていない。fandhe-edge-model には書いていない。

## 40. 再生 B の encode 削減と GPU 側の非有限検査の測定（#5235・#5238）

> **注記（2026-12-21）**: 本節の legacy 腕（`--replay-encode legacy`）の経路は削除済みで、lean が唯一の経路である。本節と `replay-encode-nonfinite/` の手順は、削除前の main でのみ再現できる。

encode の削減（#5254。R1〜R4。`--replay-encode lean|legacy`）と GPU 側の非有限検査（#5256。`--replay-nonfinite host|gpu`）を、2×2 の 4 腕（legacy-host・lean-host・lean-gpu・legacy-gpu）として同じ回・同じバイナリで測った。main `ba13c1128`（#5256 の後）・Apple M4（Mac mini）・T=135・batch 64・層 0・mask add・`--fused-pool public`・`--replay on --replay-lowering b`（全 run で明示）・5 round。コード（crates/・scripts/・公開面・依存・許容誤差）は変えていない。

**結論: GPU 側の非有限検査は step を短くし（#5238 の主判定は短縮。lean-host 5731.8 → lean-gpu 5603.5 µs、Δ 128.3 µs〔2.24%〕は S_pair 33.3 µs の約 3.9 倍）、encode の削減は、検査がホストの今の既定どうしでは step を変えなかった（#5235 の主判定は差なし。legacy-host 5741.5 → lean-host 5731.8 µs、Δ 9.7 µs は S_pair 33.3 µs の 0.29 倍）。encode の区間そのものは減った（trace なしの `cand_enc` 75.1 → 58.0 µs〔−17.0〕、trace の encoder 時間 121.3 → 79.9 µs〔−41.4〕）が、trace なしの step ではほかの区間の差に埋もれた。検査が GPU のときは削減の差が S_pair を超えた（副判定は短縮。Δ 32.6 µs・S_pair 28.3 µs）。GPU 検査では待ち 2 の後の検査の区間が 74.4 → 1.5 µs（−73.0）になり、待ち 2 も 74.6 µs 短くなった。両方を入れた lean-gpu は #5254 より前の相当（legacy-host）より 138.0 µs 短い（記録）。** 数字の出典は `docs/perf/logs/train-c3-breakdown-4701/replay-encode-nonfinite/aggregate.txt`。採否（GPU 検査を既定にするか）は所有者が決める（設計記録 `docs/metal-replay-nonfinite-gpu-check-design.md` §6 の 1）。

- 条件: Apple M4（Mac mini）・2026-12-17 UTC 19:08Z〜21:03Z（hw-lock〔owner `claude-5235`〕を全体で 1 回取得）、取り直しは 21:32Z〜21:41Z（取り直しごとに取得。待っている間は別の作業〔owner `claude-i5247`〕が持っていた）・5 round。1 round は plain（パッチなし・trace なし）・stamp（パッチあり・trace なし）・tstamp（パッチあり・trace）の各 4 腕の 12 run（奇数 round はこの順、偶数 round は逆順）。trace は warmup 10・計測 40 step・Thread Activity なし。#5228 のパッチなしの trace（tbase）は UTC の 1 暦日に収めるため取らなかった。
- 手順・区間の定義・判定規則は計測前に `replay-encode-nonfinite/PROCEDURE.txt` へ固定し、先にコミットした（`7bd70be6a`。測った後に規則を変えていない）。駆動 `driver.sh`・集計 `aggregate_5235.py`・パッチ `stamps.patch`（#5228 の 16 点に、検査部品の encode の前の 2 点 S16・S17 を足した 18 点）・`rec.sh.patch`・バイナリの sha256（`bin-sha256.txt`）・先行確認（`k/`）も同じ場所。
- 集計 `aggregate_5235.py` は、hard 条件の不成立を判定へ反映していなかった（記録するだけだった）。レビュー後に、PROCEDURE.txt 3.・4. の規則どおり、不成立の round・腕を有効性から外して比較を「判定不能」にするよう直した。このログの hard 条件の不成立は 0 件なので `aggregate.txt` も判定結果も変わらない（再実行して差分なしを確認）。`bin-sha256.txt` の `aggregate_5235.py` の sha256 は計測時（修正前）の値のまま。
- 正しさ（先行確認）: base・stamp × 4 腕の `--verify-replay 60`（metal・b）は 8 本とも rc=0・`"pass":true`（`k/summary.txt`）。
- hard 条件はすべて成立した（`aggregate.txt` の section 1 は「なし」）: all_finite・pad_row_zero・step 数・全 step の再生・待ち 2/step・batch 2/step・diverged 0・影の不一致 0・fallbacks は `state_not_imported` 1 件だけ・全 run に `"replay_lowering":"b"`・legacy の腕だけに `"replay_encode":"legacy"`・gpu の腕だけに `"replay_nonfinite":"gpu"`・同じ round の 12 run で loss_first が一致・stamps.tsv の行数（69／49）と境界の順序。
- 設計記録 `docs/metal-replay-encode-reduction-design.md` §6 の判定閾値の案（`cand_enc` −10 µs 以上・step +0.5% 以内）は承認されていない（同 §7 の 3）ため判定に使わず、`cand_enc` は記述として載せた。

### 40.1 step 時間（µs。plain。5 round の中央値、括弧は min–max）

| 腕 | step | round（r1〜r5） |
|---|---|---|
| legacy-host（#5254 より前の相当） | 5741.5（5730.5〜5744.9） | 5737.8・5744.9・5741.5・5742.0・5730.5 |
| lean-host（今の既定） | 5731.8（5705.0〜5738.3） | 5721.2・5731.8・5705.0・5738.3・5736.3 |
| lean-gpu | **5603.5**（5590.5〜5612.8） | 5603.5・5612.8・5590.5・5598.5・5603.7 |
| legacy-gpu | 5636.1（5612.4〜5640.7） | 5640.7・5628.2・5636.1・5637.0・5612.4 |

- パッチの影響（stamp ÷ plain − 1）: +0.08〜+0.45%。trace の影響（tstamp ÷ plain − 1）: +1.66〜+3.60%（5% を超えない）。
- §39 の B（plain 5748.5 µs・`312cdcda4`・別の回・別の版）は、この回の legacy-host と 7 µs の差（参考。判定には使わない）。

### 40.2 判定（Δ = med(左) − med(右)。正なら右の腕が短い。S_pair は 2 腕の round の範囲の大きい方）

| 対 | Δ（µs） | S_pair（µs） | 判定 |
|---|---|---|---|
| #5235 主: legacy-host − lean-host（encode の削減。検査はホスト） | +9.7（0.17%） | 33.3 | **差なし**（変わらない） |
| #5235 副: legacy-gpu − lean-gpu（encode の削減。検査は GPU） | +32.6（0.58%） | 28.3 | 短縮 |
| #5238 主: lean-host − lean-gpu（非有限検査。encode は削減あり） | +128.3（2.24%） | 33.3 | **短縮** |
| #5238 副: legacy-host − legacy-gpu（非有限検査。encode は削減なし） | +105.4（1.84%） | 28.3 | 短縮 |
| 記録: legacy-host − lean-gpu（両方） | +138.0 | 22.3 | （判定ではない） |
| 記録: 交互作用 (legacy-host − lean-host) − (legacy-gpu − lean-gpu) | −22.9 | — | （判定ではない） |

- #5235 の主判定の S_pair は lean-host の round の範囲（5705.0〜5738.3）で決まり、round 3 の lean-host（5705.0）がほかの 4 round（5721.2〜5738.3）より 16 µs 以上短い。
- #5235 は主判定（検査ホスト）が差なし、副判定（検査 GPU）が短縮で、2 つの判定が分かれた。交互作用 −22.9 µs は 2 つの S_pair（28.3・33.3 µs）より小さく、検査の方式で削減の効果が変わるとは言えない。lean-gpu と legacy-gpu の round の範囲も端で接している（5612.8 と 5612.4）。
- 観察（原因は見ていない）: stamp の run では、lean-host の待ち 2 の後の読み出し（+9.5 µs）と S6→S7 の区間（+12.2 µs）が legacy-host より長い。S6→S7 は legacy-host（16.0 µs）だけがほかの 3 腕（23.2〜28.2 µs）より短い。ホスト処理の合計の差は −2.5 µs で、wall の差 +24.0 µs（legacy-host − lean-host）は主に待ち 1・待ち 2 の差から来ている。

### 40.3 GPU 稼働と空き（Metal System Trace。tstamp の 5 run の中央値〔min〜max〕。µs）

| 区間 | legacy-host | lean-host | lean-gpu | legacy-gpu |
|---|---|---|---|---|
| G1（cb1 の GPU 時間） | 2214.6（2208.5〜2220.3） | 2209.9（2201.6〜2219.8） | 2206.2（2205.6〜2209.2） | 2210.0（2208.3〜2218.1） |
| G2（cb2 の GPU 時間） | 2671.0（2651.2〜2708.9） | 2673.4（2615.2〜2680.0） | 2639.2（2636.6〜2662.0） | 2647.2（2643.7〜2657.9） |
| GPU 稼働 G = G1 + G2 | 4889.1（4852.5〜4912.6） | 4877.4（4812.5〜4891.0） | 4847.4（4844.9〜4858.1） | 4856.6（4849.4〜4866.5） |
| gap1（cb1 と cb2 の間の空き） | 434.6（376.1〜457.9） | 400.5（302.9〜408.3） | 405.4（403.0〜410.9） | 434.5（431.8〜484.5） |
| gap0（cb2 の後〜次 cb1 の前の空き） | 581.1（525.0〜625.6） | 548.2（430.9〜557.5） | 486.0（478.5〜522.0） | 504.7（501.8〜514.8） |
| 空き合計 gap0 + gap1 | 1047.3（934.0〜1064.0） | 952.2（735.6〜974.7） | 910.2（879.5〜930.7） | 967.1（955.8〜985.9） |
| 周期 P | 5938.9（5762.1〜5962.2） | 5834.0（5560.2〜5861.3） | 5759.6（5732.8〜5781.6） | 5816.5（5813.1〜5850.5） |
| encoder 時間 enc1（cb1） | 29.5（26.1〜34.8） | 18.2（17.8〜22.7） | 20.7（19.4〜23.6） | 27.0（25.0〜29.0） |
| encoder 時間 enc2（cb2） | 94.9（83.3〜102.0） | 62.0（59.6〜74.2） | 66.1（61.8〜71.1） | 86.1（84.7〜87.0） |
| encoder 時間の和 enc | 121.3（108.4〜140.0） | 79.9（77.6〜94.5） | 89.2（79.2〜96.6） | 114.8（110.9〜115.3） |
| gap0: cb2 の GPU 終了 → 完了通知 | 179.5（141.0〜185.4） | 182.2（124.0〜184.5） | 155.5（155.0〜157.8） | 156.8（155.9〜157.5） |
| gap0: 完了通知 → 次 cb1 の encoder 作成（ホスト処理。待ち 2 後の検査を含む） | 241.7（238.0〜255.7） | 221.9（182.7〜226.3） | 179.0（172.0〜190.6） | 191.2（190.6〜192.8） |
| gap1: 完了通知 → cb2 の encoder 作成（ホスト処理） | 73.2（37.5〜76.5） | 63.0（24.4〜66.4） | 59.0（57.0〜63.6） | 72.1（71.0〜73.2） |

- encode の削減（trace 下。lean − legacy）: encoder 時間の和が −41.4 µs（検査ホスト。enc1 −11.3・enc2 −32.9）、−25.6 µs（検査 GPU）。空き合計は −95.1 µs・−56.8 µs、G は −11.7 µs・−9.2 µs。trace 下では encode が trace なしより約 1.5〜1.9 倍長く（`cand_enc` の tstamp ÷ stamp。`aggregate.txt` の section 6・7）、差も大きく出る。
- 非有限検査（trace 下。gpu − host）: 空き合計が −41.9 µs（lean）・−80.2 µs（legacy）、そのうち gap0 の「完了通知 → 次 cb1 の encoder 作成」が −42.9 µs・−50.5 µs。検査部品の dispatch を cb の最後に足したが、G はむしろ 30.0 µs・32.5 µs 短く（G2 が −34.2・−23.8 µs）、cb2 の GPU 終了から完了通知までも約 23〜27 µs 短い。検査部品の GPU 時間は同じ encoder の中で分けて測っていない。G2 と完了通知が短くなった理由は見ていない。
- cb 数は全 run で 1 step 2 個（cb1 のラベル `embed_conv_pool_multi_forward`・cb2 のラベル `gemm_weight_and_bias_grad`、cb あたり encoder 1 個。検査部品は同じ encoder の中に積まれる）。
- lean-host の round 4（取り直し後の run）は周期 5560.2 µs・空き 735.6 µs、legacy-host の round 1 は周期 5762.1 µs・空き 934.0 µs で、同じ腕のほかの run（lean-host 5809〜5861 µs、legacy-host 5936〜5962 µs）より短い。有効条件は満たすので除いていない。表は 5 run の中央値なので、この 1 本ずつの影響は小さい。

### 40.4 ホストの区間（stamp。trace なし・60 step。5 run の中央値〔min〜max〕。µs）

| 区間 | legacy-host | lean-host | lean-gpu | legacy-gpu |
|---|---|---|---|---|
| S3→S4 cb1 の encode（gpu は検査部品の encode を含む） | 19.2（19.0〜19.3） | 12.0（9.7〜12.3） | 10.3（10.1〜29.3） | 18.7（17.8〜19.9） |
| S8→S9 cb2 の encode 逆伝播 | 35.5（34.7〜36.5） | 30.3（29.8〜31.4） | 38.5（37.4〜56.4） | 36.7（35.0〜36.9） |
| S9→S10 cb2 の encode 更新・後処理（gpu は検査部品を含む） | 21.0（21.0〜21.2） | 16.5（16.5〜16.6） | 17.9（17.8〜22.2） | 22.4（22.2〜23.6） |
| うち検査部品の encode（S16→S4 と S17→S10 の中央値の和） | 0.0 | 0.0 | 2.1 | 2.2 |
| `cand_enc`（S3→S4 + S8→S10。step ごとの和） | 75.1（74.8〜76.5） | **58.0**（56.4〜59.2） | 66.9（66.1〜114.1） | 78.0（75.0〜78.9） |
| S5→S6 host_phase の読み出し | 8.4（8.2〜8.6） | 8.2（8.1〜8.4） | 2.0（1.6〜2.1） | 2.0（2.0〜2.2） |
| S6→S7 pooled の検査（gpu はフラグ）・CE・勾配 | 16.0（14.5〜17.8） | 28.2（24.1〜29.7） | 25.2（10.4〜25.5） | 23.2（19.5〜24.1） |
| S11→S12 待ち 2 後の読み出し（gpu はフラグ 1 語） | 39.7（36.4〜40.3） | 49.2（48.0〜49.9） | 1.1（0.8〜1.2） | 1.0（0.6〜1.1） |
| S12→S13 待ち 2 後の非有限の検査（gpu はフラグの判定） | 19.8（19.8〜19.9） | 19.8（19.8〜19.9） | 0.4（0.2〜0.4） | 0.3（0.1〜0.3） |
| 待ち 2 後の検査の区間 S11→S13 | 61.0（60.6〜61.4） | 74.4（73.2〜75.0） | **1.5**（1.1〜1.5） | 1.4（0.7〜1.5） |
| S4→S5 待ち 1 | 2489.2（2487.6〜2491.1） | 2475.1（2464.9〜2480.7） | 2471.0（2418.6〜2474.4） | 2476.5（2471.5〜2487.5） |
| S10→S11 待ち 2 | 3002.7（2999.3〜3012.6） | 2985.4（2984.1〜2990.7） | 2910.8（2875.9〜2921.4） | 2932.9（2926.5〜2936.6） |
| ホスト処理の合計（wall − 待ち 1 − 待ち 2） | 267.0（264.0〜269.5） | 269.5（268.8〜275.0） | 222.5（219.1〜268.5） | 216.8（216.0〜223.0） |
| wall（前 step の S15 → この step の S15） | 5768.0（5759.3〜5770.8） | 5743.9（5725.9〜5758.6） | 5609.5（5587.7〜5623.6） | 5635.6（5616.2〜5645.0） |

- encode の区間の減り（trace なし。lean − legacy）: `cand_enc` が −17.0 µs（検査ホスト。cb1 −7.2・逆伝播 −5.1・更新 −4.5）、−11.1 µs（検査 GPU）。設計記録 §6 の見込み（約 10〜31 µs）の範囲。R1〜R4 の内訳と 1 個あたりの単価は、スイッチが 4 案をまとめて切り替えるため分けていない。
- 検査の区間の減り（trace なし。gpu − host）: 待ち 2 後の検査の区間が −73.0 µs（lean）・−59.7 µs（legacy）、host_phase の読み出しが −6.2・−6.4 µs。検査部品の encode は約 2.1 µs 増えた。待ち 2 も −74.6 µs・−69.8 µs 短く、step の差（128.3・105.4 µs）は検査の区間と待ち 2 の短縮の両方から来ている。step の差が設計記録 §2.7 の上限（約 50〜62 µs）より大きいのは、待ち 2 も短くなったため。
- tstamp（trace 下）の同じ区間は `aggregate.txt` の section 7（`cand_enc` は legacy-host 140.2・lean-host 88.6 µs など。trace 下では encode が長い）。
- lean-gpu の round 3 の stamp の run だけ cb1 の encode・逆伝播の encode が長い（29.3・56.4 µs。ほかの 4 run は 10.1〜10.4・37.4〜39.1 µs）。表は 5 run の中央値なので影響は小さい。

### 40.5 取り直し・中断

- 事後ゲート（または rec.sh の内部ゲート）で捨てて取り直した trace の run: 6 回（round 1 の tstamp-lean-host・tstamp-lean-gpu・tstamp-legacy-gpu、round 3 の tstamp-lean-host・tstamp-lean-gpu〔2 回〕）。どれも同じ run を取り直して通った。このうち 4 回は記録が残り `trace-discarded/*-0` に置いた。round 3 の tstamp-lean-host の 1 回目と tstamp-lean-gpu の 2 回目は、記録の前に rec.sh の内部ゲートで止まり、データが無い。事前ゲートの発火は 7 回（ゲートの出力に別ジョブの node・Google Chrome のレンダラ〔STOP 行〕）。静まるまで待って流した。step 時間（plain・stamp）の取り直しは 0 件。ほかのジョブは止めていない。
- 計測後に集計で無効と判った trace: 3 本（tstamp-legacy-gpu round 2・tstamp-lean-host round 3・同 round 4）。どれも「cb あたりの GPU 行が 1 でない」（GPU 区間の行が割れた cb がある）。規則どおり同じ UTC 暦日のうちに `driver.sh retake` で取り直した（tstamp-lean-host は 1 回、tstamp-legacy-gpu round 2 は 1 回目も割れて 2 回目で成立。元は `trace-discarded/*-posthoc1`〔最初の run〕・`*-posthoc`）。
- 中断なし。

### 40.6 制約

- 機体は Mac mini（M4）1 台・1 日・5 round。M5・M4 Max・CUDA・下ろし方 A・eager・CPU・MLX は測っていない。
- encode の削減のスイッチは R1〜R4 をまとめて切り替えるので、分かるのは 4 案の合計だけ（設計記録 §6 の R ごとの単価は測っていない）。準備の前倒し（#5246・#5247）の後の測り直しも範囲外。
- ホストの区間はパッチ入りの値（stamp ÷ plain は +0.08〜+0.45%）。GPU 稼働・空き・encoder 時間は trace 下の値（step が 1.7〜3.6% 伸びる）。#5228 と違い、ホストの時刻と trace の時計は合わせておらず、空きの内訳は trace だけで切った粗い区間。
- lean-host の待ち 2 後の読み出し・CE の区間が legacy-host より長いこと、GPU 検査で G2 と完了通知の遅れが短くなることの理由は見ていない。
- 採否（GPU 検査を既定にするか。設計記録 `docs/metal-replay-nonfinite-gpu-check-design.md` §6 の 1）は決めていない。fandhe-edge-model には書いていない。

## 41. 再生 B の次 step の準備の前倒しの測定（#5248）

次 step の入力の検査（`check_inputs`）を、cb2 の投入後・待ち 2 の前（GPU の実行中）へ前倒しする入口（#5258。`--replay-prefetch off|l1|l2`）を、3 腕（off・l1・l2）として同じ回・同じバイナリで測った。main `e70e3bfb1`（#5260 の後。Metal の非有限検査は既定の GPU 側、encode は既定の lean。両フラグは渡さず既定のまま）・Apple M4（Mac mini）・T=135・batch 64・層 0・mask add・`--fused-pool public`・`--replay on --replay-lowering b`（全 run で明示）・5 round。待ちは全腕で 2 回のまま（所有者の決定。イシュー本文の「待ち 1 回」は古い記述）。コード（crates/・scripts/・公開面・依存・許容誤差）は変えていない。

**結論: step 時間は変わらなかった（#5248 の判定は 2 つとも差なし）。off 5590.4 µs → l1 5571.2 µs（Δ 19.2 µs〔0.34%〕・S_pair 50.0 µs・|Δ|/S_pair 0.38）、off → l2 5560.5 µs（Δ 29.9 µs〔0.53%〕・S_pair 50.0 µs・0.60）。値は l1・l2 とも短い向きだが、規則（Δ が S_pair を超えたら短縮）には届かない。記録の l1 − l2 も差なし（Δ 10.7 µs・S_pair 47.5 µs）。GPU 稼働 G は 3 腕で変わらず（4845.1・4847.2・4846.4 µs）、step の間の空き gap0（cb2 の GPU 終了 → 次の cb1 の GPU 開始）は trace 下で 483.6 → 446.6 µs（l1。−37.0）・439.8 µs（l2。−43.8）と、前倒しした処理（`check_inputs` の約 33 µs）の分だけ短くなった。ホストの区間では、入口の検査 `h_begin` が 32.9 → 2.0 µs（l1）・3.4 µs（l2）に減り、減った仕事は GPU の実行中（先読み `pf_total` 39.2・40.7 µs）に移った。前倒しで入口に残る指紋の突き合わせ（`fp_match`）は 1.9 µs（l1）・3.1 µs（l2）で、off の `check_inputs`（32.9 µs）の 6〜9%。** 数字の出典は `docs/perf/logs/train-c3-breakdown-4701/replay-prefetch/aggregate.txt`。採否（既定を前倒しにするか。設計記録 `docs/metal-replay-next-step-prefetch-design.md` §6 の 1）は決めていない。

- 条件: Apple M4（Mac mini）・2026-12-18 UTC 01:19Z〜02:32Z（hw-lock〔owner `claude-5248`〕を全体で 1 回取得）、取り直しは 02:33Z〜02:36Z（1 回。取り直しごとに取得）・5 round。1 round は plain（パッチなし・trace なし）・stamp（パッチあり・trace なし）・tstamp（パッチあり・trace）の各 3 腕の 9 run。各 kind の中の腕の順は round ごとに替えた（巡回ラテン方格: round 1 は off・l1・l2、2 は l1・l2・off、3 は l2・off・l1、4 は 1 の逆、5 は 2 の逆）。trace は warmup 10・計測 40 step・Thread Activity なし。パッチなしの trace は UTC の 1 暦日に収めるため取っていない。
- 比べているもの: off は先読みも cb2 の早期投入（`submit_device_work`）もしない。l1・l2 は両方行うので、Δ は 2 つの合算（スイッチが 1 つで、分けていない）。l1 は次の入力を `step_with_lookahead` で渡して先読みし、l2 は `step_submit` と `step_finish` の間に次のバッチの生成・次の seed の設定・先読みを呼び出し元が行う。
- 手順・区間の定義・判定規則は計測前に `replay-prefetch/PROCEDURE.txt` へ固定し、先にコミットした（`a80085b83`。測った後に規則を変えていない）。駆動 `driver.sh`・集計 `aggregate_5248.py`・パッチ `stamps.patch`（`run.rs` の `submit`・`run_first`・`run_second` に境界 17 点と積算 4 列を足したもの。§40 の `stamps.patch` は `step`・`run` 向けで、#5258 で `submit`・`finish` に分かれたため作り直した）・`rec.sh.patch`・バイナリの sha256（`bin-sha256.txt`）も同じ場所。
- 正しさ（先行確認）: base・stamp × 3 腕の `--verify-replay 60`（metal・b）は 6 本とも rc=0・`"pass":true`・`mismatch_elems` 0・再生 59 step。置き場の使用回数は l1・l2 とも staged 116・hits 58・discarded `{"export":58}`（`--verify-replay` は毎 step の export・import で置き場を捨てて先読みし直す）。off は `replay_prefetch*` のキーなし（`k/summary.txt`・`k/verify-replay-*.jsonl`。毎 step の行は `*.full.jsonl.gz`）。
- hard 条件はすべて成立した（`aggregate.txt` の section 1 は「なし」）: all_finite・pad_row_zero・step 数・全 step の再生・待ち 2/step・batch 2/step・diverged 0・影の不一致 0・fallbacks は `state_not_imported` 1 件だけ・全 run に `"replay_lowering":"b"` と `"replay_nonfinite":"gpu"`・`replay_encode` のキーなし・同じ round の 9 run で loss_first が一致・stamps の行数（69／49）と境界の順序。置き場の使用回数は plain・stamp の l1・l2 の 20 run が staged 68・hits 68・discarded `{}`、trace の l1・l2 の 10 run が 48・48・`{}`（warmup 10 + 計測 step − 2）、off の 15 run は `replay_prefetch*` のキーなし。

### 41.1 step 時間（µs。plain。5 round の中央値、括弧は min–max）

| 腕 | step | round（r1〜r5） |
|---|---|---|
| off（前倒しなし・早期投入なし） | 5590.4（5572.3〜5622.3） | 5622.3・5586.3・5591.8・5572.3・5590.4 |
| l1（`step_with_lookahead`） | 5571.2（5546.8〜5594.3） | 5588.5・5594.3・5564.3・5546.8・5571.2 |
| l2（`step_submit`・`step_finish`） | 5560.5（5550.5〜5576.4） | 5563.5・5550.8・5560.5・5576.4・5550.5 |

- パッチの影響（stamp ÷ plain − 1）: off +0.46%・l1 +0.16%・l2 +0.19%。trace の影響（tstamp ÷ plain − 1）: +3.02%・+2.80%・+2.72%（どれも 5% を超えない）。

### 41.2 判定（Δ = med(左) − med(右)。正なら右の腕が短い。S_pair は 2 腕の round の範囲の大きい方）

| 対 | Δ（µs） | S_pair（µs） | 判定 |
|---|---|---|---|
| 主: off − l1 | +19.2（0.34%） | 50.0 | **差なし**（変わらない） |
| 主: off − l2 | +29.9（0.53%） | 50.0 | **差なし**（変わらない） |
| 記録: l1 − l2 | +10.7（0.19%） | 47.5 | 差なし（判定ではなく記録） |

- 2 つの主判定の S_pair は off の round の範囲（5572.3〜5622.3）で決まり、round 1 の off（5622.3）がほかの 4 round（5572.3〜5591.8）より 30 µs 以上長い。この run は規則どおり除いていない。
- 参考（判定ではない）: round ごとの対の差（off − l1）は +33.8・−8.0・+27.5・+25.5・+19.2、（off − l2）は +58.8・+35.5・+31.3・−4.1・+39.9、（l1 − l2）は +25.0・+43.5・+3.8・−29.6・+20.7 µs。off − l1・off − l2 は 5 round のうち 4 round で正だが、規則は変えていない。
- trace 下の周期 P（記述）は off 5756.5・l1 5723.9・l2 5704.7 µs で、off − l1 が +32.6・off − l2 が +51.8 µs。ホストの wall（stamp。後述）は off − l1 が +33.2・off − l2 が +43.7 µs。plain の Δ（+19.2・+29.9 µs）よりやや大きいが、同じ向き。

### 41.3 GPU 稼働と空き（Metal System Trace。tstamp の 5 run の中央値〔min〜max〕。µs）

| 区間 | off | l1 | l2 |
|---|---|---|---|
| G1（cb1 の GPU 時間） | 2207.6（2201.7〜2208.8） | 2206.5（2202.7〜2208.1） | 2204.7（2204.2〜2211.9） |
| G2（cb2 の GPU 時間） | 2643.9（2633.4〜2649.6） | 2642.0（2640.5〜2649.6） | 2643.0（2631.7〜2645.6） |
| GPU 稼働 G = G1 + G2 | 4845.1（4833.8〜4854.4） | 4847.2（4846.1〜4856.2） | 4846.4（4839.5〜4853.7） |
| gap1（cb1 と cb2 の間の空き） | 404.3（339.5〜409.9） | 406.7（401.7〜412.2） | 411.3（403.5〜418.7） |
| **gap0（cb2 の後〜次 cb1 の前の空き。step の間）** | **483.6**（429.8〜496.1） | **446.6**（442.0〜453.3） | **439.8**（421.5〜454.8） |
| 空き合計 gap0 + gap1 | 914.0（782.7〜922.9） | 876.3（846.8〜888.0） | 864.6（851.3〜873.8） |
| 周期 P | 5756.5（5596.8〜5767.1） | 5723.9（5716.0〜5736.5） | 5704.7（5695.8〜5713.0） |
| encoder 時間の和 enc | 88.3（86.7〜90.6） | 88.0（82.7〜99.6） | 88.9（84.8〜94.6） |
| gap0: cb2 の GPU 終了 → 完了通知 | 154.2（127.7〜155.6） | 156.0（153.7〜159.6） | 155.5（153.8〜156.3） |
| gap0: 完了通知 → 次 cb1 の encoder 作成（ホスト処理。`c0_host`） | 169.5（143.3〜172.6） | 135.8（133.3〜137.1） | 125.1（122.0〜129.6） |
| gap0: encoder 終了 → GPU 開始 | 127.5（116.2〜129.3） | 128.1（125.7〜129.0） | 127.9（127.0〜128.9） |

- step の間の空きの減り（trace 下。off − 前倒し）: gap0 が l1 で −37.0 µs・l2 で −43.8 µs。その中身は `c0_host`（完了通知 → 次の cb1 の encoder 作成）の −33.6・−44.3 µs で、前倒しした `check_inputs`（約 33 µs）と、l2 では次のバッチの生成・seed の設定の移動分に当たる。通知の遅れ・encoder 終了から GPU 開始までは変わらない。空き合計は −37.6・−49.4 µs。cb1 と cb2 の間の gap1 は l1・l2 のほうが 2.4・7.0 µs 長い（記述。理由は見ていない）。
- GPU 稼働 G・encoder 時間は 3 腕で同じ（差は −2.1〜+0.8 µs・round の範囲内）。早期投入しても cb は 1 step 2 個・cb あたり encoder 1 個・GPU 行 1 個のまま（有効条件を全 run が満たした）。
- off の round 4 の trace は gap1 339.5・gap0 429.8・周期 5596.8 µs で、同じ腕のほかの 4 run（gap1 395.1〜409.9・gap0 465.9〜496.1・周期 5728.9〜5767.1 µs）より短い（plain の off も round 4 が 5572.3 µs で最短）。有効条件は満たすので除いていない。除くと off の gap0 は 487.9 µs になる（記述。表は 5 run の中央値）。

### 41.4 ホストの区間（stamp。trace なし・60 step。5 run の中央値〔min〜max〕。µs）

| 区間 | off | l1 | l2 |
|---|---|---|---|
| S0→S1 入口の照合と入力の検査 `h_begin` | 32.9（32.7〜33.1） | 2.0（2.0〜2.1） | 3.4（3.0〜3.5） |
| S1→S2 AdamW 準備 | 0.0（0.0〜0.0） | 0.1（0.0〜0.1） | 0.1（0.1〜0.1） |
| S2→S3 dropout マスク | 40.9（40.9〜41.0） | 40.9（40.9〜40.9） | 46.7（46.0〜46.9） |
| S3→S4 アップロード | 7.2（6.5〜7.2） | 7.2（4.5〜7.2） | 7.3（6.4〜7.4） |
| `cand_enc`（cb1・逆伝播・更新の encode） | 67.0（66.5〜70.8） | 68.5（66.0〜71.3） | 68.4（67.9〜68.5） |
| S11→S12 cb2 の早期投入（off は何もしない） | 0.0（0.0〜0.0） | 4.6（4.5〜4.7） | 4.6（4.5〜4.6） |
| S12→S13 submit の戻り → finish の入口（GPU 実行中のホストの仕事） | 0.2（0.2〜0.2） | 39.6（39.0〜39.6） | 53.4（53.0〜53.7） |
| S13→S14 待ち 2（off は commit を含む） | 2912.4（2909.7〜2919.1） | 2872.0（2867.6〜2873.9） | 2855.3（2845.3〜2860.4） |
| `to_w2`（cb2 の encode の終わり → 待ち 2 の復帰） | 2912.7（2909.9〜2919.3） | 2915.2（2911.6〜2926.6） | 2912.8（2909.5〜2920.2） |
| `host_exposed`（wall − 待ち 1 − `to_w2`。GPU と重ならないホスト処理） | 218.7（216.7〜220.9） | 185.3（182.2〜190.0） | 178.0（177.7〜181.1） |
| `caller`（前 step の S16 → この step の S0。バッチ準備・seed ほか） | 34.8（32.9〜36.0） | 33.9（33.7〜35.7） | 19.3（19.0〜19.3） |
| wall（前 step の S16 → この step の S16） | 5613.8（5586.4〜5631.3） | 5580.6（5565.1〜5590.4） | 5570.1（5563.4〜5573.8） |
| 先読み（`stage_input`）の合計 `pf_total` | 0.0 | 39.2（38.6〜39.3） | 40.7（40.6〜41.1） |
| うち指紋の作成（`Fingerprint::of`）`pf_fp` | 0.0 | 1.4（1.3〜1.4） | 1.3（1.3〜1.3） |
| 入口の指紋の突き合わせ `fp_match` | 0.0 | 1.9（1.9〜2.0） | 3.1（2.8〜3.2） |
| 入口の `check_inputs`（先読みが使われなかったとき）`ci` | 32.9（32.6〜33.1） | 0.0 | 0.0 |

- 相殺の内訳（trace なし。off − 前倒し）: 入口の検査 `h_begin` が −30.9 µs（l1）・−29.5 µs（l2）、`host_exposed` が −33.4・−40.7 µs、wall が −33.2・−43.7 µs。off の `check_inputs` 32.9 µs は、l1・l2 では GPU の実行中の先読み（`pf_total` 39.2・40.7 µs。うち指紋の作成 1.3〜1.4 µs）に移り、cb2 の GPU 時間のうちに収まる（`to_w2` は 3 腕で 2912.7〜2915.2 µs と同じ、待ち 2 が 40.3・57.0 µs 短い）。先読みを使うために入口に残る指紋（ids・targets・マスクの全ビット）の突き合わせ `fp_match` は 1.9 µs（l1）・3.1 µs（l2）で、off の `check_inputs`（32.9 µs）の 6%・9%。cb2 の早期投入 `submit_device_work` の呼び出し自体は 4.6 µs（待ち 2 の commit が前に出たもので、`to_w2` は変わらない）。先読みと指紋の作成は、入口で突き合わせるための仕事で、off には無い。
- l1 と l2 の違い: l2 は次のバッチの生成・seed の設定も GPU の実行中に行うので、`caller` が 33.9 → 19.3 µs、`S12→S13` が 39.6 → 53.4 µs になった。wall は l1 − l2 が +10.5 µs（plain の Δ は +10.7 µs）。
- 前倒ししない処理のうち、AdamW 準備は 0.0〜0.1 µs、dropout マスクは 40.9 µs（l2 だけ 46.7 µs）、アップロードは 7.2 µs（設計記録 §6 の 5 の「準備とマスクの内訳」）。
- tstamp（trace 下）の同じ区間は `aggregate.txt` の section 7（`h_begin` は off 39.4・l1 2.7・l2 2.4 µs、`pf_total` 40.3・41.3 µs、`fp_match` 2.5・2.3 µs など。trace 下では encode が長い）。

### 41.5 取り直し・中断・ゲート

- 事後ゲート（または rec.sh の内部ゲート）で捨てた run: 0 件。事前ゲートの発火: 0 回。ps ゲート（`ps_gate_c3_4833.sh`・`ps_gate_allusers.sh`）の STOP は事前・事後とも 0 回。ほかのジョブは止めていない。
- 計測後に集計で無効と判った trace: 1 本（tstamp-off round 2。「cb あたりの GPU 行が 1 でない」＝GPU 区間の行が割れた cb がある）。規則どおり同じ UTC 暦日のうちに `driver.sh retake 2 tstamp-off` で取り直し、成立した（元は `trace-discarded/` に置き commit していない）。取り直し前は off の trace が 4 run で、gap0 は 479.0 µs だった。
- 中断なし。

### 41.6 制約・未解明

- 計測後に足した記述（PROCEDURE.txt の規則にはなく、判定には使っていない）: 41.2 の round ごとの対の差、41.3 の off の round 4 を除いた gap0。
- 計測後に集計の区間の取りこぼし（`wall`・`host_total`・`host_exposed`・`caller` が最初の計測 step を落とした 59 件〔tstamp は 39 件〕の中央値だった）を直し、41.4 の値と上の wall の差を更新した（60 件〔tstamp は 40 件〕。判定・41.1〜41.3 の値は変わらない）。trace の gap0・gap・周期 P・c0_* は、最後の step の次の cb1 が trace に無いので 39 件の中央値のまま（手順どおり）。
- 機体は Mac mini（M4）1 台・1 日・5 round。M5・M4 Max・CUDA・下ろし方 A・eager・CPU・MLX は測っていない。L3（非同期 upload）・L4（dropout マスクの前倒し）は #5258 で入れていないので測っていない。
- スイッチが早期投入と先読みをまとめて切り替えるため、効果（または効果の無さ）の内訳は分からない。plain の Δ（+19.2・+29.9 µs）は S_pair（50.0 µs）に届かず「差なし」。設計記録の見込み（L1 約 33・L2 約 33〜50 µs）は、plain の Δ より、stamp の wall の差（+33.2・+43.7 µs）や trace の周期 P の差（+32.6・+51.8 µs）に近い。見込みはこの回の判定には使っていない。
- ホストの区間はパッチ入りの値（stamp ÷ plain は +0.16〜+0.46%）。stamp の書き込みが S16 → 次の S0 に入る。GPU 稼働・空きは trace 下の値（step が 2.7〜3.0% 伸びる）で、plain の step 時間とは別に書いた。tstamp の wall は off 5759.5・l1 5720.5・l2 5711.5 µs で、stamp より長い。
- 指紋の突き合わせ（`fp_match`）は stamp の積算で測った値で、パッチ入り。l2 の `fp_match`（3.1 µs）が l1（1.9 µs）より長いこと、l2 の dropout マスクの区間（46.7 µs）が off・l1（40.9 µs）より 5.8 µs 長いこと（tstamp では 3 腕とも 48.3〜49.4 µs で差なし）、l1・l2 の gap1 が off より 2.4〜7.0 µs 長いことの理由は見ていない。
- AdamW 準備の前倒し（設計記録 §1.1 の (b)）は #5258 に無いので測っていない。

## 42. 全部入りの再生を MLX の step_compile と同じ回で測る（#5249）

encode の削減（#5254）・GPU 側の非有限検査（#5256）・次 step の準備の前倒し（#5258。l2）をすべて入れた再生（段 2a・Metal・下ろし方 B。以下 allin）を、同じバイナリの default（前倒しだけ off）・b38（§38 の B 相当）・eager、同じ回に測った MLX 0.32.2 の step・step_compile と並べて測った。main `8d0c63853`（#5261 の後。crates/・scripts/ は #5260 の後の `e70e3bfb1` と同じ）・Apple M4（Mac mini）・T=135・batch 64・層 0・mask add・`--fused-pool public`・warmup 10・60 step・5 round。CE の GPU 化は #5232 の所有者の判断で行わない（測っていない）。コード（crates/・scripts/・公開面・依存・許容誤差）は変えていない。

**結論: 主判定（#5249）は「allin が長い」。allin の step 時間は 5555.9 µs で、MLX GPU step_compile の 5222.5 µs より Δ +333.4 µs（mlx_compile 比 +6.38%）長く、S_pair 45.9 µs の約 7.3 倍。5 round とも allin のほうが長い（差は +310.7〜+346.3 µs）。記録の対では、allin は MLX GPU step（6574.1 µs）より 1018.2 µs（15.5%）短く、b38（§38 の B 相当。5757.3 µs）より 201.4 µs（3.5%）短く、default（前倒しだけ off。5596.4 µs）より 40.5 µs（0.72%）短く〔S_pair 21.0 µs の約 1.9 倍〕、eager（11239.0 µs）より 5683.1 µs（50.6%）短い。ratio は allin ÷ mlx_step 0.845・÷ mlx_compile 1.064。GPU 稼働 G は allin が 4843.8 µs（trace 下）で、mlx_compile の step の 0.927 倍。allin の GPU の空き（gap0 + gap1）は 847.3 µs（周期 P の 14.9%）で、b38 の 1042.5 µs から 195.2 µs 減った。空きの約 67% は cb の境界ごとの固定的な遅れ（完了通知 299.7 µs・encoder 終了から GPU 開始 252.5 µs）で、ホスト処理は約 22%（180.0 µs）、encoder 時間は約 11%（89.4 µs）。** 数字の出典は `docs/perf/logs/train-c3-breakdown-4701/allin-vs-mlx/aggregate.txt`。採否と次の手は決めない（所有者が決める）。

- 条件: Apple M4（Mac mini）・2026-12-18 UTC 03:54Z〜06:40Z（hw-lock〔owner `claude-5249`〕を全体で 1 回取得。ほかの owner はいなかった）、取り直しは 06:42Z〜06:44Z（1 回。取り直しごとに取得）・5 round。1 round は plain の 6 run（allin・default・b38・eager・mlx_step・mlx_compile。腕の順は固定表で round ごとに替えた）と trace の 2 run（allin・b38。round 1・3・5 は allin → b38、2・4 は逆）。trace は warmup 10・計測 40 step・Thread Activity なし。
- 腕のフラグ（fandhe-ai は共通の `--device metal --layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool public` の後）: allin は `--replay on --replay-lowering b --replay-prefetch l2`（encode は lean・非有限検査は GPU の既定）、default は `--replay on --replay-lowering b --replay-prefetch off`、b38 は `--replay on --replay-lowering b --replay-encode legacy --replay-nonfinite host --replay-prefetch off`（§40 の legacy-host と同じ指定）、eager は `--replay off`。MLX は `~/mlx-c3/c3_bench.py --device gpu --mode step|step_compile`（§38 と同じ呼び出し。0.32.2）。
- 手順・区間の定義・判定規則は計測前に `allin-vs-mlx/PROCEDURE.txt` へ固定し、先にコミットした（`74143a251`。測った後に規則を変えていない。集計は計測後に 1 点だけ直した〔42.7〕。バイナリ・駆動・集計の sha256 は `bin-sha256.txt`〔集計は Mac で流した版のもの〕。Mac で流した `driver.sh`・`aggregate_5249.py`・`rec.sh.patch` は 74143a251 のコミット済みの版と一致）。駆動 `driver.sh`・集計 `aggregate_5249.py`・`rec.sh.patch`・先行確認（`k/`）も同じ場所。固定の前に、同じ driver.sh を 1 round 流す動作確認をした（値は使っていない。1 回目は MLX の `--mode` を作る `$(case ... esac)` が Mac の bash 3.2 で構文エラーになったので関数に直した）。
- 正しさ（先行確認）: allin・default・b38 の `--verify-replay 60`（metal）は 3 本とも rc=0・`"pass":true`・`mismatch_elems` 0・`max_abs_diff` 0・再生 59 step。allin の置き場の使用回数は staged 116・hits 58・discarded `{"export":58}`、default・b38 は `replay_prefetch*` のキーなし（`k/summary.txt`・`k/verify-replay-*.jsonl`。毎 step の行は `*.full.jsonl.gz`）。
- hard 条件はすべて成立した（`aggregate.txt` の section 1 は「なし」）: all_finite・pad_row_zero・step 数・allin・default・b38 の全 step の再生・待ち 2/step・batch 2/step・diverged 0・影の不一致 0・fallbacks は `state_not_imported` 1 件だけ・`"replay_lowering":"b"`・allin と default は `replay_encode` のキーなし・`"replay_nonfinite":"gpu"`、b38 は `"replay_encode":"legacy"` で `replay_nonfinite` のキーなし・allin だけ `"replay_prefetch":"l2"`（plain は staged = hits = 68・discarded `{}`、trace は 48・48・`{}`）・eager に `replay*` のキーなし・MLX は device=gpu・mode が腕のとおり・n=60・同じ round の fandhe-ai の 4 腕（plain と trace）で loss_first が一致（2.1988368。MLX は別実装なので比べない）。
- 比べているもの: allin − b38 の Δ は 3 候補（encode・GPU 検査・前倒し）の合算で、内訳は分からない（個別の効果は #5235・#5238・#5248 の回〔§40・§41〕）。allin − default は前倒し（早期投入と先読み）の効果の記録。

### 42.1 step 時間（µs。plain。5 round の中央値、括弧は min–max）

| 腕 | step | round（r1〜r5） |
|---|---|---|
| allin（全部入り。l2） | 5555.9（5545.8〜5566.8） | 5564.7・5555.9・5545.8・5566.8・5547.8 |
| default（前倒しだけ off） | 5596.4（5594.0〜5613.9） | 5613.9・5596.4・5611.7・5595.9・5594.0 |
| b38（§38 の B 相当） | 5757.3（5750.6〜5769.5） | 5757.3・5750.6・5769.5・5754.8・5759.6 |
| eager（公開メソッド） | 11239.0（11226.8〜11334.4） | 11239.0・11245.7・11226.8・11334.4・11234.2 |
| MLX GPU step | 6574.1（6564.9〜6610.7） | 6610.7・6564.9・6566.3・6574.1・6580.1 |
| MLX GPU step（`mx.compile`） | 5222.5（5210.2〜5256.1） | 5218.4・5222.5・5230.6・5256.1・5210.2 |

- 参考（別の日・別の版の値。この回の判定には使っていない）: §38 の B は 5753 µs（`ea80d7fd9`）、MLX GPU step は 6536 µs・step_compile は 5203 µs、§41 の l2 は 5560.5 µs（`e70e3bfb1`）。

### 42.2 判定（Δ = med(allin) − med(右)。負なら allin が短い。S_pair は 2 腕の round の範囲の大きい方で、round は除かない）

| 対 | Δ（µs） | S_pair（µs） | \|Δ\|/S_pair | 判定 |
|---|---|---|---|---|
| **主: allin − mlx_compile** | **+333.4**（mlx_compile 比 +6.38%） | 45.9 | 7.26 | **allin が長い** |
| 記録: allin − default | −40.5（default 比 −0.72%） | 21.0 | 1.93 | allin が短い（記録） |
| 記録: allin − b38 | −201.4（b38 比 −3.50%） | 21.0 | 9.59 | allin が短い（記録） |
| 記録: allin − eager | −5683.1（eager 比 −50.57%） | 107.6 | 52.82 | allin が短い（記録） |
| 記録: allin − mlx_step | −1018.2（mlx_step 比 −15.49%） | 45.8 | 22.23 | allin が短い（記録） |

- 主判定の S_pair は mlx_compile の round の範囲（5210.2〜5256.1 の 45.9 µs）で決まり、allin の範囲（21.0 µs）より広い。round ごとの allin − mlx_compile は +346.3・+333.4・+315.2・+310.7・+337.6 µs で、5 round とも正。
- 参考（判定ではない）: round ごとの allin − default は −49.2・−40.5・−65.9・−29.1・−46.2、allin − b38 は −192.6・−194.7・−223.7・−188.0・−211.8 µs で、どちらも 5 round とも負。
- 判定の語は PROCEDURE の 3.（allin と MLX は別実装なので、前後の比較の語〔短縮・悪化〕でなく「allin が長い／差なし／allin が短い」）。

### 42.3 比（同じ回・同じ機体。med ÷ med）

| fandhe-ai | ÷ MLX GPU step | ÷ MLX GPU step_compile |
|---|---|---|
| allin | 0.845 | 1.064 |
| default | 0.851 | 1.072 |
| b38 | 0.876 | 1.102 |
| eager | 1.710 | 2.152 |

- allin は MLX GPU step より 1018.2 µs 速く、step_compile より 333.4 µs 遅い。
- 補足: MLX の AdamW は bias 補正なしの式で、fandhe-ai は補正ありなので、MLX との比は補正の差を含む（補正を切る切替は測定器になく、補正なしの対照は行っていない。§35.5・§38.6 と同じ）。eager の `step_us` は計時の外の処理を含まず、再生の `step_us` は step 全体を測る（§35.5・§38.6 と同じ）。

### 42.4 GPU 稼働と空きの内訳（Metal System Trace。allin・b38 各 5 run の中央値〔min〜max〕。µs。パッチなし・warmup 10・計測 40 step）

| 区間 | allin | b38 |
|---|---|---|
| G1（cb1 の GPU 時間） | 2203.2（2197.8〜2211.4） | 2216.4（2214.3〜2219.2） |
| G2（cb2 の GPU 時間） | 2634.8（2614.7〜2645.1） | 2688.3（2674.7〜2699.2） |
| GPU 稼働 G = G1 + G2 | 4843.8（4809.5〜4848.4） | 4896.6（4879.0〜4900.8） |
| gap1（cb1 と cb2 の間の空き） | 407.9（370.6〜411.7） | 444.6（438.2〜452.1） |
| gap0（cb2 の後〜次 cb1 の前の空き。step の間） | 429.9（363.5〜438.8） | 578.2（563.4〜605.8） |
| 空き合計 gap0 + gap1 | 847.3（732.1〜857.9） | 1042.5（1007.2〜1048.1） |
| 周期 P | 5684.2（5536.4〜5690.3） | 5929.2（5898.7〜5950.2） |
| encoder 時間の和 enc（enc1 + enc2） | 88.6（83.0〜102.1） | 116.6（111.6〜122.2） |
| gap1: GPU 終了 → 完了通知（`c1_notify`） | 144.4（120.2〜145.6） | 147.3（142.3〜148.9） |
| gap1: 完了通知 → cb2 の encoder 作成（ホスト。`c1_host`） | 60.1（27.0〜65.5） | 76.0（74.8〜76.1） |
| gap1: encoder 終了 → GPU 開始（`c1_start`） | 126.7（124.6〜130.3） | 128.7（126.0〜130.4） |
| gap0: GPU 終了 → 完了通知（`c0_notify`） | 155.3（126.5〜157.8） | 182.8（175.8〜183.9） |
| gap0: 完了通知 → 次 cb1 の encoder 作成（ホスト。`c0_host`） | 119.9（84.3〜120.9） | 232.0（229.5〜238.8） |
| gap0: encoder 終了 → GPU 開始（`c0_start`） | 125.8（121.9〜130.6） | 126.5（125.5〜128.9） |
| trace 下の step（jsonl の step_us_median） | 5684.3（5552.6〜5696.9） | 5931.1（5907.5〜5939.2） |

- trace の影響（trace 下 ÷ plain − 1）: allin +2.31%・b38 +3.02%（どちらも 5% 以内）。10 run とも有効条件（cb の行数・周期と jsonl の差 5% 以内。差は −0.29〜+0.20%）を満たした。gap0・gap・P・`c0_*` は次 step の cb1 を使うので 39 step 分（定義）、G・gap1・enc・`c1_*` は 40 step 分。
- allin − b38（trace 下の中央値の差。記述）: G −52.8（G1 −13.1・G2 −53.5。理由は見ていない）・gap0 −148.3（`c0_host` −112.2・`c0_notify` −27.5）・gap1 −36.8（`c1_host` −15.9）・空き合計 −195.2・enc −28.0・周期 P −245.0 µs。plain の step の差（−201.4 µs）と同じ向き。
- allin の round 1 の trace だけ gap0 363.5・gap1 370.6・P 5536.4 µs で、round 2〜5（gap0 418.0〜438.8・gap1 402.8〜411.7・P 5674.6〜5690.3 µs）より短い（`c1_host` 27.0、`c0_host` 84.3 µs も短い）。有効条件は満たすので除いていない。除くと allin の gap0 は約 430・gap1 は約 409 µs になる（記述。表は 5 run の中央値）。
- trace の G の比: allin の G ÷ mlx_compile の step = 0.927、÷ mlx_step = 0.737（b38 は 0.938・0.745）。MLX 側の GPU 稼働は測っていない。

**allin の残る空き（trace 下の中央値。記述）**: gap1 407.9 µs = 完了通知 144.4 + ホスト 60.1 + encoder（enc2）68.9 + GPU 開始 126.7、gap0 429.9 µs = 完了通知 155.3 + ホスト 119.9 + encoder（enc1）20.5 + GPU 開始 125.8。区間ごとの中央値の和は 821.6 µs（gap の 847.3 µs と、中央値が加法的でないぶんの 25.7 µs ずれる）。その内訳（和に対する割合）は、cb の境界ごとの固定的な遅れ（完了通知の 2 回と GPU 開始の 2 回）552.2 µs（67%）・ホスト 180.0 µs（22%）・encoder 89.4 µs（11%）。

### 42.5 次に減らせる候補（見込みは推定で、判定ではない）

以下は 42.4 の trace 下の値から見積もった上限の目安で、実装・測定していない（採否は所有者）。ホストの中身の分解（入口の検査・dropout マスク・アップロードなど）は、この回はパッチを当てていないので測っていない。

| 候補 | 見込み（allin の trace 下の区間から） | 条件・注意 |
|---|---|---|
| cb を 1 step 2 個から 1 個へ（CE・dlogits を GPU へ移す。段 2b 相当） | 上限 約 271〜331 µs（gap1 の完了通知 144.4 + GPU 開始 126.7 = 271.1。ホスト `c1_host` 60.1 を足すと 331.2） | CE の GPU 化は #5232 の所有者の判断で行わない。encode と GPU 側の CE の時間は残る。trace 下の区間から見積もった値で、plain の Δ（mlx_compile との差 333.4 µs）とは測り方が違い、そのまま差し引けない |
| 完了通知・GPU 開始の遅れ（cb の境界ごとの固定的な遅れ。2 境界ぶんで 552.2 µs） | cb の個数を減らす以外に手がかりがない（§39.7 と同じ） | 1 行目の候補と重なる（同じ境界の遅れ） |
| `c0_host` 119.9 µs（待ち 2 の後の読み出し・検査・`commit_adamw`・AdamW 準備・dropout マスク・アップロード・cb1 の前のホスト処理） | この回は分解していない（パッチ入りの測定が要る） | dropout マスク・アップロードの前倒し（L3・L4）は #5258 に入っていない。cb2 の逆伝播がマスクを読むため二重バッファが要る（§39.7 の条件と同じ）。参考として、§41.4 の l2 の値（別の回・パッチ入り。この回の内訳にも判定にも使っていない）では dropout マスクが 46.7 µs、アップロードが 7.3 µs |

- 1 行目の上限は plain の Δ と同じ大きさ（約 270〜330 µs）だが、重なり・実装の費用・到達できるかは見ていない。到達できる値ではなく、MLX の step_compile に並べるという判定でもない。

### 42.6 取り直し・中断・ゲート

- 事後ゲート（または rec.sh の内部ゲート）で捨てて取り直した run: 4 件。plain の b38 が round 2 と round 4（別ジョブの cargo・rustc が STOP に出た。捨てた値は `steps/discarded-*`〔commit していない〕）、trace の allin が round 5 で 2 回（別ジョブの Chrome の Renderer ヘルパが 12〜101% の CPU。3 回目で成立）。どれも規則どおり同じ run を取り直して成立した。
- 事前ゲートの発火: 65 回（`driver.log` の `gate fired`）。別ジョブの Chrome のヘルパ（約 100% の CPU を断続的に使う）が主で、静まるまで待った。最長は round 5 の trace で、allin は 3 回の待ち（04:56Z から 05:57Z まで約 1 時間。途中に捨てた 2 回の取り直しがある）、b38 は 1 回の待ち（05:59Z〜06:39Z の約 40 分）。PROCEDURE は「最大 40 分」としたが、driver.sh の実際の上限は 1 回の待ちあたり発火 40 回（約 60 分）で、b38 の待ちはその文面の上限（40 分）に達していた。この文面と駆動の差は逸脱として記録する。round 5 の trace は plain の後 1〜1.7 時間かけて取った（判定に使う plain には影響しない。trace の記述にだけ関わる）。ほかのジョブは止めていない・kill していない。
- 計測後に集計で無効と判った trace: 1 本（trace-b38 round 3。「cb あたりの encoder・GPU 行が 1 でない」＝GPU 区間の行が割れた cb がある）。規則どおり同じ UTC 暦日のうちに `driver.sh retake 3 trace-b38` で取り直し、成立した（元は `trace-discarded/` に置き commit していない）。取り直し前は b38 の trace が 4 run で、gap0 は 565.5 µs、空き合計は 1013.8 µs だった。
- 中断なし。

### 42.7 制約・未解明

- 機体は Mac mini（M4）1 台・1 日・5 round。M5・M4 Max・CUDA・CPU・下ろし方 A・fill・層 a・b・d は測っていない。MLX 側の GPU 稼働・空きは測っていない。
- ホストの区間（stamp）は測っていない。allin の `c0_host`・`c1_host` の中身は分からない（§41.4 の値は別の回・別のパッチ入りの値で、この回の内訳にも判定にも使っていない）。
- 3 候補を 1 つの腕に入れているので、allin − b38 は合算で内訳は分からない。allin − default は前倒し（早期投入と先読み）の合算。
- MLX の AdamW は bias 補正なしの式、eager の `step_us` は計時の外の処理を含まない（42.3）。loss は MLX と比べていない（別実装）。
- 計測後に足した記述（PROCEDURE.txt の規則にはなく、判定には使っていない。`aggregate.txt` の値からの手計算）: 42.2 の round ごとの対の差、42.4 の allin の round 1 を除いた gap0・gap1 と、残る空きの内訳（固定的な遅れ 552.2・ホスト 180.0・encoder 89.4 µs の和と割合）、42.5 の見積もり。結論の割合（約 67%・22%・11%）も同じ手計算で、`aggregate.txt` の section 5.2 の区間の値の和。
- 計測後に集計の hard 条件の伝播を直した（レビュー指摘）: trace の run の `example.jsonl` の hard 条件の違反（all_finite・再生条件など）と trace の run の欠けが、記録と trace の除外だけで腕の hard 条件に登録されず、その腕を含む比較を判定不能にしていなかった。登録して判定不能にした（cb の行数・周期など trace の質の不成立は従来どおり trace の記述から外すだけ）。この回は hard 条件の不成立が 0 件なので、判定・`aggregate.txt`・42.1〜42.6 の値は変わらない（再集計して同一）。集計の self-test に伝播のケースを足した。
- trace は allin・b38 だけ（default・eager・MLX は取っていない）。trace の下では step が 2.3〜3.0% 伸びる。GPU 稼働・空きは trace 下の値で、plain の step 時間とは別に書いた。
- 未解明: allin の G が b38 より 52.8 µs（G2 は 53.5 µs）小さい理由、allin の round 1 の trace だけ空きが短い理由、allin のほうが長い 333.4 µs のうち MLX の step_compile が持たない部分の内訳（MLX のカーネル構成・GPU の空きを測っていない）。
- 採否と次の手は決めていない。fandhe-edge-model には書いていない。

## 43. 再生の spin の待ちを MLX の step_compile と同じ回で測る（#5269）

§42 の全部入りの再生（段 2a・Metal・下ろし方 B・encode lean・GPU 側の非有限検査・前倒し l2）の待ち方を、`waitUntilCompleted`（wait）と status の spin（spin。`docs/metal-replay-wait-spin-design.md` の段階 1・形 (i)。cb 1 個あたり 20 ms の予算を超えたら wait に戻る）の 2 腕にして、同じ回に測った MLX 0.32.2 の step・step_compile と並べた。main `0bff5f4f4`（#5272〜#5275 の後）・Apple M4（Mac mini）・T=135・batch 64・層 0・mask add・`--fused-pool public`・warmup 10・60 step・5 round。コード（crates/・scripts/・公開面・依存・許容誤差）は変えていない。段階 2（形 (ii)）は測っていない。

**結論: 判定 1（spin − wait）は「spin が短い」。allin_spin の step 時間は 5326.9 µs で、allin_wait の 5563.8 µs より Δ −236.9 µs（wait 比 −4.26%）短く、S_pair 21.0 µs の約 11.3 倍。5 round とも spin のほうが短い（差は −225.8〜−253.8 µs）。判定 2（spin − mlx_compile）は「spin が長い」。spin は MLX GPU step_compile の 5206.0 µs より Δ +120.9 µs（+2.32%）長く、S_pair 37.5 µs の約 3.2 倍（5 round とも正。+112.0〜+153.2 µs）。同じ回の wait − mlx_compile は +357.8 µs（記録）なので、MLX step_compile との差は約 3 分の 1 になった。trace 下では、完了通知の遅れ（c1_notify・c0_notify）は 145.0・155.5 → 111.5・121.0 µs（各 −33.5・−34.5）、GPU 開始の遅れ（c1_start・c0_start）は 129.6・127.0 → 119.0・116.4 µs（各 −10.6）で、4 つの和（固定的な遅れ）は 563.0 → 468.5 µs（−94.5）。完了通知の後のホスト処理（c1_host・c0_host）も −47.8・−61.6 µs 減り、GPU の空き（gap0 + gap1）は 846.5 → 613.6 µs（−232.9）。代わりに CPU 時間はプロセス全体で 0.04 → 0.41 s（user + sys。real に対し 8.9% → 95.3%）で、spin は待ちの間 1 core をほぼ使い切る。** 数字の出典は `docs/perf/logs/train-c3-breakdown-4701/replay-wait-spin/aggregate.txt`。採否（既定の待ち方）と段階 2 は決めない（所有者が決める）。

- 条件: Apple M4（Mac mini）・2026-12-18 UTC 16:22Z〜17:08Z（hw-lock〔owner `claude-5269`〕を全体で 1 回取得。ほかの owner はいなかった）、取り直しは 17:08Z〜17:10Z（1 回）・5 round。1 round は plain の 4 run（allin_wait・allin_spin・mlx_step・mlx_compile。腕の順は固定表で round ごとに替え、wait が spin より前の round〔1・3〕と後の round〔2・4・5〕を両方入れた）と trace の 2 run（allin_wait・allin_spin。round 1・3・5 は wait → spin、2・4 は逆）。trace は warmup 10・計測 40 step・Thread Activity なし。
- 腕のフラグ（fandhe-ai は共通の `--device metal --layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool public` の後）: allin_wait は `--replay on --replay-lowering b --replay-prefetch l2 --replay-wait wait`（§42 の allin と同じ引数に `--replay-wait wait` を足したもの）、allin_spin は同じく `--replay-wait spin`。MLX は `~/mlx-c3/c3_bench.py --device gpu --mode step|step_compile`（§42 と同じ呼び出し。0.32.2）。plain の全 run（MLX を含む）は `/usr/bin/time -l` の下で流した。
- 手順・区間の定義・判定規則は計測前に `replay-wait-spin/PROCEDURE.txt` へ固定し、先にコミットした（`2b5b20032`。測った後に規則を変えていない。集計は計測後に CPU の節の表示だけ直した〔43.7〕。バイナリ・駆動・集計の sha256 は `bin-sha256.txt`〔集計は Mac で流した版のもの〕）。§42 との違い: 暦日の条件を「最初の lock 取得から 10 時間以内」に置き換えた（開始が 16Z 台のため）、事前ゲートの待ちの上限を駆動の実際の値（発火 40 回・約 60〜70 分）で書いた、ps ゲートの通過（driver.log の `done` 行）と trace の run の欠け・jsonl の違反を最初から hard 条件にした、trace の内訳に境界に頑健な和（`c1_nh`・`c0_nh`）と固定的な遅れの和（`fixed`）を足した。固定の前に、同じ driver.sh を 1 round 流す動作確認をした（値は使っていない。spin の trace でも `c1_host`・`c0_host` が負にならないことを確かめ、§42 の定義のまま扱った）。
- 正しさ（先行確認）: allin_wait・allin_spin の `--verify-replay 60`（metal）は 2 本とも rc=0・`"pass":true`・`mismatch_elems` 0・再生 59 step・置き場の使用回数 staged 116・hits 58・discarded `{"export":58}`。spin は `replay_spin_waits` 120・`replay_spin_fallbacks` 0（`k/`）。正しさの詳しい確認は #5268（`replay-wait-spin-check-5268/`）。
- hard 条件はすべて成立した（`aggregate.txt` の section 1 は「なし」）: all_finite・pad_row_zero・step 数・全 step の再生・待ち 2/step・batch 2/step・diverged 0・影の不一致 0・fallbacks は `state_not_imported` 1 件だけ・`"replay_lowering":"b"`・`replay_encode` のキーなし・`"replay_nonfinite":"gpu"`・`"replay_prefetch":"l2"`（plain は staged = hits = 68・discarded `{}`、trace は 48・48・`{}`）・allin_wait に `replay_wait`・`replay_spin*` のキーなし・allin_spin は `"replay_wait":"spin"`・`replay_spin_waits` > 0（plain 140・trace 100。warmup を含む step 数の 2 倍）・`replay_spin_fallbacks` は 10 run とも 0（予算 20 ms の超過なし）・MLX は device=gpu・mode が腕のとおり・n=60・全 run の前後の ps ゲートの通過・同じ round の fandhe-ai の 4 run（plain と trace）で loss_first が一致（2.1988368）。

### 43.1 step 時間（µs。plain。5 round の中央値、括弧は min–max）

| 腕 | step | round（r1〜r5） |
|---|---|---|
| allin_wait（全部入り・wait） | 5563.8（5558.2〜5579.2） | 5563.8・5568.0・5579.2・5561.7・5558.2 |
| allin_spin（全部入り・spin） | 5326.9（5324.4〜5338.0） | 5338.0・5330.6・5325.4・5324.4・5326.9 |
| MLX GPU step | 6536.0（6510.7〜6552.7） | 6552.7・6510.7・6534.9・6536.0・6546.6 |
| MLX GPU step（`mx.compile`） | 5206.0（5177.4〜5214.9） | 5204.0・5177.4・5207.4・5206.0・5214.9 |

- 参考（別の回の値。この回の判定には使っていない）: §42 の allin は 5555.9 µs、MLX GPU step は 6574.1 µs・step_compile は 5222.5 µs。設計記録 §1.2 の試作の診断値（core を温める効果 約 −120 µs など）は合成の構成の値で、この回の基準にも閾値にもしていない。

### 43.2 判定（Δ = med(左) − med(右)。負なら左が短い。S_pair は 2 腕の round の範囲の大きい方で、round は除かない）

| 対 | Δ（µs） | S_pair（µs） | \|Δ\|/S_pair | 判定 |
|---|---|---|---|---|
| **判定 1: allin_spin − allin_wait** | **−236.9**（wait 比 −4.26%） | 21.0 | 11.28 | **spin が短い** |
| **判定 2: allin_spin − mlx_compile** | **+120.9**（mlx_compile 比 +2.32%） | 37.5 | 3.22 | **spin が長い** |
| 記録: allin_wait − mlx_compile | +357.8（mlx_compile 比 +6.87%） | 37.5 | 9.53 | wait が長い（記録） |
| 記録: allin_spin − mlx_step | −1209.1（mlx_step 比 −18.50%） | 42.0 | 28.80 | spin が短い（記録） |
| 記録: allin_wait − mlx_step | −972.2（mlx_step 比 −14.88%） | 42.0 | 23.16 | wait が短い（記録） |

- round ごとの差（記述）: spin − wait は −225.8・−237.4・−253.8・−237.3・−231.3 µs、spin − mlx_compile は +134.0・+153.2・+118.0・+118.4・+112.0 µs で、どちらも 5 round とも同じ符号。spin − wait は wait が先の round（1・3）と後の round（2・4・5）で同じ向き・同じ程度。
- 判定 1 の S_pair は wait の round の範囲（21.0 µs）、判定 2 の S_pair は mlx_compile の範囲（37.5 µs）で決まる。
- 判定の語は PROCEDURE の 3.（spin と MLX は別実装なので「長い／差なし／短い」で書く）。

### 43.3 比（同じ回・同じ機体。med ÷ med）

| fandhe-ai | ÷ MLX GPU step | ÷ MLX GPU step_compile |
|---|---|---|
| allin_wait | 0.851 | 1.069 |
| allin_spin | 0.815 | 1.023 |

- 補足: MLX の AdamW は bias 補正なしの式で、fandhe-ai は補正ありなので、MLX との比は補正の差を含む（補正なしの対照は行っていない。§42.3 と同じ）。

### 43.4 GPU 稼働と空きの内訳（Metal System Trace。各 5 run の中央値〔min〜max〕。µs。パッチなし・warmup 10・計測 40 step）

| 区間 | allin_wait | allin_spin | spin − wait |
|---|---|---|---|
| G1（cb1 の GPU 時間） | 2205.5（2204.3〜2208.0） | 2194.9（2191.1〜2195.4） | −10.7 |
| G2（cb2 の GPU 時間） | 2631.4（2628.1〜2636.4） | 2607.1（2602.7〜2614.7） | −24.3 |
| GPU 稼働 G = G1 + G2 | 4836.4（4833.8〜4840.3） | 4800.4（4799.5〜4810.7） | −36.0 |
| gap1（cb1 と cb2 の間の空き） | 407.0（401.4〜416.4） | 298.0（295.4〜298.9） | −109.0 |
| gap0（cb2 の後〜次 cb1 の前の空き） | 427.2（420.3〜436.0） | 313.8（308.5〜317.2） | −113.5 |
| 空き合計 gap0 + gap1 | 846.5（814.5〜862.0） | 613.6（605.1〜614.1） | −232.9 |
| 周期 P | 5692.3（5668.2〜5701.5） | 5414.0（5406.4〜5432.2） | −278.3 |
| encoder 時間の和 enc（enc1 + enc2） | 90.3（88.8〜102.0） | 73.9（70.7〜74.6） | −16.4 |
| gap1: GPU 終了 → 完了通知（`c1_notify`。完了通知の遅れ） | 145.0（139.8〜147.4） | 111.5（111.2〜111.8） | −33.5 |
| gap1: 完了通知 → cb2 の encoder 作成（ホスト。`c1_host`） | 58.8（54.9〜61.2） | 11.0（10.6〜11.2） | −47.8 |
| gap1: encoder 終了 → GPU 開始（`c1_start`。GPU 開始の遅れ） | 129.6（125.4〜131.1） | 119.0（116.4〜119.7） | −10.6 |
| gap0: GPU 終了 → 完了通知（`c0_notify`。完了通知の遅れ） | 155.5（153.6〜156.2） | 121.0（118.5〜122.8） | −34.5 |
| gap0: 完了通知 → 次 cb1 の encoder 作成（ホスト。`c0_host`） | 118.8（117.6〜123.6） | 57.1（56.9〜57.7） | −61.6 |
| gap0: encoder 終了 → GPU 開始（`c0_start`。GPU 開始の遅れ） | 127.0（122.9〜129.7） | 116.4（113.5〜117.4） | −10.6 |
| gap1: GPU 終了 → cb2 の encoder 作成（`c1_nh` = notify + host） | 203.7（200.5〜213.0） | 122.6（122.6〜122.8） | −81.1 |
| gap0: GPU 終了 → 次 cb1 の encoder 作成（`c0_nh` = notify + host） | 276.8（275.5〜284.8） | 179.6（178.5〜182.2） | −97.2 |
| 固定的な遅れ `fixed`（c1_notify + c1_start + c0_notify + c0_start） | 563.0（552.8〜586.7） | 468.5（460.0〜470.1） | −94.5 |
| trace 下の step（jsonl の step_us_median） | 5688.9（5656.7〜5703.6） | 5415.8（5407.2〜5430.5） | −273.1 |

- trace の影響（trace 下 ÷ plain − 1）: wait +2.25%・spin +1.67%。10 run とも有効条件（cb の行数・周期と jsonl の差 5% 以内〔差は −0.12〜+0.20%〕・−2 µs 未満の区間で除いた step 0）を満たした。gap0・gap・P・`c0_*`・`fixed` は次 step の cb1 を使うので 39 step 分（定義）、G・gap1・enc・`c1_*` は 40 step 分。表の差（spin − wait）は中央値どうしの差。
- 完了通知の遅れ（`c*_notify`）の減り（各 約 34 µs）と GPU 開始の遅れ（`c*_start`）の減り（各 約 11 µs）は、どちらも trace の記録する時刻で測った値。`c*_notify` の終点は trace の完了の timestamp で、spin のホストが status の変化に気づく時刻と同じとは限らないので、境界に頑健な和 `c*_nh`（GPU 終了 → 次の encoder 作成）も並べた。`c1_nh` は −81.1・`c0_nh` は −97.2 µs で、`c*_notify` の減りより大きい（spin ではホストが完了の記録から約 11 µs〔`c1_host`〕で次の encode に入る）。
- 空きの減り（−232.9 µs）は plain の step の差（−236.9 µs）と同じ程度。G も −36.0 µs 減った（G1 −10.7・G2 −24.3。理由は見ていない）。
- spin の残る空き（trace 下の中央値。記述）: gap1 298.0 µs = 完了通知 111.5 + ホスト 11.0 + encoder（enc2）56.0 + GPU 開始 119.0、gap0 313.8 µs = 完了通知 121.0 + ホスト 57.1 + encoder（enc1）17.4 + GPU 開始 116.4。区間ごとの中央値の和は 609.4 µs で、その内訳は固定的な遅れ（完了通知 2 回 232.5・GPU 開始 2 回 235.4）467.9 µs（77%）・ホスト 68.1 µs（11%）・encoder 73.4 µs（12%）。
- trace の G の比: spin の G ÷ mlx_compile の step = 0.922（wait は 0.929）。MLX 側の GPU 稼働は測っていない。

### 43.5 CPU 費用（plain の run。`/usr/bin/time -l` の user + sys。プロセス全体〔起動・Metal の準備・warmup 10 step を含む〕。5 run の中央値〔min〜max〕）

| 腕 | user + sys（s） | real（s） | (user + sys) ÷ real | ÷ 70 step（µs/step） |
|---|---|---|---|---|
| allin_wait | 0.04（0.04〜0.04） | 0.45（0.43〜0.45） | 0.089（0.089〜0.093） | 571.4 |
| allin_spin | 0.41（0.41〜0.41） | 0.43（0.43〜0.43） | 0.953（0.953〜0.953） | 5857.1 |
| MLX GPU step（参考） | 0.15（0.14〜0.15） | 0.56（0.55〜0.56） | 0.268 | 2142.9 |
| MLX GPU step_compile（参考） | 0.11（0.11〜0.12） | 0.46（0.45〜0.47） | 0.244 | 1571.4 |

- 同じ round の spin − wait は 5 round とも +0.37 s（step あたり +5285.7 µs）。step の時間（5326.9 µs）とほぼ同じで、spin は待ちの間（1 step の大半）1 core をほぼ使い切る。設計記録 §3 の見込み（spin の間 1 core を使い切る）と同じ向き。
- 分解能は 10 ms（70 で割ると約 143 µs/step）。wait の user + sys（0.04 s）は分解能に対して粗い。電力・発熱・ほかのプロセスとの競合は測っていない。MLX の値は compile の時間を含む参考値。

### 43.6 結論と次の候補（段階 2 を所有者に提案するかの材料。見込みは推定で、判定ではない）

- spin（段階 1）で、全部入りの再生は wait より 236.9 µs 短くなり、MLX GPU step_compile との差は +357.8 µs（wait）から +120.9 µs（spin）に縮んだが、step_compile より長い（判定 2）。費用は 1 core 分の CPU 時間（43.5）。
- spin の下でも、cb の境界ごとの固定的な遅れは 468.5 µs（完了通知の遅れ 111.5・121.0 µs、GPU 開始の遅れ 119.0・116.4 µs）残り、空きの約 77% を占める。

| 候補 | 見込み（spin の trace 下の区間から） | 条件・注意 |
|---|---|---|
| 段階 2（形 (ii)。event の時点で読み、status の確認を後ろへ回す） | 完了通知の遅れ（`c1_notify` 111.5・`c0_notify` 121.0 µs）のうち、event が status の Completed より先に来るぶん。設計記録 §1.2 の試作では event が約 70 µs 先（2 境界で上限 約 140 µs の目安。合成の構成の値で、この回は測っていない） | 段階 2 は読み順の変更を含み、入る前に所有者の承認が要る（設計記録 §0.1・§7 の 1）。この回の値は形 (i) の値で、形 (ii) の効果は測っていない。spin と同じく CPU を使う |
| cb を 1 step 2 個から 1 個へ（段 2b 相当） | gap1 の完了通知 111.5 + GPU 開始 119.0 = 230.5 µs（ホスト 11.0 を足すと 241.5 µs）が上限の目安 | CE の GPU 化は #5232 の所有者の判断で行わない。段階 2 と同じ境界の遅れに重なる |
| GPU 開始の遅れ（`c*_start` 各 約 116〜119 µs） | spin では各 約 11 µs しか減らない。cb の個数を減らす以外に手がかりがない（§42.5 と同じ） | 上の 2 行と重なる |

- 上の見込みは trace 下の区間からの目安で、plain の Δ（spin − mlx_compile の +120.9 µs）とは測り方が違い、そのまま差し引けない。到達できる値でも、MLX の step_compile に並ぶという判定でもない。段階 2 の提案・採否は所有者が決める（この記録では提案しない）。

### 43.7 取り直し・中断・ゲート・制約

- 事前ゲートの発火 0 回、事後ゲートで捨てた run 0 件。中断なし。
- 計測後に集計で無効と判った trace: 1 本（trace-allin_spin round 1。「cb あたりの encoder・GPU 行が 1 でない」＝GPU 区間の行が割れた cb がある）。規則どおり `driver.sh retake 1 trace-allin_spin` で取り直し、成立した（取り直しは round 5 の後〔17:09Z〕に流したので、この run だけ round 1 の中の順〔wait → spin〕に入っていない。trace の記述だけに関わる。元は `trace-discarded/` に置き commit していない）。
- 計測後に集計の表示だけ直した: CPU の節の [min〜max] が小数 1 桁に丸められて 0.04 が 0.0 と出ていたので値と同じ桁で出し、run ごとの user + sys・real の行を足した。判定・step 時間・trace の値は直す前と同一（再集計して確認）。
- 計測後に足した記述（PROCEDURE.txt の規則にはなく、判定には使っていない。`aggregate.txt` の値からの手計算）: 43.4 の表の trace 下の step の差（−273.1 µs）、spin の残る空きの内訳の和と割合（609.4 µs・77%・11%・12%）、43.6 の見込み。
- 機体は Mac mini（M4）1 台・1 区間・5 round。M5・M4 Max・CUDA・CPU・下ろし方 A・段階 2・A'（sleep してから最後だけ spin）は測っていない。MLX 側の GPU 稼働・空きは測っていない。ホストの区間（stamp）は測っていない。
- spin の効果のうち「core を温める」ぶんと「早く気づく」ぶんの切り分けはしていない。G が spin で 36.0 µs 小さい理由、`c*_start` が約 10 µs 減る理由は見ていない。
- CPU 時間はプロセス全体の値で、分解能 10 ms。spin の電力・発熱・ほかのプロセスとの競合は測っていない。
- 採否と次の手は決めていない。fandhe-edge-model には書いていない。

## 44. 待ちの変形 A′・G・段階 2 の試作を spin・wait・MLX の step_compile と同じ回で測る（#5270）

§43 の全部入りの再生（段 2a・Metal・下ろし方 B・encode lean・GPU 側の非有限検査・前倒し l2）の待ちに、push しないローカルの試作で 3 つの変形を入れ、main の wait・spin と同じ回の MLX 0.32.2 GPU step_compile と並べた。A′ は予想完了時刻まで sleep してから spin、G は cb を作った直後に `enqueue` する、段階 2 は `MTLSharedEvent` の時点で cb1 の出力を読み、cb の確認は dlogits の upload の前に回す形（設計記録 `docs/metal-replay-wait-spin-design.md` の形 (ii)）。main `c16ef1ad3`・試作 `41a7fb7e5`（ローカルのブランチ `proto/5270-wait-variants`）・Apple M4（Mac mini）・T=135・batch 64・層 0・mask add・`--fused-pool public`・warmup 10・60 step・5 round。**値はすべて試作の診断値で、baseline にしない。** main の crates/・scripts/・公開面・依存・許容誤差は変えていない。

**結論: 事前の規則で spin より短いと判定された変形はなかった。G は spin と差なし（Δ −3.2 µs・S_pair 28.5 µs。事前の規則は round ごとの差ではなく中央値の差 −3.2 µs を S_pair と比べて判定する。round ごとの差は −8.1・−29.0・−0.4・+1.6・−5.4 µs で、round 1・2・3・5 は負）。段階 2 は main のバイナリの spin より Δ +26.7 µs 長い（S_pair 7.5 µs。5 round とも +22.1〜+31.9 µs。同じ試作のバイナリの spin_p に対しては Δ +17.7 µs・S_pair 29.4 µs で、同じ規則なら差なし〔記録〕。5 round とも正）。A′ は step が 7235.5 µs〔5416.6〜9381.9〕と大きく揺れ、判定は規則どおり「差なし」（S_pair 3965.3 µs が A′ 自身の揺れで決まる）だが、5 round とも spin より長い（+84.7〜+4053.9 µs）。A′ の CPU 時間は spin の 0.41 s から 0.09 s（real に対し 95.3% → 17.0%）に下がった。sleep の起き遅れ（狙った時刻から起きるまで）は 1 回あたり平均 875〜1394 µs で、どの round でも要求した sleep の長さの約 0.50 倍（0.493〜0.507）だった。余裕 200 µs と推定では吸収できず、寝過ごしが 17〜57% の回で起きた。起き遅れが sleep の長さに比例する原因と、A′ の下で step が伸びる仕組みは特定していない（44.4）。段階 2 の一致検査は 3413 step・2,003,431 要素で不一致 0。すべての step で、event は cb の status が Completed になる前に観測され、読み出しも status が終端状態になる前に始まっていた（確認前の読みが実際に起きた step の一致）。** 数字の出典は `docs/perf/logs/train-c3-breakdown-4701/wait-variants-5270/aggregate.txt`。採否・本実装・段階 2 に進むかは所有者が決める。実装の issue は起票していない。

- 条件: Apple M4（Mac mini）・2026-12-19 UTC 03:04Z〜05:39Z（hw-lock〔owner `claude-5270`〕を全体で 1 回取得。ほかの owner はいなかった）。1 round は plain の 8 run（wait・spin・spin_p・aprime・g・stage2・stage2check・mlx_compile。腕の順は固定表で round ごとに替えた）。trace は取っていない。
- 腕（fandhe-ai は共通の `--device metal --layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool public --replay on --replay-lowering b --replay-prefetch l2` の後）: wait・spin は main のバイナリで `--replay-wait wait`・`spin`（§43 の allin_wait・allin_spin と同じ）。spin_p は試作のバイナリで `--replay-wait spin`（試作のスイッチを全部 off にした対照）。aprime・g・stage2・stage2check は試作のバイナリで `--replay-wait sleepspin`・`enqueue`・`stage2`・`stage2check`。A′・G・段階 2 の待ち 2 は main の spin のまま。stage2check は段階 2 に一致検査を足したもので、時間は記録だけ。MLX は `~/mlx-c3/c3_bench.py --device gpu --mode step_compile`（§43 と同じ）。全 run を `/usr/bin/time -l` の下で流した。
- G の定義: 設計記録にも #5269 までの記録にも G の節は見当たらなかった。そこで issue 本文の「cb の enqueue を先に出しておく変形」を字義どおり、「cb を作った直後（encode の前）に `MTLCommandBuffer::enqueue()` を呼び、commit の位置は変えない」形に定義した。spin・段階 2 と比べる軸を揃えるため、spin に重ねた。
- A′ の規則: その cb の commit 時刻 + 予想の所要 − 余裕 200 µs − 起き遅れの推定 まで `std::thread::sleep` し、残りを spin で待つ。予想の所要は cb1・cb2 で別に持ち、前回の「commit → 終端状態の検出」とする。寝過ごした回は「commit → 起きた時刻」で頭打ちにする。起き遅れの推定は 1/8 の指数移動平均。この規則は動作確認で 2 回直し（PROCEDURE の「動作確認の結果」）、計測の前に固定した。余裕は 200 µs の 1 点だけを測った。
- 手順・判定規則・駆動・集計は計測前に `wait-variants-5270/PROCEDURE.txt` へ固定し、先にコミットした（`e9c782a78`。測った後に規則〔閾値・判定式〕は変えていない。集計スクリプトは計測後に 2 点直した〔無効な長い一致検査・verify の件数を合計に入れない・loss_first の欠落を hard 条件の不成立にする〕が、同じ生ログからの再集計は aggregate.txt と一致し、判定は変わらない）。
- 正しさ（先行確認）: 7 腕の `--verify-replay 60`（metal。eager と照合）は全部 rc=0・`"pass":true`・`mismatch_elems` 0・再生 59 step・置き場の使用回数 staged 116・hits 58・discarded `{"export":58}`（`k/`）。
- hard 条件はすべて成立した（`aggregate.txt` の section 1 は「なし」）。条件は §43 と同じ jsonl の条件に、腕ごとの試作の条件を足したもの。
  - A′: sleeps > 0。
  - G: enqueued > 0。
  - 段階 2: signal と event 待ちが毎 step ある・event_waits = 確認前の読み = s2_steps・フォールバック（Error・予算・signal なし）0・event 不着 0・確認前の読みから同期への落ち 0。
  - 共通: 不変条件 I の違反 0、同じ round の fandhe-ai の 7 run で loss_first が一致、全 run の前後の ps ゲートを通過。
- ゲート: 事前ゲートが 63 回発火した（別のユーザーのプロセスが 1 core を使い切っていた）。事後ゲートで捨てた run は 4 本（r2 aprime・r2 spin・r3 stage2・r3 wait）で、同じ位置で取り直して成立した。

### 44.1 step 時間（µs。plain。5 round の中央値〔min〜max〕）

| 腕 | step | round（r1〜r5） |
|---|---|---|
| wait（main） | 5550.3〔5548.7〜5565.1〕 | 5550.3・5565.1・5548.7・5549.8・5550.3 |
| spin（main） | 5332.0〔5328.0〜5334.2〕 | 5334.2・5332.0・5331.9・5328.0・5334.2 |
| spin_p（試作・スイッチ off） | 5341.0〔5328.2〜5357.6〕 | 5341.0・5342.0・5329.8・5357.6・5328.2 |
| aprime（A′） | 7235.5〔5416.6〜9381.9〕 | 5789.5・8919.9・5416.6・9381.9・7235.5 |
| g（G） | 5328.8〔5303.0〜5331.5〕 | 5326.1・5303.0・5331.5・5329.6・5328.8 |
| stage2（段階 2） | 5358.7〔5356.3〜5363.8〕 | 5356.3・5358.1・5363.8・5358.7・5360.3 |
| stage2check（段階 2 + 一致検査。記録） | 5360.0〔5357.6〜5368.0〕 | 5362.0・5357.8・5360.0・5357.6・5368.0 |
| MLX GPU step_compile | 5246.9〔5232.4〜5516.7〕 | 5256.0・5236.7・5516.7・5232.4・5246.9 |

### 44.2 判定（Δ = med(左) − med(右)。S_pair は 2 腕の round の範囲の大きい方）

| 対 | Δ（µs） | S_pair（µs） | 判定 | round ごとの差 |
|---|---|---|---|---|
| **aprime − spin** | +1903.5（+35.70%） | 3965.3 | 差なし | +455.3・+3587.9・+84.7・+4053.9・+1901.3 |
| **g − spin** | −3.2（−0.06%） | 28.5 | 差なし | −8.1・−29.0・−0.4・+1.6・−5.4 |
| **stage2 − spin** | +26.7（+0.50%） | 7.5 | **stage2 が長い** | +22.1・+26.1・+31.9・+30.7・+26.1 |
| aprime − mlx_compile | +1988.6 | 3965.3 | 差なし | +533.5・+3683.2・−100.1・+4149.5・+1988.6 |
| g − mlx_compile | +81.9（+1.56%） | 284.4 | 差なし | +70.1・+66.3・−185.2・+97.2・+81.9 |
| stage2 − mlx_compile | +111.8（+2.13%） | 284.4 | 差なし | +100.3・+121.4・−152.9・+126.3・+113.4 |
| 記録: spin − wait | −218.3（−3.93%） | 16.4 | spin が短い | −216.1・−233.1・−216.8・−221.8・−216.1 |
| 記録: spin − mlx_compile | +85.1（+1.62%） | 284.4 | 差なし | +78.2・+95.3・−184.8・+95.6・+87.3 |
| 記録: wait − mlx_compile | +303.4（+5.78%） | 284.4 | wait が長い | +294.3・+328.4・+32.0・+317.4・+303.4 |
| 記録: spin_p − spin | +9.0 | 29.4 | 差なし | +6.8・+10.0・−2.1・+29.6・−6.0 |
| 記録: stage2 − spin_p（同じ試作のバイナリ。計測後に手計算） | +17.7 | 29.4 | 差なし | +15.3・+16.1・+34.0・+1.1・+32.1 |
| 記録: g − spin_p（同上） | −12.2 | 29.4 | 差なし | −14.9・−39.0・+1.7・−28.0・+0.6 |
| 記録: stage2check − stage2 | +1.3 | 10.4 | 差なし | +5.7・−0.3・−3.8・−1.1・+7.7 |

- MLX の round 3（5516.7 µs）が他の round より約 270 µs 長い。このため MLX との対の S_pair は 284.4 µs になり、round 3 以外では正の差（spin − mlx_compile は +78.2〜+95.6 µs）でも、判定は「差なし」になった（規則どおり。round は除かない）。§43 の判定 2（spin が長い・+120.9 µs）と同じ向き。
- spin − wait（−218.3 µs）は §43 の −236.9 µs と同じ向き・同じ程度。spin_p は main の spin と差なしで、試作のバイナリはスイッチ off では main の spin と同じとみてよい（記録）。
- 一致検査の費用（stage2check − stage2）は差なし。
- 段階 2 の「長い」は、計測前に決めた main のバイナリの spin に対する判定。同じ試作のバイナリの spin_p に対しては差なし（S_pair は spin_p の round の範囲 29.4 µs で決まる）だが、5 round とも正で短くはなっていない。stage2 − spin_p・g − spin_p の 2 行は PROCEDURE の判定・記録の対にはなく、計測後に `steps/` の値から手計算で足した（判定には使っていない）。

### 44.3 CPU 時間（plain の run。`/usr/bin/time -l` の user + sys。プロセス全体。5 run の中央値〔min〜max〕）

| 腕 | user + sys（s） | (user + sys) ÷ real | ÷ 70 step（µs/step） | 同じ round の − spin（µs/step） |
|---|---|---|---|---|
| wait | 0.04〔0.04〜0.05〕 | 0.089 | 571.4 | −5285.7 |
| spin | 0.41〔0.41〜0.42〕 | 0.953 | 5857.1 | 0 |
| spin_p | 0.41〔0.41〜0.42〕 | 0.953 | 5857.1 | 0.0〔−142.9〜142.9〕 |
| aprime | 0.09〔0.06〜0.13〕 | 0.170〔0.136〜0.188〕 | 1285.7 | −4571.4〔−5000.0〜−4000.0〕 |
| g | 0.41〔0.40〜0.42〕 | 0.953 | 5857.1 | 0.0〔−142.9〜142.9〕 |
| stage2 | 0.42〔0.41〜0.42〕 | 0.955 | 6000.0 | 0.0〔0.0〜142.9〕 |
| stage2check | 0.41〔0.41〜0.42〕 | 0.932 | 5857.1 | 0.0〔0.0〜142.9〕 |
| MLX GPU step_compile（参考） | 0.12〔0.12〜0.17〕 | 0.261 | 1714.3 | — |

- 分解能は 10 ms（約 143 µs/step）。fandhe-ai の腕は上限時間用の perl を挟んで流した（全腕に同じだけ入る）。G と段階 2 の CPU 時間は spin と同じで、どちらも待ちの間 1 core を使う。

### 44.4 A′ の sleep（plain の run ごと。sleep 1 回あたりの平均。`proto5270_counters` から）

| round | sleep 回数 | sleep の平均（µs） | 起き遅れの平均（µs） | 寝過ごし（起きた時点で既に終端状態） | step（µs） |
|---|---|---|---|---|---|
| r1 | 138 | 2067.8 | 1020.3 | 45（32.6%） | 5789.5 |
| r2 | 138 | 2667.9 | 1330.3 | 78（56.5%） | 8919.9 |
| r3 | 138 | 1726.9 | 875.3 | 23（16.7%） | 5416.6 |
| r4 | 138 | 2783.9 | 1394.1 | 78（56.5%） | 9381.9 |
| r5 | 138 | 2267.4 | 1126.9 | 50（36.2%） | 7235.5 |

- 起き遅れと寝過ごしの割合が大きい round ほど step が長い（記述。round は 5 個だけ）。
- 起き遅れ ÷ sleep の長さは、round 1〜5 で 0.493・0.499・0.507・0.501・0.497 だった（`oversleep_us_total ÷ sleep_us_total`。動作確認の run も約 0.50）。起き遅れは一定の遅れではなく、要求した sleep の長さにほぼ比例していた。OS のタイマーの猶予（leeway）や、起動の形（ssh から nohup で起動したプロセス）の影響が考えられるが、確かめていない（仮説）。
- sleep の平均（1.7〜2.8 ms）は、余裕 200 µs と起き遅れの推定を引いた後の値なのに、cb 1 個の GPU 時間（約 2.2〜2.6 ms。§43.4）と同じ程度だった。予想の所要（commit → 終端状態の検出）が 3 ms を超えていたことになり、A′ の下で commit から完了までが延びていた疑いがある。延びた理由（寝過ごしで検出が遅れた回の値が予想に入る経路・GPU の動き方の変化など）は特定していない（trace を取っていない）。

### 44.5 段階 2 の一致検査（event の時点で読んだ値と、確認の後に読み直した値の `to_bits` 比較）

| run | step | 要素 | 不一致 | 読む直前に cb1 が終端状態の前だった step | event を status の Completed より先に観測 |
|---|---|---|---|---|---|
| plain の stage2check（5 本） | 345（各 69） | 202,515（各 40,503） | 0 | 345 | 345／345 |
| 長い検査（warmup 10・3000 step・1 本） | 3009 | 1,766,283 | 0 | 3009 | 3009／3009 |
| 先行確認の stage2check（`--verify-replay 60`） | 59 | 34,633 | 0 | 59 | 59／59 |
| **合計** | **3413** | **2,003,431** | **0** | **3413** | **3413／3413** |

- 読むのは、この C3 の cb1 の出力のうち host_phase がホストへ下ろすバッファで、mm 出力・bias・非有限フラグの 1 step 587 要素。下ろし方 B・GPU 検査では pooled は読まない。step 数は warmup と記録の step を含み、各 run の再生の step の数。
- 検査なしの stage2 でも、すべての step で event は status の Completed より先に届き、読みは cb1 が終端状態になる前に始まった（5 本 × 69 step）。cb の失敗系（Error の cb・signal 不着）は試験していない。

### 44.6 各変形の見込みと、本実装に要る承認事項（見込みは推定で、判定ではない）

| 変形 | この回の結果 | 採る価値の見込み | 本実装に要る承認事項（試作で分かったこと） |
|---|---|---|---|
| A′（sleep してから spin） | CPU は spin の約 2 割まで下がるが、step は 5 round とも spin より長く（中央値 +1903.5 µs）、大きく揺れる | **この試作・この起動の形では成り立たない。A′ 一般の見込みは判断できない**。`std::thread::sleep` の起き遅れが要求した長さの約半分あり、原因は特定していない（44.4）。もっと正確な待ち（短い sleep の繰り返し・`mach_wait_until`・スレッドの時間制約ポリシーなど）や別の起動の形なら違う可能性はあるが、試していない | 新しい `unsafe` は 0（`std::thread::sleep` だけ）。ほかの待ちの primitive を使うなら FFI の `unsafe` と、スレッドのスケジューリング方針の変更が要りうる（未調査）。spin と同じく opt-in の CPU・遅延の取引（設計記録 §7 の 2・5） |
| G（cb の enqueue の先出し） | spin と差なし（−3.2 µs） | **ない**（この形では効果が見えない） | 新しい `unsafe` 0・依存なし（`enqueue` は safe）。enqueue 済みで commit されない cb があると同じ queue の後続が止まるので、cb を作る全経路が必ず commit することを不変条件にする要がある（今の経路は `encode_inner` の 1 か所で、Drop も flush する） |
| 段階 2（event の時点で読み、確認は upload の前） | 一致検査は全件一致（2,003,431 要素・不一致 0）で、確認前の読みは毎 step 実際に起きた。それでも step は spin より +26.7 µs 長い | **低い**（この構成では）。確認（status の spin）は upload の前に残るので、得られるのは「event の到着 → status の Completed」の差のうち、読み・CE が重なる分だけ。それに対し、cb ごとの signal の encode と確認の手順の費用が上回ったとみられる（推定。signal だけを足した腕・trace は測っていない） | 新しい `unsafe` ブロックは 0。ただし `buffer.rs` の `read_to_vec` の SAFETY 前提（書き込み完了の同期は呼び出し元契約）を「event の観測済み」で満たす形に変える要がある（設計記録 §4.1・§7 の 1。security-auditor の監査）。tensor-core の `BackendOps`・`MemoryOps` への既定実装つきメソッドが 3 個（内部クレート・facade 不変。§7 の 4）。`flush_locked` の不変条件 I を `Result` で返す形へ変える（試作は違反を数えるだけ）。`MetalContext` が event を持っても `Send + Sync` は成り立った（`unsafe impl` の追加なし） |

- 3 つとも、MLX の step_compile との差（spin で +85.1 µs〔記録・差なし〕）を縮める手がかりにはならなかった。§43.6 の候補のうち残るのは cb の個数を減らす方向（段 2b 相当。#5232 の所有者の判断で CE の GPU 化は行わない）で、この回では測っていない。

### 44.7 制約・取り直し・試作の扱い

- 試作はローカルのブランチ `proto/5270-wait-variants`（main `c16ef1ad3` に 3 コミット。push しない・PR にしない）。このディレクトリに試作のパッチは載せず、要約は `PROCEDURE.txt` の「試作の要約」に書いた。試作の diff には、`unsafe` を含む追加行が 0 件だった（`git diff origin/main -- crates | grep '^+.*unsafe'`）。
- 試作の値で、本実装は違う形になりうる。A′ の予想は 1 規則・余裕は 200 µs の 1 点、G は 1 形だけを測った。段階 2 の効果を signal の費用と読みの重なりに分けていない（trace を取っていない）。
- 機体は Mac mini（M4）1 台・1 区間・5 round。M5・M4 Max・CUDA・CPU・下ろし方 A は測っていない。CPU 時間はプロセス全体の値で分解能 10 ms。電力・発熱・ほかのプロセスとの競合は測っていない。
- 取り直し（retake）は無し。事後ゲートで捨てた 4 本は駆動が同じ位置で取り直した（commit していない）。
- 採否と次の手は決めていない。fandhe-edge-model には書いていない。

## 45. MLX step_compile の GPU 稼働・空きを trace で測り、再生 spin と並べる（#5281）

§43 で残った差（spin が MLX GPU step_compile より +120.9 µs 長い）が GPU 稼働と空きのどちらにあるかを分けるため、MLX 0.32.2 の GPU step_compile と全部入りの再生の spin（§43 の allin_spin）を、同じ回・同じ機体・同じ Metal System Trace で測って並べた。main `fe9d9511b`（`crates/` の `.rs` と `scripts/bench` は §43 の版 `0bff5f4f4` から変わらず、`Cargo.toml`・README の版数だけが 0.18.1）・Apple M4（Mac mini）・T=135・batch 64・層 0・mask add・`--fused-pool public`・warmup 10・5 round。コード（crates/・scripts/・公開面・依存・許容誤差）と MLX のスクリプトは変えていない。値はすべて診断値で baseline にしない。

**結論: この回の plain でも spin は MLX step_compile より長い（Δ +96.7 µs・mlx_compile 比 +1.85%・S_pair 28.6 µs の約 3.4 倍・5 round とも +88.9〜+114.1 µs）。規則（PROCEDURE の 3.）どおりの分解は「両方にある」で、向きが逆だった。trace 下の GPU 稼働 G は spin が MLX より +379.5 µs 大きく（spin 4809.0・MLX 4429.5 µs。S = 104.2 の約 3.6 倍・5 round とも +297〜+398 µs）、GPU の空き gap は spin が MLX より −394.6 µs 小さい（spin 616.0・MLX 1010.7 µs。S = 55.5 の約 7.1 倍・5 round とも −353〜−406 µs）。ただし trace 下の周期 P の差（ΔP）は −69.0 µs（差なし。符号が plain と逆）で plain の差を再現せず（残差 +165.7 µs）、規則の整合の確認は「説明しきれない（分けられない分が大きい）」だった。MLX は trace で step が +5.0%（spin は +2.0%）伸びるが、その伸びが G と空きのどちらに載ったかは分けられない。plain での稼働・空きの差の量と符号は、この回の記録からは確定しない。このため、残る +96.7 µs は「空きにある」とも「稼働にある」とも言い切れない。** 数字の出典は `docs/perf/logs/train-c3-breakdown-4701/mlx-gpu-busy-5281/aggregate.txt`。採否と次の手は決めない（所有者が決める）。

- 条件: Apple M4（Mac mini）・2026-12-19 UTC 10:42Z〜11:16Z（hw-lock〔owner `claude-5281`〕を本計測で 1 回取得。ビルド・動作確認でも各 1 回取得して解放した）・5 round。1 round は plain の 2 run（allin_spin・mlx_compile）と trace の 2 run（同じ 2 腕）。腕の順は round 1・3・5 が allin_spin → mlx_compile、2・4 が逆（plain・trace とも）。trace は warmup 10・計測 40 step・Thread Activity なし。
- 腕のフラグ: allin_spin は `--replay on --replay-lowering b --replay-prefetch l2 --replay-wait spin`（共通の `--device metal --layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool public` の後）。MLX は `~/mlx-c3/c3_bench.py --device gpu --mode step_compile`（§43 と同じ呼び出し）。trace では MLX も `xctrace record --launch` で同じ記録（stdout を `--target-stdout` で受ける。`rec.sh.patch` に分岐を足した）。
- 手順・区間の定義・判定と解釈の規則・有効条件は計測前に `mlx-gpu-busy-5281/PROCEDURE.txt` へ固定し、先にコミットした（`1bc06cf25`。測った後に規則を変えていない。集計・駆動の sha256 は `bin-sha256.txt`〔full 開始時点の行〕とコミット済みの版が一致）。バイナリ（base.bin）は main `fe9d9511b` を git archive で Mac へ展開して `--locked` でビルドしたもの（sha256 は `bin-sha256.txt`）。固定の前に、同じ駆動の probe（plain と trace を 1 本ずつ）で MLX の trace の形を確かめ、値は使っていない。
- 区間の定義（両腕で同じ。PROCEDURE.txt 1.）: trace の run の末尾 40 step を、1 step = cb k 個の窓に区切る（k は spin 2・MLX 3。MLX の cb にラベルは無く、step の境界は trace から直接は分からない）。窓 i の P = 次の窓の先頭 cb の GPU 開始 − 窓 i の先頭 cb の GPU 開始、G = GPU 行の長さの和、gap = P − G（39 窓）。k = 3 は probe で見た形と、窓の検査（P と位置ごとの GPU 時間が中央値から外れない窓が 39 のうち 33 以上）で確かめた。G・gap・P・cb 数は窓の位相に依らないが、窓内の「位置」はどの cb が step の先頭かを確定しないので参考にとどめた。
- hard 条件・有効条件はすべて成立した（`aggregate.txt` の section 1 は「なし」）: 先行確認（allin_spin の `--verify-replay 60`〔metal〕rc=0・pass:true）、fandhe-ai の jsonl の条件（§43 と同じ。`replay_spin_waits` は plain 140・trace 100、`replay_spin_fallbacks` は 10 run とも 0）、MLX の device=gpu・mode=step_compile・n・all_finite、全 run の前後の ps ゲートの通過、同じ round の fandhe-ai の plain・trace で loss_first が一致、trace の有効条件（P と jsonl の差 5% 以内〔−0.25〜+0.88%〕・窓の検査・GPU 区間の重なりなし・spin の末尾 80 cb のラベルが cb1・cb2 の交互）。

### 45.1 step 時間（µs。plain。5 round の中央値、括弧は min–max）

| 腕 | step | round（r1〜r5） |
|---|---|---|
| allin_spin | 5328.5（5325.8〜5334.7） | 5325.8・5326.3・5331.2・5328.5・5334.7 |
| MLX GPU step_compile | 5231.8（5217.1〜5245.8） | 5235.2・5228.9・5217.1・5231.8・5245.8 |

### 45.2 判定（Δ = med(spin) − med(mlx_compile)。正なら spin が大きい。S は 2 腕の round の範囲の大きい方で、round は除かない）

| 量 | Δ（µs） | S（µs） | \|Δ\|/S | 判定 | round ごとの Δ（r1〜r5） |
|---|---|---|---|---|---|
| plain の step 時間 | **+96.7**（mlx_compile 比 +1.85%・比 1.018） | 28.6 | 3.38 | spin が大きい | +90.6・+97.4・+114.1・+96.7・+88.9 |
| trace 下 G（GPU 稼働） | **+379.5** | 104.2 | 3.64 | spin が大きい | +371.2・+376.0・+397.6・+387.0・+297.1 |
| trace 下 gap（空き） | **−394.6** | 55.5 | 7.11 | spin が小さい | −394.6・−406.3・−353.3・−400.4・−356.2 |
| trace 下 P（周期） | −69.0 | 167.7 | 0.41 | 差なし | −69.0・−67.0・+44.4・−50.2・−134.1 |

- 判定の語は PROCEDURE の 3.。S の「2 腕の round の範囲」は run の中央値の範囲で、MLX の P（5390.3〜5558.1 µs）の範囲が大きいため ΔP の S が大きい。
- 恒等式 P = G + gap は run ごとの窓の中央値では成り立たず、中央値の中央値の ΔG + Δgap（−15.2 µs）と ΔP（−69.0 µs）の差（−53.8 µs）は中央値を取ったことによる。run ごとの平均で見ると G は spin 4844.8・MLX 4492.3、gap は spin 634.8・MLX 994.2、P は spin 5479.2・MLX 5491.2 µs で、ΔG +352.5・Δgap −359.4・ΔP −12.0 µs（向きは同じで、MLX の外れ step が平均を引き上げる）。
- 整合の確認（PROCEDURE の 3.）: trace 下の ΔP（−69.0）は plain の Δ（+96.7）と符号が違い、残差（plain − trace。分けられない分）は +165.7 µs で |plain Δ| の半分を超える。規則どおり「trace の分解は plain の差を説明しきれない」と書く。
- 参考（別の回の値。この回の判定には使っていない）: §43 の trace の spin の G は 4800.4 µs・gap 613.6 µs・P 5414.0 µs で、この回の spin（4809.0・616.0・5433.8 µs）と同程度。

### 45.3 trace の内訳（Metal System Trace。各 5 run の中央値〔min〜max〕。µs。パッチなし・warmup 10・計測 40 step の末尾 40 step・39 窓）

| 区間 | allin_spin | MLX step_compile | spin − MLX |
|---|---|---|---|
| cb 数 / step | 2 | 3 | −1 |
| GPU 稼働 G（GPU 行の長さの和） | 4809.0（4799.2〜4817.7） | 4429.5（4411.4〜4515.5） | **+379.5** |
| 空き gap = P − G | 616.0（612.0〜620.9） | 1010.7（971.7〜1027.2） | **−394.6** |
| 周期 P | 5433.8（5424.0〜5437.7） | 5502.8（5390.3〜5558.1） | −69.0 |
| encoder 時間の和 | 74.5（73.1〜75.9） | 262.0（251.1〜279.2） | −187.5 |
| trace 下の step（jsonl の step_us_median）÷ plain − 1 | +2.0%（+1.6〜+2.2） | +5.0%（+3.4〜+5.5） | |
| P と trace 下の jsonl の差 | +0.01%（−0.10〜+0.09） | +0.11%（−0.25〜+0.88） | |

- 位置ごと（窓内の位置。run の末尾から数えた順で、MLX の step の先頭 cb がどれかは trace から確定しない。spin は cb1・cb2 の順をラベルで確認済み。最後の位置の後の空きは次 step の先頭 cb まで）:

| 腕 | 位置 0 の cb の GPU 時間 → その後の空き | 位置 1 | 位置 2 |
|---|---|---|---|
| allin_spin | 2195.1 → 299.6 | 2610.8 → 314.0 | |
| MLX step_compile | 1702.6 → 0.5 | 1063.4 → 478.6 | 1650.6 → 537.0 |

- MLX の cb は 1 step 3 個で、うち 1 つの境界は空きが約 0.5 µs（cb が先行して投入されている。5 µs 未満の窓の割合は 5 run とも 1.00）。残る 2 つの境界の空きは 478.6・537.0 µs。そのどちらが step の間のホスト処理にあたるかは、step の先頭 cb が分からないので確定しない。spin の空きは 299.6・314.0 µs（§43 の gap1・gap0 と同程度）。
- MLX の run は P が中央値の ±10% に入る窓が 39 のうち 35〜39（r2・r5 が 35）で、数 step だけ形が崩れる。spin は 37〜39。GPU 行が割れた cb は spin の round 2 で 4 個・round 3 で 1 個、MLX は 0 個（G は行の長さの和なので影響しない。割れ目の空きは gap に入る）。
- encoder 時間の和は MLX が spin の約 3.5 倍（262.0 対 74.5 µs）だが、MLX は cb を先行して投入するので、encoder の時間と GPU の空きは対応しない（記述だけ）。
- 自プロセス以外の GPU 区間（WindowServer の 12 行ほど）は数えていない。trace 下の他プロセスの GPU 利用は除去できない。

### 45.4 差の分解と解釈（見込みは推定で、判定ではない）

- 規則どおりの分解（trace 下）: 差は GPU 稼働（spin が +379.5 µs 大きい）と空き（spin が −394.6 µs 小さい）の両方にあり、符号が逆で打ち消し合う。ΔP に占める割合は、ΔP が小さい（−69.0 µs）ため意味を持たない（稼働 −550%・空き +572%）。
- 推定（規則の外・計測後に足した手計算。判定に使っていない）: trace が G を変えないと仮定し、plain の step 時間から trace 下の G を引いて「plain の空き」とみなすと、spin 5328.5 − 4809.0 = 519.5 µs、MLX 5231.8 − 4429.5 = 802.3 µs で、差は −282.8 µs。これと ΔG（+379.5 µs）の和は plain の Δ（+96.7 µs）になる（定義による）。この仮定は測っていない。
- 読み方: trace 下では、spin の GPU 稼働は MLX より多く、空きは MLX より少ない。plain でも同じ向き・同じ量かは、trace の伸びの載り方が分からないので確定しない。空きを縮める候補（§43.6。段階 2・cb 1 個化）は、数値の上では spin の空きを plain の差（96.7 µs）以上縮めれば MLX に並ぶが、並ぶかどうかは MLX 側の空きと trace の観測負荷の分け方に依存し、この回では確定しない。採否・提案はこの記録では行わない。
- 稼働の差の中身（どのカーネルが MLX より長いか）は測っていない。MLX の cb 3 個と spin の cb 2 個は、カーネルの構成が違うので、cb 単位の対応は付けていない。

### 45.5 取り直し・中断・ゲート・制約・未解明

- 事前ゲートの発火 0 回、事後ゲートで捨てた run 0 件、計測後に無効と判った run 0 本。取り直し（retake）・中断なし。集計の規則・スクリプトは計測後に直していない。
- 計測後に足した記述（PROCEDURE.txt の規則にはなく、判定に使っていない）: 45.2 の run ごとの平均の値、45.4 の推定、45.3 の位置ごとの表の整理。
- 窓の検査の下限（39 窓のうち 33）は、動作確認（値は使っていない）で MLX の窓が 36 ちょうどだったのを見て、36 から 33 に下げてから計測前に固定した（コミット前の変更）。本計測の MLX は round 2・5 の窓が 35 で、36 のままなら無効だった。この下限は trace の形が一貫しているかの確認で、判定の閾値ではない。
- 手順の前後: 本計測の前に別の担当（#5282）の hw-lock を約 12 分待った。動作確認は `probe` モード（コミット前の版）で流し、コミット版の `full` モード（先行確認・round の繰り返し）は事前には動かしていない（本計測が初回で、問題なく完走した）。後片付け（自分の作業ディレクトリの削除）は #5282 がビルドで lock を持っている間に lock なしで行った（`find -delete` で自分のファイルだけ）。本計測中の ssh は、ログの末尾を読むだけの監視を並行して流した。
- 機体は Mac mini（M4）1 台・1 区間・5 round。M5・M4 Max・CUDA・CPU・下ろし方 A・allin_wait・MLX step（compile なし）は測っていない。spin の CPU 時間は測っていない。
- trace の観測負荷は腕ごとに違い（step が spin +2.0%・MLX +5.0%）、MLX の伸びがどこ（G か空きか）に載ったかは分けていない。そのため trace 下の ΔP は plain の差を再現せず、残差 +165.7 µs は分けられなかった。
- MLX の step の先頭 cb・cb ごとのカーネル構成・cb 境界の空きの内訳（ホスト処理・完了通知・GPU 開始の遅れ）は測っていない（cb が先行して投入され、spin の §43 の分解は当てはまらない）。
- MLX の AdamW は bias 補正なしで、step の範囲も fandhe-ai と完全には同じでない（§42・§43 と同じ前提。補正なしの対照は行っていない）。G が腕ごとにどれだけ違うか（GPU の周波数・電力・熱）は測っていない。
- 採否と次の手は決めていない。fandhe-edge-model には書いていない。

## 46. 全部入りの再生（Metal・B・spin）の GPU 時間のカーネル別の内訳と、減らせる候補（#5282）

§43.4 の全部入りの再生（段 2a・Metal・下ろし方 B・encode lean・GPU 側の非有限検査・前倒し l2・spin）の GPU 稼働 約 4.8 ms（cb1 2194.9・cb2 2607.1 µs）を、カーネル別に分けた。融合順伝播・融合逆伝播の中は、同じカーネルを threadgroup の範囲違いで追加 dispatch して、枝別・役別に分けた。そのうえで、結果を bit 一致のまま減らせる案と見込みを洗い出した。値はすべて診断値で baseline にしない。本体の `crates/`・公開面・依存・許容誤差は変えていない。削減案の実装・試作はしていない。

**結論: GPU 稼働 G = 4798.1 µs の 91.7% は 2 本の融合カーネルで、融合順伝播が 2177.5 µs（45.4%）、融合逆伝播が 2224.5 µs（46.4%）。逆伝播の中は dX 役が 1406.9 µs（29.3%）、dW・db 役が 818.8 µs（17.1%）で、2 つの単独の時間の和は全体の 1.002 倍（ほぼ重ならず直列に近い）。embedding 逆伝播が 308.2 µs（6.4%）。ほかの 8 部品（AdamW・非有限検査・GEMM・dropout・fill など）の和は 85.1 µs（1.8%）で、1 dispatch あたりの直列の固定費は 0.4〜4.2 µs。分割による伸びは cb1 +0.11%・cb2 −0.24% で、規則（5%）の有効条件を満たす。減らせる候補は、大きい順に「soft-f64 の逐次和を、指数の幅が収まるときだけ正確な整数和にする」（dW・dX・embedding。見込み 約 −350〜−800 µs）、「順伝播の B タイルの id の復号を K ループの外へ出す」（約 −110〜−370 µs）、「dX の枝合流を非正規化数が絡まないときだけネイティブ f32 加算にする」（約 −100〜−250 µs）など。見込みはどれも命令数の読みと測った時間からの推定で、実装して測ったものではない（46.4）。**

- 条件: Apple M4（Mac mini）・2026-12-19 UTC 11:31Z〜12:20Z（hw-lock〔owner `claude-5282`〕を測定全体で 1 回取得）・T=135・batch 64・層 0・mask add・`--fused-pool public`・warmup 10・計測 80 step・5 round。全 run で `--replay on --replay-lowering b --replay-prefetch l2 --replay-wait spin`（§43 の allin_spin と同じ）。Metal System Trace（Thread Activity なし）だけ。
- 版: main `fe9d9511b`（crates/ は #5274〜#5277 の後と同じ）に、手順・パッチ・駆動だけを足した `88e1a7536`。3 つのバイナリ（base＝パッチなし・split＝`split.patch`・xdiag＝`split.patch` + `extra.patch`）は Mac の作業コピーにだけパッチを当てて作った。リポジトリの crates/ は変えていない。
  - split: 1 step の cb を `ops.submit_device_work()`（待たない commit）12 か所で 14 個に分ける。待ちの回数・計算・値は変えない。
  - xdiag: 環境変数 `C3_5282_EXTRA=cycle` のとき、融合カーネルの呼び出しごとに（呼び出し番号 % 8 で）、同じカーネルを threadgroup 番号の下駄だけずらした追加 dispatch を同じ encoder へ 4 回足す。融合順伝播は枝 0・1・2（k=3・5・7）だけ、融合逆伝播は dW・db 役だけ・dX 役だけ・空（threadgroup 番号を範囲外にして先頭で return）。出力は同じ値を書き直すだけ（べき等）で、結果は変わらない。
- 手順・分け方・有効条件・取り直しの規則は計測前に `replay-kernels-5282/PROCEDURE.txt` へ固定し、先にコミットした（`88e1a7536`）。測った後に規則を変えていない。固定の前に、同じ build.sh・driver.sh で動作確認を 1 回流した（verify 4 本と各腕の trace 1 本。値は使っていない。cb の並びと重なりの扱いだけを規則に反映した）。
- 正しさ（先行確認）: base・split・xdiag と、xdiag の追加 dispatch あり（`C3_5282_EXTRA=cycle`）の `--verify-replay 60`（metal）は 4 本とも rc=0・`"pass":true`・不一致要素 0・再生 59 step（`k/`）。追加 dispatch が値を変えないことの確認。
- 全 15 run が有効（`aggregate.txt` の 1.）: jsonl の hard 条件（全 step 再生・待ち 2・diverged 0・影の不一致 0・prefetch の hits = staged・spin の fallbacks 0 ほか）・14（base は 2）個ずつ 80 組の cb のラベルの並び・周期と jsonl の差 5% 以内・loss_first が 15 run とも 2.1988368。xdiag の各接尾の組は run あたり 10 組ずつ（制御は 50 組）。取り直した trace 0 件。
- 出典: `docs/perf/logs/train-c3-breakdown-4701/replay-kernels-5282/`（`aggregate.txt`・`trace/`〔cb ごとの GPU 区間とラベルのみ〕・`k/`・`driver.log`・`bin-sha256.txt`）。

### 46.1 分割なし（base）の cb の GPU 時間（µs。5 run の中央値〔min–max〕。trace 下）

| 区間 | 値 | §43.4 の allin_spin（参考） |
|---|---|---|
| G1（cb1） | 2194.4（2192.4–2194.9） | 2194.9 |
| G2（cb2） | 2603.7（2601.2–2607.8） | 2607.1 |
| G = G1 + G2 | 4798.1（4795.3–4802.7） | 4800.4 |
| gap1・gap0 | 296.2・310.8 | 298.0・313.8 |
| 周期 P | 5415.0（5405.5–5418.0） | 5414.0 |

- 前の回の値（§43.4）を 1 µs〜3.4 µs 以内で再現した。G は step（trace 下 5412.8 µs）の 88.6%。残り 約 0.6 ms は cb の境界の空き（§43.4）で、GPU 時間を減らしても動かない部分。

### 46.2 カーネル別の GPU 時間（split。排他時間・µs。5 run の中央値〔min–max〕）

排他時間は、それより前の cb の区間の和集合に含まれない長さ。依存のない cb は前の cb と重なって走るため（bias の写しは融合順伝播と、予備のコピーは融合逆伝播・embedding 逆伝播と重なる）、区間の長さは重なりを含む。

| # | 部品 | 排他 | 区間の長さ | G 比 |
|---|---|---|---|---|
| 1 | cb1: 融合順伝播 `embed_conv_pool_multi_forward` | **2177.5**（2173.9–2181.2） | 同じ | 45.4% |
| 2 | cb1: `concat_dropout` | 4.5 | 4.5 | 0.09% |
| 3 | cb1: logits の GEMM（`pad_copy` + `gemm_nn_auto`） | 14.4 | 14.4 | 0.30% |
| 4 | cb1: bias の写し（`transpose`） | 0.0 | 88.8（重なる） | — |
| 5 | cb1: 非有限検査 1 | 0.0 | 3.5（重なる） | — |
| 6 | cb2: linear dX の GEMM | 4.4 | 4.4 | 0.09% |
| 7 | cb2: linear dW の GEMM | 5.2 | 5.2 | 0.11% |
| 8 | cb2: `split_dropout_bwd` ×3 | 7.0 | 7.5 | 0.15% |
| 9 | cb2: 融合逆伝播 `conv_pool_multi_backward` | **2224.5**（2221.5–2229.9） | 同じ | 46.4% |
| 10 | cb2: `embedding_bwd_csr` | **308.2**（307.5–311.9） | 同じ | 6.4% |
| 11 | cb2: 予備のコピー（`snapshot_reserve`） | 0.0 | 2058.8（融合逆伝播・embedding と重なる） | — |
| 12 | cb2: AdamW（`adam_step`） | 33.0 | 33.0 | 0.69% |
| 13 | cb2: `fill_rows` | 1.5 | 1.5 | 0.03% |
| 14 | cb2: 非有限検査 2 | 15.1 | 15.1 | 0.31% |
| | U1（cb1 の和）・U2（cb2 の和） | 2196.9・2597.5 | | |

- 小さい 8 部品（2・3・6・7・8・12・13・14）の和は 85.1 µs（G の 1.8%）。
- **分割による伸び**（分割あり ÷ なし。有効条件は 5% 以内）: cb1 は U1 2196.9 ÷ G1 2194.4 = 1.0011（+0.11%）、cb2 は U2 2597.5 ÷ G2 2603.7 = 0.9976（−0.24%）、合計 0.9992。有効条件は成立し、部品別の値を非分割の内訳として使う。step（trace 下）は split 5438.2 ÷ base 5412.8 = 1.0047（+0.47%。参考）。
- 重なって隠れた 2 部品（bias の写し・予備のコピー）の分割なしでの直列の費用は、部品別には分けられない。残差（U − G）は cb1 +2.5・cb2 −6.2 µs で、2 部品の直列の費用の上限は数 µs とみえる（dispatch の間の隙間・cb の起動の差を含む。割り振らない）。
- 部品の割合・順位は #5221（§37）の修正前の値（融合逆伝播 96.4%）から大きく変わった。融合逆伝播は #5224 で 10.96 → 2.22 ms になっている（§38）。

### 46.3 融合カーネルの中（xdiag。追加 dispatch 4 回。µs。5 run の中央値〔min–max〕）

単独の時間は、追加 dispatch を足した step の排他時間と制御（追加なし）の差を 4 で割った 1 回あたりの値。同じカーネルを 1 つの範囲だけ単独で流した時間で、全体の dispatch の中で動くときの時間ではない。

| 範囲 | 1 回あたり | G 比 | 備考 |
|---|---|---|---|
| 融合順伝播 全体（制御） | 2194.5（2193.9–2195.9） | 45.7% | split の 2177.5 より +0.8%（xdiag バイナリの制御） |
| 　枝 0（k=3） | 532.4（531.1–533.2） | 11.1% | |
| 　枝 1（k=5） | 744.0（742.5–745.0） | 15.5% | |
| 　枝 2（k=7） | 977.2（975.1–978.7） | 20.4% | |
| 　枝 3 本の単独の和 ÷ 全体 | 2252.4 ÷ 2194.5 = **1.026** | | 全体の dispatch で重なって得をする分は約 58 µs |
| 融合逆伝播 全体（制御） | 2222.2（2220.0–2222.6） | 46.3% | |
| 　dW・db 役だけ | 818.8（817.7–819.4） | 17.1% | threadgroup `[0, sum_o)`。1 threadgroup が 1 つの出力チャネル |
| 　dX 役だけ | 1406.9（1405.4–1413.3） | 29.3% | 576 threadgroup（n 64 × s の組 9） |
| 　2 役の単独の和 ÷ 全体 | 2225.9 ÷ 2222.2 = **1.002** | | 2 つの役はほとんど重ならない |
| 空の dispatch 1 回（直列の固定費） | 2.5（0.4–4.2） | | 5 run のばらつきが中央値より大きい。上限として扱う |

- 融合順伝播の枝別の時間を k への 1 次式にあてはめると、傾き 約 111 µs/k・切片 約 190〜200 µs/枝（3 点のあてはめで、枝を単独に流した値）。切片（枝 3 本で約 590 µs。枝の和の約 26%）は k に依らない部分で、後段（epilogue）・threadgroup の起動・tile の端などを含む。内訳は測っていない。
- 融合順伝播の実効は 約 0.98 TFLOP/s（2·64·135·128·64·(3+5+7) = 2.12 GFLOP を 2177.5 µs で割った値）。この機体の同じ種類の GEMM の上限は測っていないので、ピークとの比は書かない。
- dX 役の中の枝別・内訳（当たり表の組み立て・fma・soft-f64 の合流）は、1 スレッドが 3 枝を `merge_order` で合流する構造のため grid では分けられず、測っていない。

### 46.4 削減案（結果を bit 一致のまま減らせるもの。大きい順。見込みはすべて推定）

見込みの導き方（共通）: 上の測った時間と、コードの読み（シェーダの命令の並び）から出した。レーン命令の発行の上限を 10 コア × 128 レーン × 約 1.5 GHz ≒ 1.9×10^12 レーン命令/秒と仮置きした（公称からの仮定で、この機体では測っていない。コンパイル後の命令数も未確認）。範囲は「低い見込み〜高い見込み」で、確度は 高・中・低。GPU 時間（G）の減りは step の減りにほぼ同じ向きで効くとみるが、確かめていない（空き 約 0.6 ms は GPU 時間に依らない）。案どうしは同じ命令を狙うものがあり、見込みは足せない。

| # | 案 | 対象 | 見込み（µs/step） | 確度 | 費用 | 契約 |
|---|---|---|---|---|---|---|
| P1 | soft-f64 の逐次和を、指数の幅が収まる要素だけ正確な整数和にする | dW・dX・embedding 逆伝播 | −350〜−800 | 低〜中 | 大（3 カーネル・逐語モデル・証跡テスト） | 結果は bit 一致（正確な和は並びに依らない） |
| P2 | 順伝播の B タイルの id の復号・64bit の添字計算を K ループの外へ出す | 融合順伝播 | −110〜−370 | 低 | 中 | bit 一致 |
| P3 | dX の枝合流を、非正規化数が絡まないときだけネイティブ f32 加算にする | dX 役 | −100〜−250 | 中 | 小〜中 | bit 一致（二重丸めは起きない） |
| P4 | dW の lane の割り当てを kw 一定・ci 連続にし、k=5 の threadgroup を 2 つに分ける | dW・db 役 | −80〜−200 | 低〜中 | 小 | bit 一致（要素ごとの n 昇順は不変） |
| P5 | 順伝播の epilogue で z = relu(v + b) + mask を 1 回だけ計算して 3 つの passes で使い回す | 融合順伝播 | −60〜−200 | 低 | 小 | bit 一致 |
| P6 | tile の列 144 のうち t_out（135）を超える 8 列の fragment を省く（tile を 136 列にして 17 個を 9 + 8 に割る） | 融合順伝播 | 0〜−70 | 低 | 小〜中 | bit 一致 |
| P7 | 小さい dispatch の統合（AdamW 9 本・split_dropout 3 本・転置など） | 小さい 8 部品 | 〜 −75（上限） | 中 | 中 | bit 一致（要素ごと独立） |

**P1. 指数の幅が収まる要素だけ、正確な整数和で足す**
- 何を変えるか: dW（要素ごとに n 昇順で最大 64 項）・dX（枝内の kw 昇順で最大 k 項）・embedding 逆伝播（行の `perm` 昇順）の soft-f64 逐次和（`ebc_x_add`）に、前段を足す。要素の項の指数の最小 `emin`・最大 `emax`（0 は除く）を先に求め、項数を N として `emax − emin + 24 + ⌈log2 N⌉ ≤ 53`（N=64 なら `emax − emin ≤ 23`）のときは、全項を共通の尺度 `2^(emin−150)` の符号付き 64bit 整数へ置いて足し、最後に 1 回だけ f32 へ丸める。成り立たない要素、NaN・inf・非正規化数を含む要素は今の経路へ戻す。
- bit 一致の根拠: 条件が成り立てば、どの部分和も尺度の倍数で絶対値が 2^53 倍未満なので binary64 で正確に表せる。正確な部分和の逐次和は正確な和に等しく、n 昇順の binary64 逐次和の結果と一致する（最後の丸めは今と同じ `ebc_f64_narrow`）。契約（n 昇順の binary64 逐次和）の結果は変えない。成り立たない要素は今と同じ手順なので結果も同じ。
- 見込みと導き方: dW は項が 1 step に 7,775,104 個（#5221 の決定的な数え上げ。`replay-2a-b-kernels/aggregate.txt` の `dw_terms`）で、dW・db 役 818.8 µs を割ると 1 項あたり 105 ps、上の仮置きでは約 200 レーン命令にあたる。現状は 1 項ごとに桁の正規化（`ctz`・`clz`・64bit シフト）を行うので、コードの読みでは 1 項の加算が数十〜百命令台。項の前処理を指数の最小・最大の 2 パスと整数加算にすると、この部分が約 3 分の 1〜2 分の 1 になるとみて、dW −250〜−400 µs。dX は 1 スレッドあたり最大 60 回の `ebc_x_add`（4 チャネル × 15 kw）と、枝ごとの変換 12 回・合流の soft-f64 加算 8 回が主な命令で、−100〜−250 µs（P3 と重なる）。embedding 逆伝播（308.2 µs）は 1 スレッドが 1 要素（257 × 64 = 16,448 スレッド）の逐次の鎖で、正確な和なら行を複数スレッドへ分けて後で合わせられる（結合順を変えても正確なので bit 一致）。見込みは 0〜−150 µs。行の長さの分布は測っていない。
- 位置づけ: #5164 の整数経路（和が正確な間は整数で足す）の延長。違いは、項ごとの桁の正規化（`ctz`・`clz`・シフト）をなくし、要素ごとに共通の尺度で足す点。
- 費用: 3 カーネルの集計部の書き換え、ホスト側の逐語モデル（`exact_sum.rs`・`embedding_backward_csr_model.rs`）と証跡テストの更新、実機の parity（条件の境目・成り立たない列・非正規化数・NaN・inf）の追加。
- リスク: 証明の条件の取りこぼし（項数の上限・非正規化数・符号つきの 0）。条件が実データでほとんど成り立たない場合は効果が出ない（要素ごとの指数の幅の分布が未測定）。確認実験は、ホストで dW の項の指数の幅の分布を数えること（診断だけで済む）。

**P2. 順伝播の B タイルの id の復号を K ループの外へ出す**
- 何を変えるか: B タイルの gather は、K の塊ごと・列ごとに `ids[...]` を読み、`rc3_decode_id`（浮動小数の id を整数へ戻す。十数〜二十数命令と分岐）と 64bit の添字・長さの検査を行う。同じ (n, s) の id は ci が違っても同じなので、threadgroup の先頭で行 n の 135 個の id を 1 回だけ復号して `table` の行の先頭添字を threadgroup memory へ置き（不正な id は印の値）、B タイルは threadgroup の 1 回の読みと `table` の読みにする。
- bit 一致の根拠: 読む値は同じ `table[row_id * c + ci]` のコピーで、MMA の K 昇順の蓄積・タイル定数・first-match は変わらない。不正な id・範囲外は今と同じく NaN と status を出す（検査の位置が復号時へ移るだけ）。
- 見込みと導き方: gather は 1 step に 17.7M 要素（128 threadgroup × 64k × 144 を k=3・5・7 で足した値）。1 要素あたり約 60 レーン命令とみると 1.06×10^9 命令で、仮置きの上限では約 560 µs（順伝播の約 26%）。復号と 64bit 演算を除いて 1 要素 約 20 命令にできるとして、−110〜−370 µs。命令数の見積もりが ±2 倍ずれうるので確度は低い。
- 費用: 中（シェーダの threadgroup memory が 540 B 増える。ホスト側の変更なし）。逐語モデル・証跡テストの更新。
- リスク: threadgroup memory の増加で同時に走る threadgroup の数が減ること。#5162 で「入力の行を threadgroup に置くだけ」の段は +2.9% 悪化して採用されなかった。この案が置くのは復号済みの行添字（540 B）で x の値ではなく、gather の読み先は変わらないが、同じ向きに悪化しうる。確認実験は、gather だけを省いた変種を別バッファへ書く追加 dispatch で測ること（#5282 の範囲外）。

**P3. dX の枝合流をネイティブ f32 加算にする（条件つき）**
- 何を変えるか: dX 役の枝合流 `cur = narrow(add(widen(cur), widen(d)))` は、f32 + f32 を binary64 で足して f32 へ丸める（最近接偶数丸め）。両方の項が 0 または指数部が 27 以上の正規数（絶対値が 2^−100 以上）のときは、結果が正規数になるので、ネイティブの f32 加算と同じ値になる。そのときだけネイティブ加算を使い、それ以外は今の経路に戻す。
- bit 一致の根拠: 二重丸めが起きないことはシェーダ冒頭に書かれている。ネイティブ加算を避けている理由は非正規化数の扱い（GPU は 0 扱い）だけで、指数の条件で除ける。NaN・inf は今の経路へ戻す。
- 見込みと導き方: 1 スレッドあたり soft-f64 加算が 8 回（2 回の合流 × 4 チャネル）、1 回 百数十命令とみて約 1.2K 命令。dX 役のスレッドあたりの全命令を約 8K とみると 15%。−100〜−250 µs。
- 費用: 小〜中。リスク: 条件の境目の取りこぼし。

**P4. dW の lane の割り当てと threadgroup の分け方**
- 何を変えるか: 今は `e = ci * k + kw` を lane に割り当てており、隣の lane が別の kw で `table` の別の行を読む。`kw = e / c`・`ci = e % c` にすると、隣の lane が同じ kw・連続した ci になり、同じ行の 64 float（256 B）が連続して読まれ、分岐の条件（`tp`・行の有無）が lane で揃う。あわせて、`ck + 1` 個の要素が 256 スレッドに対して k=3 で 193（利用率 75%）・k=5 で 321（2 周のうち 2 周目は 65 個）・k=7 で 449 なので、k=5 の threadgroup を要素の範囲で 2 つに分ける。
- bit 一致の根拠: 要素ごとの n 昇順の和は変わらない（要素の割り当てを変えるだけ）。
- 見込みと導き方: 要素数の利用率の損は全体で 約 25%（963 ÷ 1280）。並びの揃えの効果を合わせて dW・db 役の 10〜25%、−80〜−200 µs。
- 費用: 小。リスク: k=5 の分割で `tg_tp`・`tg_g` の読み込みが重複する（小さい）。

**P5. epilogue の z の使い回し**
- 何を変えるか: 後段は、tile の値 `v` から `z = relu(v + b) + mask` を、最大の鍵の計算・候補（first-match）の探索・一致数の計算の 3 つの passes でそれぞれ計算し直し、mask の添字も 64bit で組む。t_out = 135 は tile（144）1 枚に収まるので 3 つとも毎回走る。z（または鍵）を 1 回だけ計算してレジスタ（1 レーンあたり 5 値）へ持ち、3 つの passes で使い回す。
- bit 一致の根拠: 同じ式を 1 回だけ計算するだけで、値・比較の順序・NaN の扱いは変わらない。
- 見込みと導き方: 46.3 の切片（枝 3 本で約 590 µs）の 1/4〜2/3 が後段とみて、そのうち 3 passes の 2 つぶんの重複が省けるとすると −100〜−260 µs。切片の内訳は測っていないので、下側に寄せて −60〜−200 µs。
- 費用: 小。リスク: レジスタの増加。

**P6. 範囲外の fragment を省く**
- 何を変えるか: tile の列は 144 だが `t_out` = 135 で、8 列の fragment 18 個のうち最後の 1 個（列 136〜143）は全部範囲外。この fragment の MMA を省く。ただし 18 個は 2 つの simdgroup 列（各 9 個）に割ってあり、barrier で最も遅い側（9 個）に揃うので、省いても tile の時間は縮まない。tile を 136 列にして 17 個を 9 + 8 に割っても最大は 9 個のままで、列の割り当てを組み替える必要がある。
- bit 一致の根拠: 範囲外の列は出力へ影響しない（後段の検査が除く）。
- 見込みと導き方: 省けるのは MMA 全体の 1/18（5.6%）が上限で、組み替えの効果は MMA の割合（未測定。順伝播の 4〜6 割と仮定）に掛けて 0〜−70 µs。費用: 小〜中。リスク: tile 定数の変更に伴う他の変更（#5162 の 64 チャネル・256 スレッド）との整合。

**P7. 小さい dispatch の統合**
- 何を変えるか: AdamW（`adam_step` が 9 本。パラメータごと）・`split_dropout_bwd`（3 本）・予備のコピー（3 本）・非有限検査などを、1 つの表を引く 1 本の dispatch に統合する。
- bit 一致の根拠: どれも要素ごとに独立した演算。
- 見込みと導き方: 空の dispatch の直列の固定費の中央値 2.5 µs（0.4〜4.2）× 1 step の dispatch 数（20〜30 本と読んだ。数えていない）で上限 約 75 µs。小さい 8 部品の和 85.1 µs が上限でもある。
- 費用: 中（部品の `BackendOps` 口の追加を伴う）。

#### 調べて小さかった・既出のもの

- 順伝播の threadgroup の順（重い枝を先に走らせる）: 枝の単独の和が全体より約 58 µs（2.6%）大きいだけで、並びの偏りで得られる上限が小さい。
- 逆伝播の dW 役と dX 役の順（dX 役を先に）: 2 役の和 ÷ 全体 = 1.002 で、重なりがもともと小さい。順を変えても和は変わらない。
- bias の写し・予備のコピーの重なり（独立 dispatch を並列に走らせる案）: 重なって隠れる 2 部品の直列の費用の上限は数 µs（残差 U − G）。`MTLDispatchTypeConcurrent`（§24 の保留）に見合う効果がない。
- 既出（採用済み）: 順伝播の固定回数ループの展開（#5155）・256 スレッド・64 チャネル（#5162）・dX の 4 チャネル化（#5158）・dW・db の threadgroup 化（#5159）・padding 行の加算の省略（#5156）・soft-f64 の整数経路（#5164）・dX 役の当たり語の走査（#5224）。既出で不採用: 入力の行を threadgroup に置くだけの段（+2.9%・#5162）・dX の 8 チャネル化（#5158）・融合逆伝播の `THREADS` 512（#5224）。これらは出していない。
- 既出で承認が要らない範囲外: cb 1 個化・CE の GPU 化（#5232 の所有者の判断で行わない）・encode 削減・前倒し・spin（§40〜§44）。

### 46.5 数値契約に触れる案（列挙だけ。採否は所有者が決める）

| # | 案 | 触れる契約 | 見込み（推定） |
|---|---|---|---|
| N1 | dW・dX・embedding の soft-f64 逐次和を f32 加算・Kahan・pairwise に替える | n 昇順の binary64 逐次和（結合順・丸め） | 大。#5153 の事前見積もり（diagnostic 変種）の上限は約 1.95 ms/step だったが、整数経路（#5164）の前の値で、今の値ではない |
| N2 | dX の枝合流の順序（`merge_order`）を変える・fma で合流する | dX の合流順・丸め | 小（P3 の範囲） |
| N3 | dW・db の n の縮約を行列積（MMA）の形にする | 縮約の順・丸め（#5151 で「行列積の形にも戻していない」） | dW・db 役 818.8 µs の大半 |
| N4 | 順伝播の MMA を tf32・f16・bf16 にする / K を分割して足す（split-K） | K 昇順の FMA 連鎖・丸め | 大（MMA の部分）。順伝播の threadgroup は 384 で並列度は足りているので split-K の利点は小さい |
| N5 | padding 位置（全位置の約 37%。#5156 の値）の列の MMA・gather を省く | 非有限入力・大きい重みのとき出力が変わりうる | 大（未見積もり。省ける fragment の割合は未測定）。mask が −1e9 のとき `fl(r + m) = m` は `r < 32` の間だけ成り立つ。重みの L1 の上界でガードすれば全入力で bit 一致にできるが、上界が緩いと成立しない（初期値の分布を仮定した概算で 30 台になりうる。実測していない）。実データの `r` の最大は未測定 |
| N6 | 非有限検査 2 から m・v を外す | 検出の意味（見逃しの条件） | 最大 約 15 µs |

### 46.6 取り直し・ゲート・制約・分からなかったこと

- 取り直した trace は 0 件（15／15 が有効）。1 回目の駆動（11:17Z〜11:27Z）は、verify の事後ゲートが別ジョブ（Docker・Chrome。他ユーザーのプロセス）で発火し、driver.sh が correctness の失敗として止まった（verify 自体は rc=0・pass）。ほかのジョブは止めていない。driver.sh を「verify の事後ゲートが発火したら捨てて取り直す（最大 3 回）」に直し、全体を最初から取り直した（11:31Z〜12:20Z。判定規則は変えていない。1 回目の出力は commit していない）。2 回目の駆動のゲート: 事前ゲートの発火 8 回（verify xdiag の前など。静まるまで待った）、事後ゲートの発火 1 回（verify xdiag。上のとおり取り直した）。trace の run の事前・事後ゲートの発火は 0 回。
- 機体は Mac mini（M4）1 台・1 日・5 round。M5・M4 Max・CUDA・CPU・fill・層 a・b・d・下ろし方 A・wait は測っていない。
- 単独の時間（追加 dispatch）は、その範囲だけを 1 本の dispatch として流した値で、grid が小さい分の効率の違いを含む。融合順伝播では枝の単独の和が全体の 1.026 倍、融合逆伝播では 2 役の和が 1.002 倍で、全体の中での配分とのずれは小さいとみえるが、確かめていない。
- 空の dispatch の固定費（2.5 µs）は 5 run の範囲（0.4〜4.2 µs）が中央値と同程度で、1 dispatch あたりの値としては粗い。
- 分からなかったこと: (1) dX 役の中の内訳（当たり表の組み立て・fma・soft-f64 の合流・`w` の gather）。(2) 順伝播の切片（約 190〜200 µs/枝）の内訳（後段・起動・tile の端）。(3) embedding 逆伝播の行の長さの分布と、308.2 µs が鎖の長さで決まるのか全体の仕事量で決まるのか。(4) コンパイル後の命令数（46.4 の見込みは読みからの推定）。(5) P1 の条件が実データの何割の要素で成り立つか。
- 追加 dispatch の準備（シェーダの buffer 引数 1 つ・env の確認）で制御の時間が変わらないこと: xdiag の制御（追加 dispatch のない組だけ）の U1・U2 は split の U1・U2 と +0.77%・−0.03%（規則の 5% 以内）。計測後の集計の訂正: 集計は最初、追加 dispatch のある組も含めた 80 組の中央値で比べていて（+1.17%・+0.40%）、PROCEDURE 4. の「制御（追加なし）」と合っていなかった。追加のない組だけで出し直した（コミット済みの `trace/` から再集計。`aggregate.txt` を差し替え）。5% 以内の判定は変わらない。
- 規則からの逸脱（結果は変えない）:
  - 直した `driver.sh`（verify の事後ゲート発火の取り直し）を、測定の前にコミットしていない。2 回目の駆動は直した版を Mac へ転送して流し、コミットは結果と同じ `80a7dc71a` 以降になった。変更は verify の取り直しだけで、trace 15 本の run に事後ゲートの発火はない。測り直すかは所有者の判断に渡す。
  - 測定の間も、ssh で駆動の進み具合を見ていた（60 秒間隔の完了待ち・約 3 分ごとの `tail`・ゲート待ちの間の `ps` 1 回）。測定中に同じ機体で別コマンドを走らせない規則に触れる。trace の run のゲート発火は 0 回で、base の G1 の範囲は 2192.4〜2194.9 µs と狭く、影響は見えない。
  - 手順に書いた名前から変えた点が 2 つある: ビルドの lock の owner は `claude-5282-build`（PROCEDURE.txt に書いたとおり。依頼文の `claude-5282` から分けた）、本計測の作業先は `~/work/i5282-m`（動作確認の `~/work/i5282-w` と分けた）。
- 採否と次の手は決めていない。fandhe-edge-model には書いていない。

## 47. 試作 3 つ（先行 encode・マスクの前倒し・P3）を単独・全部 on で spin・wait・MLX の step_compile と同じ回に測る（#5291）

§43 の全部入りの再生（段 2a・Metal・下ろし方 B・encode lean・GPU 側の非有限検査・前倒し l2・spin）に、push しないローカルの試作 3 つ（#5285 の cb2 の先行 encode〔A〕・#5287 の次 step の dropout マスクの前倒し〔C1〕・#5288 の融合逆伝播カーネルの P3）を、単独と全部 on で載せ、main の wait・spin と、同じ回の MLX 0.32.2 GPU step_compile と並べた（#5290 で固定した手順）。統合はローカルのブランチ `proto/5278-all`（`fcbcaf229`。main `9aadeab0d` に 3 つの試作を merge したもの）。Apple M4（Mac mini）・T=135・batch 64・層 0・mask add・`--fused-pool public`・warmup 10・60 step・5 round。**値はすべて試作の診断値で、baseline にしない。** main の crates/・scripts/・公開面・依存・許容誤差は変えていない。

**結論（事前の規則どおりの判定）: 3 つの試作は単独でも全部 on でも、同じバイナリの全部 off（off）より短いと判定された。全 round で短い（5/5）。off との差は、先行 encode が −34.0 µs（S_pair 13.0）・マスクの前倒しが −38.3 µs（9.5）・P3 が −175.3 µs（9.5）・全部 on が −259.2 µs（−4.87%・9.7）。全部 on（5067.1 µs）は main の spin（5329.4 µs）より −262.3 µs（14.5）短く、同じ回の MLX GPU step_compile（5185.6 µs）より −118.5 µs（−2.28%・S_pair 32.2）短い。同じ回の spin は MLX より +143.8 µs 長かった（記録）。** 統合のバイナリの全部 off は main の spin と差なし（−3.1 µs・14.5。記録）。全 9 腕の `--verify-replay 60` は不一致 0・step ごとの loss の bit 列は全腕で一致。MLX の AdamW は bias 補正なしの式で、MLX との比は補正の差を含む（§42・§43 と同じ）。数字の出典は `docs/perf/logs/train-c3-breakdown-4701/combined-5291/aggregate.txt`。採否・本実装は所有者が決める。実装の issue は起票していない。

- 条件: Apple M4（Mac mini）・2026-12-20 UTC 22:27Z〜23:37Z（hw-lock〔owner `claude-5290`〕を全体で 1 回取得。ほかの owner はいなかった。10 時間の上限には達していない）。1 round は plain の 8 run（wait・spin・off・pre・mask・p3・all・mlx_compile）で、順は `combined-5290/PROCEDURE.txt` の固定表。trace は取っていない。
- 腕（fandhe-ai は共通の `--device metal --layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool public --replay on --replay-lowering b --replay-prefetch l2` の後）: wait・spin は main のバイナリで `--replay-wait wait`・`spin`。off は統合のバイナリで `--replay-wait spin`（スイッチ全部 off の対照。判定の基準）。pre は off に `--replay-pre-encode on`、mask は `--replay-prefetch-mask on`、p3 は `--replay-bwd-kernel p3`、all は 3 つ全部。MLX は `~/mlx-c3/c3_bench.py --device gpu --mode step_compile`（既存の venv）。全 run を `/usr/bin/time -l` の下で流した。P4・2 つ組の腕は時間では測っていない（理由は PROCEDURE。P4・P3+P4 は先行確認だけ）。
- 版: main `9aadeab0d`（base.bin）・統合 `fcbcaf229`（tree `905607ee009497348bc5f79f07e7d96fc2f655bc`。ローカルの `proto/5278-all` が `fcbcaf229` を指していることを測る前に確かめた）。手順・駆動・集計は main の `6472355c4` の版（`combined-5290/`）で、測り始めてから規則は変えていない。sha256 は `combined-5291/bin-sha256.txt`: driver.sh `4325ce916c8e16878fe05d658cb836cd19bbb593a2d6a27e92e0924ffe4f1815`・aggregate_5290.py `41500e86b6fdd572bd3e225bf161f519b642686d09a61b4498b49f0074cc1572`・base.bin `9555db84…27c1`・int.bin `ac3d2360…10a7`。base.bin・int.bin は動作確認（#5290）の build と同じ sha256 だった。
- hard 条件はすべて成立した（`aggregate.txt` の section 1 は「なし」）。先行確認の 9 腕は plain の前に駆動の verify-check（hard 条件・loss ビット列の一致）を通過した。on の腕のカウンタは効いていた（先行 encode: commits・deferred 69・discards・fallbacks 0・完了待ち 0。マスク: 使用 68 = staged 68。P3: dispatch 70）。全 run の replay_spin_fallbacks は 0。
- ゲート: 事前・事後ゲートの発火は 0 回、捨てた run・取り直しは 0 本。

### 47.1 step 時間（µs。plain。5 round の中央値〔min〜max〕）

| 腕 | step | round（r1〜r5） |
|---|---|---|
| wait（main） | 5554.7〔5537.6〜5565.2〕 | 5552.6・5565.2・5554.7・5561.2・5537.6 |
| spin（main） | 5329.4〔5325.6〜5340.1〕 | 5340.1・5335.5・5325.6・5329.4・5328.9 |
| off（統合・スイッチ全部 off） | 5326.3〔5321.3〜5330.8〕 | 5324.5・5330.8・5326.3・5321.3・5330.0 |
| pre（先行 encode） | 5292.3〔5282.3〜5295.3〕 | 5282.3・5292.9・5295.3・5282.8・5292.3 |
| mask（マスクの前倒し） | 5288.0〔5285.3〜5291.0〕 | 5286.5・5289.8・5291.0・5285.3・5288.0 |
| p3（P3） | 5151.0〔5149.0〜5154.1〕 | 5151.0・5152.8・5149.0・5150.5・5154.1 |
| all（3 つ全部 on） | 5067.1〔5059.2〜5068.9〕 | 5068.7・5061.0・5067.1・5059.2・5068.9 |
| MLX GPU step_compile | 5185.6〔5176.4〜5208.6〕 | 5185.6・5180.7・5176.4・5190.1・5208.6 |

### 47.2 判定（Δ = med(左) − med(右)。負なら左が短い。S_pair は 2 腕の round の範囲の大きい方で、round は除かない）

| 対 | Δ（µs） | 右比 | S_pair（µs） | 判定 | round ごとの差（左が短い round） |
|---|---|---|---|---|---|
| **pre − off** | −34.0 | −0.64% | 13.0 | **pre が短い** | −42.2・−37.9・−31.0・−38.5・−37.7（5/5） |
| **mask − off** | −38.3 | −0.72% | 9.5 | **mask が短い** | −38.0・−41.0・−35.3・−36.0・−42.0（5/5） |
| **p3 − off** | −175.3 | −3.29% | 9.5 | **p3 が短い** | −173.5・−178.0・−177.3・−170.8・−175.9（5/5） |
| **all − off** | −259.2 | −4.87% | 9.7 | **all が短い** | −255.8・−269.8・−259.2・−262.1・−261.1（5/5） |
| **all − spin** | −262.3 | −4.92% | 14.5 | **all が短い** | −271.4・−274.5・−258.5・−270.2・−260.0（5/5） |
| **all − mlx_compile** | −118.5 | −2.28% | 32.2 | **all が短い** | −116.9・−119.7・−109.3・−130.9・−139.7（5/5） |
| 記録: off − spin（統合のバイナリの対照） | −3.1 | −0.06% | 14.5 | 差なし | −15.6・−4.7・+0.7・−8.1・+1.1（3/5） |
| 記録: spin − wait | −225.3 | −4.06% | 27.6 | spin が短い | −212.5・−229.7・−229.1・−231.8・−208.7（5/5） |
| 記録: spin − mlx_compile | +143.8 | +2.77% | 32.2 | spin が長い | +154.5・+154.8・+149.2・+139.3・+120.3（0/5） |
| 記録: wait − mlx_compile | +369.1 | +7.12% | 32.2 | wait が長い | +367.0・+384.5・+378.3・+371.1・+329.0（0/5） |
| 記録: off − mlx_compile | +140.7 | +2.71% | 32.2 | off が長い | +138.9・+150.1・+149.9・+131.2・+121.4（0/5） |
| 記録: pre − spin | −37.1 | −0.70% | 14.5 | pre が短い | −57.8・−42.6・−30.3・−46.6・−36.6（5/5） |
| 記録: mask − spin | −41.4 | −0.78% | 14.5 | mask が短い | −53.6・−45.7・−34.6・−44.1・−40.9（5/5） |
| 記録: p3 − spin | −178.4 | −3.35% | 14.5 | p3 が短い | −189.1・−182.7・−176.6・−178.9・−174.8（5/5） |
| 記録: all − wait | −487.6 | −8.78% | 27.6 | all が短い | −483.9・−504.2・−487.6・−502.0・−468.7（5/5） |

- 加算性の記録（判定ではない。測った Δ だけで、単独の見込みの和は使っていない）: all − off = −259.2 µs、pre − off・mask − off・p3 − off の和 = −247.6 µs（差 −11.6 µs）。区間が重ならない（設計記録 §7）という見立てと矛盾しない大きさだが、差の −11.6 µs は S_pair（約 10〜13 µs）と同程度で、足し算が成り立つとも言い切れない。
- off は main の spin と差なし（−3.1 µs）で、統合のバイナリはスイッチ off では main の spin と同じとみてよい（記録）。
- 各単独の Δ は、各試作の確認で得た参考値と同じ大きさだった（#5285 の参考計測 −30〜−45 µs、#5288 の P3 が cb2 の GPU 時間で −175.2 µs）。これらの参考値は判定には使っていない。マスクの前倒しは、設計記録 §5 の見込み（マスク生成 40.9〜46.7 µs）よりやや小さい −38.3 µs だった。
- MLX との比（med ÷ med）: all 0.977・spin 1.028・off 1.027・wait 1.071。MLX との差は spin の +143.8 µs から、全部 on で −118.5 µs（MLX より短い側）に入った。MLX の AdamW は bias 補正なしの式で、この比は補正の差を含む。

### 47.3 CPU 時間（plain の run。`/usr/bin/time -l` の user + sys。プロセス全体。5 run の中央値〔min〜max〕）

| 腕 | user + sys（s） | (user + sys) ÷ real | ÷ 70 step（µs/step） | 同じ round の − off（µs/step） |
|---|---|---|---|---|
| wait | 0.04〔0.04〜0.04〕 | 0.087〔0.087〜0.089〕 | 571.4 | −5285.7 |
| spin | 0.41〔0.41〜0.41〕 | 0.953 | 5857.1 | 0.0 |
| off | 0.41〔0.41〜0.41〕 | 0.953 | 5857.1 | 0.0 |
| pre | 0.41〔0.40〜0.41〕 | 0.953〔0.952〜0.953〕 | 5857.1 | 0.0〔−142.9〜0.0〕 |
| mask | 0.41〔0.41〜0.41〕 | 0.953 | 5857.1 | 0.0 |
| p3 | 0.40〔0.40〜0.40〕 | 0.952 | 5714.3 | −142.9 |
| all | 0.39〔0.39〜0.39〕 | 0.951 | 5571.4 | −285.7 |
| MLX GPU step_compile（参考） | 0.12〔0.11〜0.12〕 | 0.250〔0.244〜0.255〕 | 1714.3 | — |

- 分解能は 10 ms（約 143 µs/step）。spin の腕はどれも待ちの間 1 core を使い（(user + sys) ÷ real が約 0.95）、試作 3 つはこれを減らさない。CPU 時間の差（p3 −142.9・all −285.7 µs/step）は、step が短くなった分に近く、分解能の 1〜2 単位。MLX は wait と同じく CPU が少ない側（wait の約 0.09 と spin の約 0.95 の間）。

### 47.4 先行確認（`--verify-replay 60`。metal。eager と照合。時間は使わない）

| 腕 | 引数 | rc・pass | 不一致 | 再生 step | 試作のカウンタ |
|---|---|---|---|---|---|
| wait | main・`--replay-wait wait` | 0・true | 0 | 59 | — |
| spin | main・`--replay-wait spin` | 0・true | 0 | 59 | — |
| off | 統合・スイッチ全部 off | 0・true | 0 | 59 | — |
| pre | `--replay-pre-encode on` | 0・true | 0 | 59 | commits 59・deferred 59・discards・fallbacks 0・完了待ち 0 |
| mask | `--replay-prefetch-mask on` | 0・true | 0 | 59 | staged 116・used 58・discarded {export: 58} |
| p3 | `--replay-bwd-kernel p3` | 0・true | 0 | 59 | dispatch p3 60 |
| all | 3 つ全部 | 0・true | 0 | 59 | 上の 3 つが同時に効いた |
| p4（時間は測らない） | `--replay-bwd-kernel p4` | 0・true | 0 | 59 | dispatch p4 60 |
| p3p4（時間は測らない） | `--replay-bwd-kernel p3p4` | 0・true | 0 | 59 | dispatch p3p4 60 |

- 全 9 腕で置き場の使用回数は staged 116・hits 58・discarded {export: 58}。step ごとの `loss_replay_bits` の列（60 個）の sha256 は 9 腕で一致した（`k/*.lossbits.sha256`）。生の jsonl は `k/*.full.jsonl.gz`。

### 47.5 候補ごとの採る価値の見込みと、本実装に要る承認（見込みは推定で、判定ではない。採否は決めていない）

| 候補 | この回の結果（off 比） | 採る価値の見込み | 本実装に要る承認・確認 |
|---|---|---|---|
| 先行 encode（A・#5285） | −34.0 µs（−0.64%）・5/5 | 小さいが一貫して短い。cb2 の encode を CE と重ねる効果（gap1）。trace は取っていないので、重なりの内訳は未確認 | (1) `BackendOps` への 3 メソッドの追加（内部トレイト・既定実装つき。tensor-core は公開クレートなので `docs/compat-api-scope.md` §0 との突合）。(2) `Batch: Send` の SAFETY コメントが `Deferred` にも成り立つことの文面更新と security-auditor の確認。(3) `#[doc(hidden)]` の診断口（スイッチ・失敗注入・カウンタ）の扱い（失敗注入は外すか `cfg(test)` に限る）。新しい `unsafe`・数値契約・許容誤差・依存の変更はない |
| マスクの前倒し（C1・#5287） | −38.3 µs（−0.72%）・5/5 | 小さいが一貫して短い。次 step のマスク生成を cb2 の GPU 実行中の窓へ移す効果（gap0）。呼び出し側が「次の seed を設定してから先読み」の順を守る前提（守らなければ毎回捨てるだけで正しさは損なわない） | tensor-core の `Xorshift64Star` への `Clone`・`PartialEq`・`Eq` の derive（内部クレート。facade は再公開しない。既存の `Generator::clone` のコメントが「`Xorshift64Star` に `Clone` を derive しない設計判断」と書いており、その判断の変更にあたる。`compat-api-scope.md` §0 との突合）。乱数の消費順は変えないので RNG 契約の承認は要らない（設計記録 §8 の 2） |
| P3（#5288） | −175.3 µs（−3.29%）・5/5 | 3 つの中で最大。GPU 稼働の短縮（cb2 の GPU 時間で −175 µs という #5288 の値と同じ大きさ）。実データでの「速い経路に入る要素の割合」は測っていない | 証跡テスト `crates/backend-metal/tests/replay_c3_backward_source_evidence.rs` の `accumulation_shapes_follow_main`（「ネイティブ f32 の加算で合流しない」検査）を、P3 の条件つきネイティブ合流（`rc3b_native_ok` のときだけ）に合わせて変える承認。あわせて、逐語モデル `replay_c3_backward_model.rs` を P3 の合流まで広げる。数値契約・許容誤差・`unsafe`・公開 API・依存は変えていない（実機の bit 一致テストと `--verify-replay` で bit 一致） |
| P4（#5288） | 時間は測っていない（先行確認だけ。不一致 0） | #5288 で効果が判別できず、本実装に進めない | — |
| 3 つ全部 on | −259.2 µs（−4.87%）・5/5。MLX step_compile より −118.5 µs | 区間が重ならず、ほぼ足し算で効いた（加算性の記録 −11.6 µs 差）。MLX の step_compile を下回る側に入るが、spin は待ちの間 1 core を使う（opt-in の CPU・遅延の取引は変わらない） | 上の 3 候補の承認がそれぞれ要る。組み合わせて使うときの追加の承認は見つかっていない（3 スイッチの独立と bit 一致は統合ブランチで確認済み） |

**決定（2026-12-21・所有者。[#5292 のコメント](https://github.com/Fandhe-AI/fandhe-ai/issues/5292#issuecomment-7897636965)）。** 上の表の採否は次のとおり決まった。値は spin（opt-in）での測定で、既定の wait での効果は本実装の PR で確かめる。数値契約・許容誤差・依存の変更はない。本実装のイシューの起票は所有者の承認の後で、まだ起票していない。

- P3（#5288）: **本実装に進む**（off 比 −175.3 µs）。本実装の PR で扱う承認事項は、証跡テスト `accumulation_shapes_follow_main` の検査の変更（逐語モデルを P3 の合流まで広げる）
- マスクの前倒し（#5287）: **本実装に進む**（off 比 −38.3 µs）。承認事項は `Xorshift64Star` への `Clone`・`PartialEq`・`Eq` の derive
- 先行 encode（#5285）: **進まない**（−34.0 µs に対し、`BackendOps` 3 メソッドの追加・`Deferred` の `Send` の SAFETY 変更・診断口と、承認が重い）。試作ブランチと本節は残す
- P4（#5288）: **進まない**（効果を判別できない）
- 候補ごとの記録は `docs/metal-replay-remaining-gap-candidates-design.md` §11

### 47.6 取り直し・ゲート・制約・手順からの逸脱

- 取り直し・捨てた run は 0 本。事前・事後ゲートの発火は 0 回。先行確認 9 本・plain 40 本（5 round × 8 腕）はすべて成立した。計測前に固定した手順・判定規則・腕の順は、測り始めてから変えていない（`combined-5290/PROCEDURE.txt` の「実施記録」）。
- 手順からの逸脱: なし。作業ディレクトリは `~/work/i5291`（手順の既定の `~/work/w5290` の代わり。環境変数 `C3_5290_DIR` で指定）。測っている間は Mac に追加の ssh をしていない（起動した 1 本の ssh で駆動のログを流した）。計測の終了後に、結果の取得と後片付けの ssh をした。
- 制約: 試作のコードの値で、本実装は違う形になりうる。単独 3 つと全部 on の 1 通りで、2 つ組・P4 の時間は測っていない。Apple M4・1 台・1 区間・5 round。M5・M4 Max・CUDA・CPU・下ろし方 A は測っていない。trace は取っていないので、効果を完了通知の遅れ・GPU 開始の遅れ・GPU 稼働に分けていない。CPU 時間はプロセス全体の値で分解能 10 ms。電力・発熱・ほかのプロセスとの競合は測っていない。MLX との比は bias 補正の差を含む。
- 試作のブランチ（`proto/5285-a-pre-encode`・`proto/5287-c1-mask`・`proto/5288-d-kernels`・`proto/5278-all`）は push していない。試作の diff の `unsafe` を含む追加行は 0 件（`git diff origin/main -- crates | grep '^+.*unsafe'`）。fandhe-edge-model には書いていない。

## 48. 次 step の dropout マスクの前倒しを本実装した（#5307）

§47 の試作 C1（#5287）を、診断スイッチなしで本実装した。試作の測定値の節（§47）は書き換えていない。この節に新しい測定値はない（既定の wait での効果は Phase 2 で確かめる）。

- 先読み（`step_with_lookahead`・`prefetch`）が置き場へ載せるとき、次の dropout マスクもグローバル RNG の写しから作って載せる。先読みは RNG を進めない。次の step の入口で「グローバル RNG の状態が写しと同じ」ときだけ、状態をマスク生成後へ置き換えてマスクを使う。違えば捨てて、前倒しなしと同じ手順で引く。乱数の消費順・量・マスクの値・step ごとの loss は前倒しなしと変わらない。
- マスクはホストのメモリだけに置く。実行中の cb が読むデバイスのバッファへは書かず、アップロードは入口の `upload_inputs`（前倒しなしと同じ位置）で行う（二重バッファの契約。`crates/autodiff/src/replay/prefetch_mask.rs` の冒頭）。
- 利益が出るのは、呼び出し側が「次の seed を設定してから先読み」の順にしたとき（`step_submit` → `manual_seed` → `prefetch` → `step_finish`。c3_train_breakdown の `--replay-prefetch l2`）。`step_with_lookahead`（l1）は先読みの後に seed を設定するので毎回捨てるだけで、正しさは損なわない。
- 診断口: `__ReplayPrefetchCounters` の `mask_staged`・`mask_used`・`mask_discarded`（捨てた理由。`rng_mismatch` は RNG の状態が合わなかった場合）。c3_train_breakdown の先読みの行に `replay_prefetch_mask_*` として出る。on/off のスイッチと `--replay-prefetch-mask` は持たない。
- 承認事項: `Xorshift64Star` への `Clone`・`PartialEq`・`Eq` の derive（#5292）。`fandhe_ai_autodiff` と facade はこの型を再公開していない（`facade_does_not_expose_rng_internal_types` が機械検査）。

## 49. P3（融合逆伝播の dX 合流の条件つきネイティブ加算）の本実装（#5306）

§47 の P3（#5288）を、切り替えの口を持たない唯一の経路として `crates/backend-metal` へ入れた。§47 の測定値は試作の診断値で、本節は値を足さない（既定の wait での効果は別 issue で測る）。

- 内容: `shaders/replay_c3_backward.metal` の dX 合流（枝を merge_order で重ねる加算）を、4 チャネルとも両項が `rc3b_native_ok`（0、または指数部 27〜254 の正規数）のときだけ `rc3b_add_native`（ネイティブ f32 加算）にし、それ以外は 4 本とも従来の binary64 経由にする。条件の下では非零の和も非正規化数にならず、GPU の非正規化数の 0 扱いに触れないので、結果は binary64 経由と bit 一致する。
- 入れなかったもの: P4（dW・db 役の lane 割り当てと k=5 の分割。効果を判別できず進まない決定〔`metal-replay-remaining-gap-candidates-design.md` §11〕）、変種の切り替え（`__set_replay_bwd_kernel`・`--replay-bwd-kernel`）、診断カウンタ。公開 API・`unsafe`・依存・数値契約・許容誤差は変えていない。
- 証跡テスト `accumulation_shapes_follow_main`（承認済み・#5292）: 「ネイティブ f32 の加算で合流しない」検査を、条件つきネイティブ加算（`native` の判定・`rc3b_native_ok`・`rc3b_add_native` の字句）の検査に広げた。binary64 経由の合流の字句と、`cur[j] + d`・`cur[j] += ` の不在の検査は残している。ほかの証跡テストは変えていない。
- 逐語ホストモデル（`replay_c3_backward_model.rs` のテスト）: dX 合流をシェーダと同じ形（4 チャネルとも条件を満たすときだけネイティブ加算、そうでなければ 4 本とも binary64 経由）に広げた。2 項の条件つき合流が binary64 経由の合流と bit 一致することを、指数部の境目（0・1・26〜29・254・255）・桁落ち・相殺・overflow の境目・ゼロの符号の対で確かめる。
- 実機テスト（`replay_c3_backward_merge_real_device_tests_5306.rs`・`#[ignore]`）: 融合逆伝播の出力を、枝を 1 本ずつ流した dX を合流順に binary64 経由で足したモデルと `to_bits` で突き合わせる。乱数・C3 の実形・境目・相殺・overflow・非正規化数・NaN・inf・ゼロ行を含み、ネイティブ加算に入る群と戻る群の両方が存在することも確かめる。

## 50. 本実装後の main（P3・マスクの前倒し）を本実装前の main と spin・wait・MLX の step_compile と同じ回に測る（#5309）

§47 の試作から本実装した 2 つ（#5306 の P3・#5307 のマスクの前倒し）が入った main `2373223fd`（after）を、入る前の main `af9700a40`（before。crates/ は §47 の base と同じコード）と、spin・wait の 2 通りで、同じ回の MLX 0.32.2 GPU step_compile と並べた（手順は測る前にコミットした `docs/perf/logs/train-c3-breakdown-4701/after-impl-5309/PROCEDURE.txt`〔`d7509d892`〔PR #5312 のコミット一覧に残り、squash 後も PR から辿れる〕〕）。Apple M4（Mac mini）・T=135・batch 64・層 0・mask add・`--fused-pool public`・`--replay on --replay-lowering b --replay-prefetch l2`・warmup 10・60 step・5 round。**値はすべて診断値で、baseline にしない。** crates/・数値契約・許容誤差・依存は変えていない（測っただけ）。

**結論（事前の規則どおりの判定）: 既定の wait での本実装の効果は −224.1 µs（−4.04%）で、after_wait が短いと判定された（S_pair 85.4。5/5 の round で短い）。spin でも −222.5 µs（−4.17%・S_pair 16.4・5/5）。本実装後の spin は MLX step_compile より −98.1 µs（−1.89%・S_pair 36.9・5/5）短く、本実装後の既定の wait は MLX より +122.4 µs（+2.35%・S_pair 36.9・0/5）長い。** 先行確認の 4 腕（before・after の spin・wait）は `--verify-replay 60` の不一致 0・step ごとの loss の bit 列の sha256 が全腕で一致（本実装は数値を変えない）。MLX の AdamW は bias 補正なしの式で、MLX との比は補正の差を含む（§42・§43・§47 と同じ）。数字の出典は `docs/perf/logs/train-c3-breakdown-4701/after-impl-5309/aggregate.txt`。

- 条件: Apple M4（Mac mini）・2026-12-21 UTC 03:57Z〜04:36Z（hw-lock〔owner `claude-5309`〕を全体で 1 回取得。ほかの owner はいなかった）。1 round は plain の 5 run（before_spin・before_wait・after_spin・after_wait・mlx_compile）で、順は PROCEDURE の固定表（5 腕が各位置を 1 回ずつ通る）。全 run を `/usr/bin/time -l` の下で流した。trace は取っていない。
- 腕: before_* は `af9700a40`（`--replay-wait spin|wait`）、after_* は `2373223fd`（同じ引数）。スイッチ（`--replay-prefetch-mask`・`--replay-bwd-kernel`）は両方のバイナリに無く、after は常に P3・マスクの前倒しが有効。2 つの版の差を P3 とマスクに分ける腕は無い（分けていない）。
- 版・sha256（`bin-sha256.txt`）: before.bin `9555db84…27c1`（§47 の base.bin と同じ sha256）・after.bin `1375848e…23f0`・driver.sh `ba1c859a…7f25`・aggregate_5309.py `5aca1b2b…ecfd`。手順・駆動・集計は測定前のコミット `d7509d892` のもので、測り始めてから規則は変えていない。
- hard 条件はすべて成立した（`aggregate.txt` の section 1 は「なし」）。after のマスクのカウンタは plain の全 run で staged = used = 68・discarded {}（置き場と同じ）、before にマスクのキーは無い。spin の全 run で replay_spin_fallbacks は 0。
- ゲート: 事前・事後ゲートの発火は 0 回、捨てた run・取り直しは 0 本。

### 50.1 step 時間（µs。plain。5 round の中央値〔min〜max〕）

| 腕 | step | round（r1〜r5） |
|---|---|---|
| before_spin（本実装前・spin） | 5330.3〔5325.6〜5342.0〕 | 5327.0・5330.3・5331.9・5325.6・5342.0 |
| before_wait（本実装前・wait。既定） | 5552.4〔5486.2〜5571.6〕 | 5486.2・5552.4・5571.6・5558.3・5550.7 |
| after_spin（本実装後・spin） | 5107.8〔5103.5〜5112.0〕 | 5109.0・5112.0・5103.5・5107.8・5105.2 |
| after_wait（本実装後・wait。既定） | 5328.3〔5321.5〜5345.5〕 | 5345.5・5328.3・5323.9・5334.1・5321.5 |
| MLX GPU step_compile | 5205.9〔5185.6〜5222.5〕 | 5222.5・5205.9・5200.9・5185.6・5209.0 |

### 50.2 判定（Δ = med(左) − med(右)。負なら左が短い。S_pair は 2 腕の round の範囲の大きい方で、round は除かない）

| 対 | Δ（µs） | 右比 | S_pair（µs） | 判定 | round ごとの差（左が短い round） |
|---|---|---|---|---|---|
| **after_wait − before_wait**（既定の wait での効果） | −224.1 | −4.04% | 85.4 | **after_wait が短い** | −140.7・−224.1・−247.7・−224.2・−229.2（5/5） |
| **after_spin − before_spin** | −222.5 | −4.17% | 16.4 | **after_spin が短い** | −218.0・−218.3・−228.4・−217.8・−236.8（5/5） |
| **after_spin − mlx_compile** | −98.1 | −1.89% | 36.9 | **after_spin が短い** | −113.5・−93.9・−97.4・−77.8・−103.8（5/5） |
| **after_wait − mlx_compile** | +122.4 | +2.35% | 36.9 | **after_wait が長い** | +123.0・+122.4・+123.0・+148.5・+112.5（0/5） |
| 記録: before_spin − mlx_compile | +124.4 | +2.39% | 36.9 | before_spin が長い | +104.5・+124.4・+131.0・+140.0・+133.0（0/5） |
| 記録: before_wait − mlx_compile | +346.5 | +6.66% | 85.4 | before_wait が長い | +263.7・+346.5・+370.7・+372.7・+341.7（0/5） |
| 記録: before_spin − before_wait | −222.1 | −4.00% | 85.4 | before_spin が短い | −159.2・−222.1・−239.7・−232.7・−208.7（5/5） |
| 記録: after_spin − after_wait | −220.5 | −4.14% | 24.0 | after_spin が短い | −236.5・−216.3・−220.4・−226.3・−216.3（5/5） |

- 効果の大きさの記録（判定ではない）: wait −224.1 µs と spin −222.5 µs で、差は −1.6 µs（wait の方がわずかに大きい）。効果は待ち方によらずほぼ同じ大きさだった。
- MLX との比（med ÷ med）: after_spin 0.981・after_wait 1.024・before_spin 1.024・before_wait 1.067。
- wait の対の S_pair（85.4 µs）は before_wait の round 1（5486.2 µs。ほかの round は 5550.7〜5571.6）が広げている。規則どおり round は除かず、この値で判定した（判定は S_pair が 85.4 でも −224.1 が超える）。round 1 の before_wait が低かった原因は調べていない（未解明。ゲートの発火・取り直しは無かった）。この round を除くと wait の Δ は −229.3 µs で同じ大きさになるが、判定には使っていない。
- 事前に登録していない観察（判定ではない）: after_wait の med（5328.3 µs）は before_spin の med（5330.3 µs）とほぼ同じだった。本実装により、既定の wait が本実装前の spin と同じ step 時間になっている。
- 参考（判定に使っていない）: §47 の試作の off 比は P3 −175.3 µs・マスク −38.3 µs（和 −213.6 µs。spin）で、この回の spin の −222.5 µs はそれより 8.9 µs 大きい。同じ回の測定ではなく、本実装は試作と違う形でもあるので、突き合わせの結論は出さない。

### 50.3 CPU 時間（plain の run。`/usr/bin/time -l` の user + sys。プロセス全体。5 run の中央値〔min〜max〕）

| 腕 | user + sys（s） | (user + sys) ÷ real | ÷ 70 step（µs/step） | 同じ round の − 本実装前の同じ待ち方（µs/step） |
|---|---|---|---|---|
| before_spin | 0.41〔0.41〜0.42〕 | 0.953 | 5857.1 | — |
| before_wait | 0.04〔0.04〜0.04〕 | 0.089 | 571.4 | — |
| after_spin | 0.40〔0.40〜0.40〕 | 0.952 | 5714.3 | −142.9〔−285.7〜−142.9〕 |
| after_wait | 0.04〔0.04〜0.04〕 | 0.091 | 571.4 | 0.0〔0.0〜0.0〕 |
| MLX GPU step_compile（参考） | 0.11〔0.11〜0.12〕 | 0.244 | 1571.4 | — |

- 分解能は 10 ms（約 143 µs/step）。spin は待ちの間 1 core を使い（約 0.95）、wait は CPU が少ない（約 0.09）。この取引は本実装でも変わらない。after_spin の差（−142.9 µs/step）は分解能の 1 単位で、step が短くなった分に近い。after_wait は差なし。

### 50.4 先行確認（`--verify-replay 60`。metal。eager と照合。時間は使わない）

| 腕 | rc・pass | 不一致 | 再生 step | 置き場 staged・hits・discarded | マスクのカウンタ（staged・used・discarded） |
|---|---|---|---|---|---|
| before_spin | 0・true | 0 | 59 | 116・58・{export: 58} | —（キーなし） |
| before_wait | 0・true | 0 | 59 | 同上 | — |
| after_spin | 0・true | 0 | 59 | 同上 | 116・58・{export: 58} |
| after_wait | 0・true | 0 | 59 | 同上 | 116・58・{export: 58} |

- 4 腕の step ごとの `loss_replay_bits` の列（60 個）の sha256 は一致した（`k/*.lossbits.sha256`。生の jsonl は `k/*.full.jsonl.gz`）。

### 50.5 取り直し・ゲート・制約・手順からの逸脱

- 取り直し・捨てた run は 0 本。事前・事後ゲートの発火は 0 回。先行確認 4 本・plain 25 本（5 round × 5 腕）はすべて成立した。計測前に固定した手順・判定規則・腕・round の順・集計は、測り始めてから変えていない（`after-impl-5309/PROCEDURE.txt` の「実施記録」）。
- 手順からの逸脱（1）: 手順のコミット（`d7509d892`。ブランチ `docs/5309-after-impl-measure` 上のコミットで、測定の時点で未 push）の前に、駆動と集計の下書きを Mac で 1 round だけ動作確認し（別の区間・owner `claude-5309s`。build はこの区間で済んでいた）、集計の先頭 40 行まで（先行確認と before_spin 5341.7・before_wait 5571.1・after_spin 5108.9 µs の 1 round 分。after_wait・MLX は見ていない）の値を見てからコミットした。依頼の「測る前に値を見ない」からの逸脱で、#5290 に前例がある。見た値で規則・腕・round の順・駆動・集計は変えていない（動作確認時の driver.sh・aggregate_5309.py の sha256 は手順のコミットの版と同じ。`PROCEDURE.txt` の「動作確認の結果」と「実施記録」）。測定ではコミットの版を使い、Mac の sha256 の一致を確かめた。
- 手順からの逸脱（2）: 測定後の取得の作業中に、ローカルの作業用ディレクトリ（結果の取り出し先）を `rm -rf` で 1 回消した（Mac では使っていない。結果・Mac の作業先には影響しない）。
- 上の 2 件のほかの手順からの逸脱: なし。作業ディレクトリは `~/work/i5309`。測っている間は Mac に追加の ssh をしていない（駆動の終了を待つ 1 本だけ）。
- 制約: Apple M4・1 台・1 区間・5 round。本実装前後の差を P3 とマスクに分けていない（切り替えが無い）。trace は取っていないので、効果を GPU 時間・空き時間に分けていない。CPU 時間はプロセス全体で分解能 10 ms。電力・発熱・ほかのプロセスとの競合は測っていない。MLX との比は bias 補正の差を含む。M5・M4 Max・CUDA・CPU・下ろし方 A は測っていない。spin は opt-in のまま（既定にしない決定は変えていない）。

## 51. embedding の順・逆をホストで計算する（#5035）

`c3_train_breakdown` と利用側の学習ループを同じ Apple M5 で並べ、公開 API のままの Metal 学習
（`--fused-pool public`・記録と再生なし・T=135・batch 64）で縮められる所を直した。

- 条件: Apple M5（10 コア）・電源接続・低電力モードオフ。1 本ごとに 1 分 load average が 10 未満になるのを待った。
- 直す前は `c399fbf1b`。利用側ループの 1 step は 70 step の中央値を 5 本測った中央値。
- 値は診断値で、baseline にしない。

### 51.1 組み方の差ではない

直す前の 2 つのループを交互に 3 本ずつ測った（load 6.3〜7.4。1 step は層 0、待ちの回数は層 d）。

| ループ | Metal の 1 step（ms） | 逆伝播の完了待ち | CPU の 1 step（ms） |
| --- | --- | --- | --- |
| `c3_train_breakdown` | 9.97・10.26・10.33 | 6 回 | 5.26・5.87・6.02 |
| 利用側のループ | 10.14・11.33・17.34 | 6 回 | 5.10・5.45・6.04 |

- 待ちの回数は同じで、速い回の区間も同じ大きさ（融合順伝播 2.9 ms・逆伝播 5.2〜5.3 ms・embedding 順伝播 0.9 ms）。
- Metal では 1 step 全体が約 10 ms の回と約 17 ms の回に分かれ、遅い回は GPU を使うどの区間も 1.4〜1.8 倍になる。
  両方のループに出るので、組み方とは関係しない。原因は調べていない。

### 51.2 直した所と 1 step の内訳

テープの embedding は入力も出力もホストにあり、計算より GPU への転送と完了待ちが高くつく。
順伝播はホストの行コピー、逆伝播は `N * D` が `2^21` 以下ならホストの `f64` 逐次和にした。
結果は GPU カーネル・CPU 本体と bit 一致する（NaN はクラス一致）。

| 区間（ms） | Metal 前 | Metal 後 | CPU 後 |
| --- | --- | --- | --- |
| 1 step（層 0） | 10.39 | 9.98（速い回 9.47） | 5.25 |
| embedding 順伝播 | 0.97 | 0.07 | 0.07 |
| 融合順伝播 3 本 | 2.96 | 2.94 | 2.08 |
| cat・dropout・全結合の順伝播 | 0.69 | 0.70 | 0.20 |
| 逆伝播の計 | 5.48 | 4.84 | 2.74 |
| 逆伝播のうち embedding | 0.75 | 0.14 | 0.12 |
| 逆伝播のうち融合 3 本 | 3.59 | 3.61 | 1.69 |
| 逆伝播のうち MatMul | 0.35 | 0.37 | 0.08 |
| 逆伝播の完了待ちの回数 | 6 | 5 | 0 |

- embedding の 2 区間で 1.5 ms 縮んだ。1 step の中央値の差は、区間を測る層 a で 1.5 ms（10.44 → 8.97）、
  層 0 で 0.4 ms と食い違う。層 0 の後の 5 本は 9.47〜14.27 ms に散っており、縮み幅は 0.4〜1.5 ms としか言えない。
- しきい値の根拠: 逆伝播の単体は `N * D` = 0.55M で GPU 0.95 ms・ホスト 0.23 ms、4.2M でほぼ同じ、16.8M で GPU 11.0 ms・ホスト 15.4 ms
  （load 32 の参考値）。

### 51.3 学習全体（40 epoch・560 step・seed 42〜44）

| 条件 | 組 | Metal 前（秒） | Metal 後（秒） | CPU 前（秒） | CPU 後（秒） |
| --- | --- | --- | --- | --- | --- |
| load 6 未満・他プロセスの CPU 合計 200% 未満 | 5 | 6.30（6.08〜6.87） | 5.53（5.00〜6.20） | 3.14（2.91〜3.82） | 3.04（2.92〜8.22） |
| load 10 未満 | 9 | 7.04（5.86〜10.49） | 6.05（5.27〜13.98） | 3.66（3.00〜6.25） | 3.18（2.94〜4.67） |

- 値は中央値（最小〜最大）。1 行目は 9 組の予定で始め、15 分の上限までに揃った 5 組。
- 組ごとの差（後 − 前）の中央値は、1 行目で −0.85 秒（5 組中 4 組で短い）、2 行目で −0.66 秒（9 組中 7 組で短い）。
- CPU の経路は変えていない。CPU 側の前後の差は測定の揺れ。

loss（先頭 14 step と最後）・予測は、前後の全組で完全に一致した。

### 51.4 残り（見込みは推定で、判定ではない）

- 融合逆伝播 3 本の待ちを、`conv2d` の逆伝播と同じように 1 回へまとめる。融合の順・逆は 1 step の約 2/3（6.6 ms）を占める。
- dropout・全結合の順・逆を小さい形だけホストで計算する。CPU との差は計 約 0.8 ms。全結合は GPU と丸めが変わる。
- Apple M4 の GPU 稼働は 1 step 4.31 ms（§34.4）で、560 step なら 2.4 秒。GPU を使わない区間が 1 ms 以上残るので、
  待ちの空きを 0 にしても公開 API のままでは 2.5 秒に届かない見込み。M5 の GPU 稼働は測っていない。

## 52. 融合逆伝播 3 本の完了待ちを 1 回にし、dX を GPU で足す（#5035）

§51.4 の 1 つ目の残りを直した。公開 API は変えず、記録と再生も使わない。

- 条件: Apple M5（10 コア）・macOS 26.6.2・電源接続・低電力モードオフ。1 分 load average は各表に書く。
- 直す前は `71434eac1`。「待ち 1 回」は 3 本を積んでから読み戻しをまとめた版（#5333）、「dX の合算」はさらに
  3 本の dX を GPU 上で足して 1 本だけ読み戻す版。
- 値は診断値で、baseline にしない。

### 52.1 1 step の内訳

利用側と同じ形のループを 3 版交互に 3 回測った中央値（T=135・batch 64・1 回は 70 step の中央値。load 3.7〜5.3）。

| 区間（ms） | 直す前 | 待ち 1 回 | dX の合算 |
| --- | --- | --- | --- |
| Metal の 1 step（層 0） | 8.62 | 7.90 | 7.36 |
| 逆伝播の計 | 4.71 | 4.01 | 3.59 |
| 逆伝播のうち融合 3 本 | 3.46 | 2.80 | 2.90 |
| 逆伝播のうち勾配の足し込み | 0.50 | 0.50 | 0.00 |
| 融合順伝播 3 本 | 2.84 | 2.84 | 2.78 |
| 逆伝播の完了待ちの回数 | 5 | 3 | 3 |
| CPU の 1 step（層 0） | 5.12 | — | 5.02 |

CPU はこの経路に入らない（`conv2d_backward_prefers_resident` が偽）。CPU の差は測定の揺れ。

### 52.2 学習全体（40 epoch・560 step・seed 42〜44）

| 装置 | 回数 | 直す前（秒） | 待ち 1 回（秒） | dX の合算（秒） |
| --- | --- | --- | --- | --- |
| Metal（load 4.3〜6.0） | 12 | 5.08（4.86〜5.78） | 4.65（4.46〜6.49） | 4.42（4.21〜5.07） |
| CPU（load 5.0〜6.4） | 5 | 2.86（2.85〜2.90） | — | 2.82（2.81〜2.86） |

- 値は中央値（最小〜最大）。CPU は 6 組測り、load が 7 を超えた 1 組を除いた。
- Metal の対の差（後 − 前）の中央値は、待ち 1 回で −0.25 秒（12 組中 9 組で短い）、dX の合算で −0.68 秒（12 組すべてで短い）。
- 待ち 1 回の版が長い 3 組は、4 巡のうち前半の 2 巡だけに出た。原因は調べていない。
- loss（先頭 14 step）と予測は、同じ装置・seed の全組で前後が完全に一致した。

### 52.3 M5 の GPU 稼働

`c3_train_breakdown`（`--fused-pool public`・層 0・40 step）を Metal System Trace で両版交互に 3 本ずつ記録した（load 4.7〜5.4）。
トレース中は 1 step が約 1 ms 長くなる。

| 項目 | 直す前 | dX の合算 |
| --- | --- | --- |
| 1 step の周期（ms） | 9.65〜10.95 | 8.34〜8.58 |
| GPU 稼働（ms） | 3.24〜3.54 | 3.66〜3.68 |
| GPU の空き（ms） | 6.37〜6.89 | 4.63〜4.89 |
| cb の数 | 11 | 12 |
| 完了待ちの回数（cb の並びからの推定） | 11 | 9 |

- GPU 稼働は 560 step で約 2.1 秒。残りは待ちとホスト処理。
- cb 1 個を待つたびに、開始の遅れ約 0.17 ms と完了通知の遅れ約 0.06 ms がかかる。
- 融合以外の小さい cb 5 個は、GPU 時間の計が約 0.025 ms なのに、前の空きの計が約 1.5 ms ある。
- 逆伝播の終わりから次の step の最初の融合順伝播までの空きは約 1.4〜1.6 ms。

### 52.4 残り（見込みは推定で、判定ではない）

| 縮める所 | 1 step の見込み | 支障 |
| --- | --- | --- |
| dropout・全結合などの小さい cb 5 個をホストで計算する | 0.8〜1.1 ms | 全結合は GPU と丸めが変わり、bit 一致しない |
| 融合順伝播 3 本の待ちを 1 回にする | 0.5〜0.9 ms | 値を後から埋めるノードと、GPU の失敗を返す時点の設計が要る |
| step の間のホスト処理（約 1.5 ms） | 未測定 | 内訳を分けていない |

- 上の 2 つを両方できても 1 step は約 5.4〜6.1 ms、560 step で約 3.0〜3.4 秒。2.5 秒（1 step 約 4.5 ms）には届かない。
- 届かせるには、GPU 稼働 3.7 ms に対して空きを 0.8 ms まで減らす必要がある。step の間の空きだけで 1.4 ms あるので、
  ホスト処理を GPU の実行と重ねる仕組みが要る。値をその場で返す今の公開 API のままでは難しい。
- 1 step が 10 ms を超える遅い回（§51.1）は今回も 1 度出た。その回は 1 step 11.3〜14.3 ms で、逆伝播の完了待ちの時間が
  約 2.5 ms から 5.4 ms に延びていた。GPU 側の実行か通知が遅くなったとみられるが、原因は確かめていない。

## 53. 融合順伝播 3 本の完了待ちを 1 回にする（#5035）

§52.4 の 2 つ目の残りを直した。公開 API は変えず、記録と再生も使わない。

- 条件: Apple M5（10 コア）・macOS 26.6.2・電源接続・低電力モードオフ。1 本ごとに 1 分 load average が 7 未満になるのを待ち、
  前後を交互に測った。
- 直す前は `d3179f5bd`、直した後は #5336（`5389c96ce`）。利用側と同じ形のループ（T=135・batch 64・40 epoch・
  seed 42〜44）を使った。
- 値は診断値で、baseline にしない。

### 53.1 1 step の内訳

70 step の中央値を Metal 5 回・CPU 3 回測った中央値（load 6.2〜7.5）。

| 区間（ms） | Metal 前 | Metal 後 | CPU 前 | CPU 後 |
| --- | --- | --- | --- | --- |
| 1 step（層 0） | 7.57 | 6.81 | 5.08 | 5.13 |
| 融合順伝播 3 本 | 2.82 | 1.99 | 1.99 | 2.02 |
| cat・dropout・全結合の順伝播 | 0.67 | 0.72 | 0.19 | 0.19 |
| 逆伝播の計 | 3.65 | 3.67 | 2.56 | 2.60 |

CPU はこの経路に入らない（`conv2d_forward_prefers_resident` が偽）。CPU の差は測定の揺れとみている。

### 53.2 学習全体（40 epoch・560 step・seed 42〜44）

| 装置 | 組 | 直す前（秒） | 直した後（秒） |
| --- | --- | --- | --- |
| Metal（load 3.4〜6.7） | 12 | 4.50（4.46〜5.33） | 4.00（3.95〜4.27） |
| CPU（load 3.4〜6.1） | 6 | 2.87（2.85〜2.94） | 2.91（2.87〜2.93） |

- 値は中央値（最小〜最大）。Metal は 12 組すべてで短く、対の差の中央値は −0.49 秒。
- loss（先頭 14 step と最後）と予測は、Metal・CPU の全組で前後が完全に一致した。
- 学習 1 回の完了待ち（`wait_until_completed` の計数）は 5,050 回から 3,926 回。1 step では 9 回から 7 回になる。
- 残る 7 回の内訳は、融合順伝播 1・dropout や全結合などの小さい演算 5・融合逆伝播 1。

### 53.3 1 step が 10 ms を超える遅い回

140 step の学習を 70 回くり返し、その間にほかのプロセスが使った GPU 時間を `ioreg` の `accumulatedGPUTime` から求めた（load 7〜10）。

- 1 step が 10 ms を超えた 69 回は、ほかのプロセスの GPU 時間が経過時間の 24〜34% あった。超えなかった 1 回（7.64 ms）は 18%。
- 使っていたのは主に WindowServer・iOS Simulator・動く壁紙。
- 別の 25 回（load 4.1〜5.5）では、GPU 全体の使用率の最大が 75% の 6 回は 1 step が 6.75〜7.01 ms で揃い、
  遅い区間が出た回はどれも 80% を超えた。
- CPU だけを使う別の学習と 3 回並べると（load 6.3〜14.8）、1 step は 17.0〜19.6 ms、逆伝播の完了待ちは 2.65 ms から
  7.5〜7.8 ms に延びた。このときのほかのプロセスの GPU 時間は測っていない。
- 遅い回は、ほかのプロセスが GPU や CPU を使う時間と重なって出るとみられる。同時に起きたことの観察で、原因の切り分けはしていない。

### 53.4 残り（見込みは推定で、判定ではない）

| 縮める所 | 1 step の見込み | 支障 |
| --- | --- | --- |
| 小さい演算 5 個をホストで計算する | 0.8〜1.1 ms | 全結合は GPU と丸めが変わり、bit 一致しない |
| 小さい演算を GPU に積んだまま続け、待ちをまとめる | 最大 0.9 ms ほど | bit は保てる見込み。値を後から埋めるノードを各演算へ広げる必要がある |
| step の間のホスト処理（約 1.5 ms） | 未測定 | 内訳を分けていない |

- 2 行目は、cb 1 個を待つ費用（約 0.23 ms。§52.3）を 4 回ぶん減らせるとした値。1 行目とは同じ待ちを減らすので足し合わせられない。
- どちらかを足しても 1 step は約 5.7〜6.0 ms、560 step で約 3.2〜3.4 秒。
- 2.5 秒は 1 step 約 4.5 ms に当たる。GPU 稼働が 3.7 ms（§52.3）あるので、ホスト処理と待ちを合わせて 0.8 ms にする必要があり、
  値をその場で返す今の公開 API のままでは届かない見込み。

## 54. 小さい演算の完了待ちをまとめる（#5035）

§53.4 の 2 行目を直した。公開 API は変えず、記録と再生も使わない。

- 条件: Apple M5（10 コア）・macOS 26.6.2・電源接続・低電力モードオフ。1 本ごとに 1 分 load average が 7 未満になるのを待ち、
  前後を交互に測った。
- 直す前は `1234e7e9b`（§53 の直した後と同じ実装）。利用側と同じ形のループ（T=135・batch 64・40 epoch・seed 42〜44）を使った。
- 値は診断値で、baseline にしない。

### 54.1 1 step の完了待ち

| 待ち | 直す前 | 直した後 |
| --- | --- | --- |
| 融合順伝播 3 本 | 1 | 1（下の 3 行と同じ組） |
| dropout | 1 | 0 |
| 全結合の順伝播（行列積） | 1 | 0 |
| 全結合の順伝播（bias の加算） | 1 | 0 |
| 全結合の逆伝播（入力・重みの勾配） | 2 | 1 |
| 融合逆伝播 3 本 | 1 | 1 |
| 計 | 7 | 3 |

回数は `wait_until_completed` の計数で確かめた（学習 1 回で 3,920 回から 1,680 回）。

### 54.2 学習全体（40 epoch・560 step・seed 42〜44）

| 装置 | 組 | 直す前（秒） | 直した後（秒） | 1 step の平均（ms） |
| --- | --- | --- | --- | --- |
| Metal（load 4.6〜5.7） | 12 | 3.72（3.68〜6.48） | 3.27（3.24〜3.74） | 6.63 → 5.84 |
| CPU（load 5.2〜7.0） | 6 | 3.02（2.96〜3.15） | 3.01（2.89〜3.16） | 5.38 → 5.37 |

- 値は中央値（最小〜最大）。1 step の平均は中央値を 560 で割った値で、step の間の処理を含む。
- Metal は 12 組すべてで短く、対の差の中央値は −0.46 秒。
- 全 step の loss・予測・学習後の重みのハッシュは、Metal・CPU の全組で前後が完全に一致した。
- CPU はこの経路に入らない。CPU の差は測定の揺れとみている。

### 54.3 残り（見込みは推定で、判定ではない）

| 縮める所 | 1 step の見込み | 支障 |
| --- | --- | --- |
| 全結合の逆伝播から融合逆伝播まで続けて積む（3 回 → 2 回） | 0.2 ms ほど | dropout と cat の逆伝播も GPU に載せ、疎・密の判定を読み戻しの後へ動かす必要がある |
| 推論（dropout なし）の `cat` → 全結合 | 未測定 | `cat` が GPU の buffer を持たないので、行列積の前に 1 回待つ |
| step の間のホスト処理 | 未測定 | 内訳を分けていない |

- 1 行目の見込みは、cb 1 個を待つ費用（約 0.23 ms。§52.3）を 1 回ぶんとした値。
- 損失はホストで計算して値を返すので、順伝播と逆伝播の間の待ちは、値をその場で返す今の公開 API のままでは残る。
