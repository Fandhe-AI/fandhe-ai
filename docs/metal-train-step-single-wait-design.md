# Metal で学習 1 step を完了待ち 1 回で流す（記録と再生）設計記録（承認済み・本実装中）

イシュー #5045。関連: #4700・#4701・#4702・#4962・#4973／#4974・#4985・#5003・#5024。基準は HEAD `5a505572d`（行番号はこの sha で取った）。**本書自体はコード・依存・CI・`docs/spec`・tolerance・baseline を変えない。** 2026-12-13 時点は未承認の下書きだった。2026-12-14 に §11 の各点を所有者が決めた（出典: #5190 本文の承認節。詳細は §11.1）。

> **状態（2026-12-14）: 段 2a は本実装へ進む（Phase 9・#5190。所有者判断）。** 2026-12-13 に見送ったが（M4 で GPU 稼働 9.17 ms が CPU 5.55 ms を超えたため。`docs/perf/train-c3-step-breakdown.md` §32・#5045 コメント 7663003380）、2026-12-14 に撤回した。試作の値（3.47 ms など）は参考値で、baseline でも目標でもない。採否は、本実装を同じ回に測った結果で所有者が決める（#5182・#5183）。以下は 0.17.2 を基準にした検討の記録で、融合 Op `conv1d_relu_masked_max` は考慮していない。§11 の 12-14 の決定（#14(b)・#15(b)）で本文の推奨が置き換わる箇所がある（§11.1）。

## 0. 結論（推奨）

- 仕組み: C3 バイト CNN の学習 1 step を、Metal で「コマンドバッファ（cb）1 個・完了待ち 1 回」にする。**Tape の意味（値はホスト・`Tape: Send`）を変えず、Tape の横に「再生計画」を置く**。最初の 1 step を今の eager で流し、その Tape のノード列（演算と形）から GPU の演算列を作り、2 step 目からはその列を encode して流す（CUDA Graphs・MLX の `mx.compile` と同じ発想。Metal には graph 相当の物がないため、毎 step 計画を encode し直す）。重み・Adam の m と v・中間値は計画が持つ GPU バッファに置き、今ホストで動く VJP と AdamW も GPU で動かす。
- 根拠（§2。#895 調査の試作実測・Mac mini（Apple M4））:
  - 1 step を 1 cb・待ち 1 回にすると、ホストの準備と encode は 1 step あたり 0.2〜0.7 ms に縮んだ。GPU 稼働が周期に占める割合は、先行投入する構成でほぼ 100%、先行投入しない GPU だけの構成で 90〜98%、conv db をホストで計算する構成で 81〜92%（dbhost 81〜86%・s2_cur_dbhost 88〜92%。§2.1）。
  - ただし**conv db を GPU の本番縮約に置いた構成では、段 2 だけでは速くならない**。0.17.2 のカーネルのまま 1 cb にまとめた試作は add 28.31・fill 26.77 ms で、0.17.2 の eager（add 28.01・fill 27.72 ms）と同じ周期だった。主な原因は conv の bias 勾配（以下 conv db）を GPU の soft-f64 縮約（本番の `gemm_bias_grad_reduce_f32`）に置いたこと。1 チャネルを 1 スレッドが受け持って 8,640 行を逐次に足すため 1 dispatch に 128 スレッドしかなく、遅延で律速する。eager は conv db をホストの f64 で計算するので、この問題は出ない。段 2a と同じく conv db だけをホストに置いた段 2 単独（段 1 なし。s2_cur_dbhost）は add 19.11・fill 17.86 ms で、0.17.2 の eager より約 9〜10 ms 速い（§2.1・§9.2 の注）。
  - **段 1（契約内のカーネル改善。別 issue）と段 2 を組み合わせ、conv db を 3 本 1 dispatch にまとめるかホストに置けば、M4 で add 約 10.4〜11.4 ms・fill 約 11.3〜12.0 ms**（0.17.2 の 2.3〜2.7 倍速）。これらの構成の勾配と更新後パラメータは試作のモード間で bit 一致し、CPU 参照との REQ-2 統一複合判定は全モードで fail 0。
  - **MLX との差は db を除いても 1.4〜1.5 倍残る**。MLX GPU（6.58 ms）に対し、db を 1 本化して先行投入した構成（db1_pipe）とホスト化した構成（dbhost）で 1.58〜1.72 倍、db を省いた上限でも 1.43〜1.52 倍。残りの候補は、dW の GEMM の simdgroup 化（契約内・推定 約 1 ms）、max とマスクの融合、embedding 逆伝播（試作で 1.43 ms）、結合順を変える dX・dW（契約の変更が要る。§11 の 9）。
- 推奨の進め方（§9）:
  1. 段 1 と段 2 はどちらも単独で効くので、どちらを先に入れてもよい。conv db をホストに置いた段 2 単独で add 19.11・fill 17.86 ms、そこへ段 1 を足すと add 10.39・fill 11.29 ms（同じ回の実測）。
  2. **段 2a**: 公開しない内部実装（診断入口・既定 OFF）。CE（cross entropy）と conv db（と conv bias の AdamW）をホストに残し、待ちは 1 step 2 回。eager の Metal 経路と **end-to-end で bit 一致**させ、機構を最も強い判定で固める。conv db は最後の待ちの直後にホストで eager と同じ f64 逐次和で計算する（§6.1）。
  3. **段 2b**: CE も GPU に置いて 1 回待ちにする。CE の GPU 版はホストの CE と bit 一致しない（§6）ため、loss と勾配は REQ-2 統一複合判定、更新後パラメータは観測とする（`docs/compat-gpu-fit-entry-decision.md` §13 決定 11 の型を新経路へ広げる。**所有者承認が要る**）。
  4. **公開入口の形は段 2a の実測後に決める**（§5）。記録（トレース）を利用者向け入口にすると区分 C に当たり spec 改定が要る見込みで、構造を受け取る入口にすると #4702 の案 D と同じ論点になる。
  5. 段 3（先行投入）は conv db を GPU（3 本 1 dispatch）に置くときだけ効く（add 10.88・fill 11.13 ms）。db をホストに置くと、次の step の順伝播が更新後の bias を要るため重ねにくい（§6.1）。
- 区分の判定（§5。**本書の読みで、確定は所有者**）: 記録と再生を内部の仕組みに留め、演算の並べ替え・融合の作り直し・コード生成をしないなら、区分 B の B-5（tape レベル構造キー）・B-6（Metal の同型延長。encode-only バッチングの延長）の延長と読める（`docs/autodiff-graph-optimization-scope-decision.md` §5）。一方、区分 C には「汎用 JIT／トレース再コンパイル」と「dynamic shape specialization・guard 再コンパイル」が並び、初回の記録・構造キーの照合・端数バッチの別計画はこれらに近い。試作のように計画が配置（`[C, B·T]`）を選び直すと、グラフの書き換えにも近づく（§4.1）。どちらに当たるかは §11 の 1・§11 の 14。B-3〜B-5 の数値契約は bit 同一（同 §6）で、これを満たすのは段 2a まで。B-6 は #1690・#1912 の REJECT で、着手条件は「新規の測定根拠」（`docs/graph-compile-scope-spec-proposal.md:45`）。今回の試作の実測がそれにあたるかは §11 の 2。
- 所有者が決める点は §11。

## 1. 位置づけ・境界

- 主題: C3（Embedding(257,64) → conv1d 64→128 の k=3/5/7 を 3 本並列・padding k//2 → relu → マスク〈add で `PAD_NEG` を足すか masked_fill〉→ 時間軸 max → concat 384 → dropout 0.3 → Linear 384→9 → cross entropy）。AdamW lr 1e-3・weight decay 1e-4。batch 64・T=135、エポック末の端数バッチ 53。
- 段 1（契約内のカーネル改善。§2.1 の表 D）は別 issue で、本書は扱わない。段 1 と段 2 は独立に入れられる。試作では、段 2 単独の効果は conv db をホストに置いたときに出た（add 28.31 → 19.11 ms）。conv db を GPU の本番縮約に置いた段 2 単独では出なかった（§2.2）。段 1 のうち「逆伝播で順伝播の col を使い回す」は、順伝播から逆伝播まで col をデバイスに持つ仕組みが要り、段 2 の常駐と組み合わせるのが自然である。
- **C2 の扱い**: `docs/perf/train-c3-step-breakdown.md:1112`（§24.7 の B 行）は「C2 は #4974 で見送り。再提案はしない」とする。本書は C2（完了待ちを cb ごとに残したまま VJP を GPU へ移す案）を再提案しない。本書の VJP の GPU 化は、1 回待ちを成り立たせる前提条件として含む。この区別を認めるかは §11 の 3 で所有者が決める。
- 見送りの理由の記録は、A・B・C が §24.7 と #5003 本文の「所有者判断（2026-12-09）」、C2 が #4974 のコメント（見込みが小さく推定、`BackendOps` 拡張・先読み・実機 A/B が要る）だけである。本書はそれ以上の理由を補わない。
- 実機ホスト名は書かず「Mac mini（Apple M4）」と表す。

## 2. 根拠

### 2.1 #895 調査の試作実測（Mac mini（Apple M4）・macOS 27.0.1・2026-12-10）

**試作の値**である。試作は C3 の 1 step を本番の encode-only 部品と試作カーネルで組んだもので、試作のコードは `5d1ca6d10`（系列の最新。`crates/backend-metal/src/proto_c3_stage2.rs`。ログのディレクトリごとに測ったコミットは `RULE.txt`）で、push もマージもしない。値は baseline にしない。表 F と MLX の値の生ログは `docs/perf/logs/metal-train-step-single-wait-5045/`（条件は同 `RULE.txt`）に置いた。試作の AdamW は bias 補正なし（`RULE.txt`）。表 A のうち fandhe 0.17.2 の Metal・CPU と MLX の CPU の値は、このログに含めていない。

表 A: 1 step（5 round の中央値・ms）

| 実装 | 装置 | 1 step |
| --- | --- | --- |
| MLX 0.32.2 | GPU | 6.58（`mx.compile` 付き 5.19。マスク方式の別はない） |
| MLX 0.32.2 | CPU | 20.12（同上） |
| fandhe 0.17.2 | Metal | add 28.01・fill 27.72 |
| fandhe 0.17.2 | CPU | add 27.68・fill 31.84 |

表 B: 0.17.2 Metal の内訳（Metal System Trace・6 run の中央値・ms）。cb は 1 step 16 個（add・fill とも。E の適用後）。

| 項目 | add | fill |
| --- | --- | --- |
| GPU 稼働 | 17.41 | 15.44 |
| ホスト処理 | 7.08 | 8.77 |
| 完了待ちのうち GPU が動いていない時間 | 4.36 | 4.71 |

- cb 1 個あたりの空きは約 0.27 ms。cb 別の GPU 時間: conv 逆伝播 3 本の和集合 8.68、conv 順伝播 0.89／1.44／1.99、融合 max 1 本あたり 0.94（add）・0.30（fill）、embedding 逆伝播（CSR）1.25、embedding 順伝播 0.29、linear・dropout ほか計 0.03。
- 逆伝播の CPU→GPU コピー 13 回・20.5 MB（1.38 ms）、GPU→CPU 8 回・7.2 MB（0.17 ms）。

表 C: 初期の試作の同期粒度（GPU の仕事を同じにして待ち方だけを変える。5 round の中央値・ms）

| 同期 | step | GPU | 完了待ち／step |
| --- | --- | --- | --- |
| 1 step で 1 回 | 21.40 | 19.78 | 1 |
| 同上 ＋ GPU 上の AdamW | 21.49 | 19.81 | 1 |
| 演算ごと | 24.34 | — | 14 |

- この試作の embedding 逆伝播は常駐学習チェーン用の部品（6.05 ms）で、実 step の CSR（1.25 ms）と違う。
- 前版はこの表から「段 2 だけで 8〜10 ms 短い」と推定していた（実 step のカーネル時間で補正した下限 add 約 19.1・fill 約 17.1 ms と、それに基づく見込み表）。表 F の実測で置き換えたので外した。

表 D: 段 1（契約内のカーネル改善。別 issue）の項目ごとの見込み

| 変更 | 見込み | 数値 |
| --- | --- | --- |
| conv 順伝播・dX の GEMM の simdgroup 化 | −3.7 ms | M4 で現行・CPU 参照と bit 一致 |
| im2col・col2im の添字を 32bit に | −1.6 ms | bit 一致 |
| broadcast add の添字を 32bit に（add のみ） | −2.0 ms | bit 一致 |

- 順伝播の 2 案を 1 step で比べると、案 A（統合 GEMM ＋ 32bit の im2col ＋ 逆伝播で col を使い回す）が案 B（im2col を作らない implicit GEMM）より 0.85〜0.88 ms 速かった。ただし試作は `[C, B·T]` 配置なので、段 1 単独（eager）で要る順伝播出力の並べ替えは含まない。

表 F: 段 2 の試作（1 step は 1 cb・待ち 1 回。5 round の中央値・warmup 10・計測 60 step・ms）

条件: VJP・CE・AdamW はすべて GPU で動かす（dbhost と s2_cur_dbhost の conv db と conv bias の AdamW を除く）。s2_cur_dbhost は別の回に s2_cur・dbhost と並べて測った（`stage2-cur-dbhost/`。その回の s2_cur・dbhost は下表の値と 0.02 ms 以内で一致）。モデル全体を `[C, B·T]` 配置で回す。

| モード | 中身 | add 周期（GPU 稼働） | fill 周期（GPU 稼働） | 勾配・更新後パラメータ |
| --- | --- | --- | --- | --- |
| s2_cur | 0.17.2 のカーネルのまま 1 cb にまとめたもの | 28.31（27.73） | 26.77（25.83） | strict と bit 一致 |
| s2_cur_dbhost | s2_cur の conv db だけを dbhost と同じ方法でホストに置く（conv bias の AdamW もホスト。ホストの db 0.91 ms・直列） | 19.11（17.61） | 17.86（15.73） | s2_cur・dbhost と bit 一致（10 step の事前確認 run） |
| s2_stage1_strict | 段 1 のカーネル（simdgroup の GEMM・32bit 添字・soft-f64 の col2im）を入れ、逆伝播で順伝播の col を使い回す | 15.06〜15.09（14.50） | 15.61（14.64） | 基準 |
| s2_stage1_strict_b | strict の順伝播を implicit GEMM（im2col を作らない）にしたもの | 15.94 | 16.50 | strict と bit 一致 |
| s2_stage1_strict_db1 | strict の conv db を 3 本 1 dispatch（384 スレッド）にまとめる | 11.44（10.87） | 11.97（11.01） | strict と bit 一致 |
| s2_stage1_strict_dbconc | conv db を 2 本目の command queue で並行させる | 11.76 | 12.32 | strict と bit 一致 |
| s2_stage1_strict_dbhost | 実 step と同じく conv db をホストの f64 で計算する（ホスト 0.94 ms・直列）。conv bias の AdamW もホスト | 10.39 | 11.29 | strict と bit 一致 |
| s2_stage1_strict_db1_pipe | db1 を深さ 2 で先行投入する | 10.88 | 11.13 | strict と bit 一致 |
| s2_stage1_strict_nodb | conv db を省いた上限（正しさは問わない） | 9.43 | 9.98 | — |
| s2_stage1（参考） | col2im を f32 にしたもの（契約外） | 14.53 | 15.07 | 別の値（REQ-2 は fail 0） |
| s2_stage1_pipe（参考） | s2_stage1 の先行投入版 | 13.97 | 14.23 | 同上 |

- bit 一致は add と fill の両方で、M4 で観測した結果である（構成から保証されるものではなく、別の機種・OS・shader コンパイラで同じとは限らない）。s2_cur と strict は勾配・更新後パラメータ・各 conv の dX まで bit 一致し、strict の soft-f64 col2im は本番と同値を出す。
- CPU 参照との verify（REQ-2 統一複合判定）は全モードで fail 0。db1・dbconc・dbhost・db1_pipe は strict との相互照合（xcheck）でも bit 一致。
- dbconc は db が他の仕事と重ならなかった。db1 の db の GPU 時間は 2.0 ms。
- 以前の見込みのうち段 2 単独の −8〜10 ms は、conv db を本番の GPU 縮約に置いた s2_cur では外れた（0.17.2 の eager から改善しなかった）。conv db をホストに置いた s2_cur_dbhost では eager より add −8.90・fill −9.86 ms で、見込みの範囲に入った。VJP の GPU 化の 0.5〜1 ms は分けて測っていない。
- ホストの準備と encode は 1 step あたり 0.2〜0.7 ms（add 0.24〜0.29・fill 0.56〜0.73 ms）。GPU 稼働が周期に占める割合（各 run の `gpu_busy_median_over_period_median` の中央値）は、先行投入する s2_stage1_pipe・db1_pipe でほぼ 100%、先行投入しない GPU だけの構成（s2_cur・strict・strict_b・stage1・nodb・db1）で 90〜98%、ホストで conv db を計算する dbhost で 81〜86%・s2_cur_dbhost で 88〜92%（ホストの db 0.91〜0.94 ms の間は GPU が空く）、dbconc で 76〜78%。

### 2.2 実測から読めること（差し引きのうち別計測どうしのものは推定）

- **待ちの回数だけの効果**: 14 回 → 1 回で 2.94 ms（表 C）。1 回あたり約 0.23 ms で、表 B の cb 1 個あたりの空き（約 0.27 ms）と同じ桁。
- **ホスト側の空きは消える**: 0.17.2 の「step − GPU 稼働」は add 28.01 − 17.41 = 10.6 ms（wall の step と trace の GPU 稼働という別計測の差し引き。trace の観測負荷〈§23.7 で +3.0〜3.8%〉を含む）。表 F ではホストの準備と encode は 1 step あたり 0.2〜0.7 ms に縮んだ（§2.1）。
- **conv db を GPU の本番縮約に置くと、段 2 単独では速くならない**: その代わり GPU の仕事が増えた（0.17.2 の trace 17.41 → s2_cur の 27.73 ms。これも別計測の比較）。主因は conv db。nodb との差から見た実コストは 5.63 ms（strict 15.06 − nodb 9.43）で、s2_cur では転置を含め 12 ms 前後かかっていた（cb を分けた内訳による目安）。§24.6 の候補 A は「待ち中の空き」だけで下限 5.1〜5.2 ms と見積もっていた（`docs/perf/train-c3-step-breakdown.md:1096`）。試作では空きがほぼ消えたが、GPU へ移した仕事が同じくらい増えて相殺された。conv db だけをホストに戻すと（s2_cur_dbhost）GPU 稼働は add 27.74 → 17.61 ms（同じ回の値）に減り、周期は add 19.11・fill 17.86 ms になった（§9.2 の概算 約 17 ms に近い）。
- **conv db の扱いで 1〜5 ms 変わる**（§6.1）: 3 本 1 dispatch にまとめると GPU 時間は約 2.0 ms で、bit 一致のまま 3.6 ms 縮む。2 本目の queue による並行は重ならず、db1 より 0.3 ms 遅い。ホストで計算すると GPU は nodb と同等になり、ホストに 0.94 ms が直列にかかる。
- **s2_cur → strict の差（add −13.25・fill −11.16 ms）は段 1 だけの効果ではない**: 段 1 のカーネルと col の使い回しに加え、conv db の費用の減少（転置込み 12 ms 前後の目安 → 5.63 ms）が入る。db を除いて比べると、s2_cur − 12 ≈ 16.3 ms と nodb 9.43 ms の差は約 6.9 ms で、表 D の和（7.3 ms。col の使い回しを除く）と同じ桁（推定。12 ms は cb を分けた別計測の目安）。項目ごとの分解はしていない。同じ回に測った s2_cur_dbhost と s2_stage1_strict_dbhost（db はどちらもホスト）の差は add 8.72・fill 6.57 ms（GPU 稼働 8.73・6.57 ms）で、これが db を除いた段 1 の効果（col の使い回しを含む・`[C, B·T]` 配置）の実測である。
- **MLX との比**: db1_pipe と dbhost は MLX GPU（6.58 ms）の 1.58〜1.72 倍、nodb でも 1.43〜1.52 倍。

### 2.3 見送った候補との違い（何が新しく分かったか）

| 候補 | 見送り時の見込み・理由（記録にある範囲） | 本書との違い |
| --- | --- | --- |
| A（常駐チェーンへ寄せる。§24.6） | 下限 5.1〜5.2／7.2〜7.4 ms。`Sequential` のノード拡張・並列分岐の表現・公開入口が要る（§24.7） | 1 回待ちでホスト側の空きはほぼ消えると実測で分かった（§2.2）。conv db を GPU の本番縮約に置いた段 2 単独では GPU の仕事が増えて相殺されたが、conv db をホストに置けば段 2 単独でも add 19.11・fill 17.86 ms に縮んだ。計画を `Sequential` の層列ではなく Tape の記録から作るため、並列分岐と `cat` をそのまま表せる |
| B（Tape の逆伝播を encode-only に） | `TapeNode.value`・勾配・全 VJP の型と `Tape: Send` に波及（§24.7） | Tape を変えない。デバイス値は計画が持ち、`TapeNode` に入らない（§4.2） |
| C（`addCompletedHandler`） | block FFI の `unsafe`・`block2` の直接依存（deps-policy の承認）が要る（§24.7） | 完了ハンドラを使わない。`waitUntilCompleted` 1 回で足りる（§8） |
| C2（#4973。VJP の GPU 融合） | 見込み add −0.2〜＋1.3・fill ＋0.7〜＋2.9 ms（step の −0.6〜＋8%。推定）。ホストが 1 個ごとに完了を待つため「置き換わるだけ」（`docs/autodiff-metal-vjp-gpu-fusion-decision.md` §6.2）。#4974 で見送り | 待ちを 1 回にした上で VJP を GPU に置く。VJP の GPU 化そのものの節約ではなく、1 回待ちの前提として要る |
| D1・D2・E | 採用・実装済み（#5016〜#5018・#5025。§26） | 段 2 は D の「読み戻しを遅らせる」を包含し、E の融合カーネルは encode-only 版として使い回す |

## 3. 現状のコードの事実（`5a505572d`）

- Tape の値はホスト。`TapeNode.value` は `OnceCell<Tensor<f32>>`（`crates/autodiff/src/tape.rs:2722`）、eager 演算は `push_eager` で値を持って積む（同 `:3605`）。勾配も `Vec<Option<Tensor<f32>>>`（`crates/autodiff/src/backward.rs:285`）。`Tape: Send` は静的に固定（`crates/autodiff/tests/fusion_backend_integration.rs:387-391`）。
- 1 step の cb の出どころと、cb を出さないホスト処理（transpose・reshape・contiguous、cat、CE の値と VJP、Add・Relu・Max／Amax／MaskedFill・Dropout・Concat の VJP、AdamW、`zero_row0`）は `docs/perf/logs/train-c3-breakdown-4701/cb-map-4985/CB_MAP.md:34-72`（§2・§2.1。行番号は `b918be41a` 基準）。CB_MAP は E の前の記録で fill は 22 個。E の後の 0.17.2 は add・fill とも 16 個。
- Metal の commit と待ち: `encode` は積むだけ（`crates/backend-metal/src/context.rs:494`）、`commit_open_batch` は commit して待たない（`:658`）、`synchronize` は全バッチを待つ（`:685`）、`synchronize_coalesced` は複数 cb の待ちを最後の 1 個に集約（`:699`）。1 バッチ 256 dispatch で自動 flush（`crates/backend-metal/src/batch_state.rs:32`）。完了ハンドラは使っていない。
- Metal の `upload_into` は書き込み前に `synchronize()` する（`crates/backend-metal/src/memory.rs:480`）。開いたバッチも commit 済みバッチもなければ待ちは生じない（CB_MAP §1 の 1）。
- `BackendOps` の常駐部品（encode-only・`_tracked`）は Metal に conv 順伝播・dW／db・dX、embedding 順伝播・逆伝播、CE 順伝播・逆伝播、gemm（`gemm_fp32_strict_into`・`gemm_resident_lhs`）、ReLU マスク、Adam／AdamW がある（`crates/tensor-core/src/backend_ops.rs` の各既定 `Unsupported` と `crates/backend-metal/src/ops.rs` のオーバーライド）。transpose・concat・時間軸 max の index つき順伝播と逆伝播・masked_fill の逆伝播・dropout の乗算の encode-only 版はない。`binary_elementwise_device` は Metal では呼び出しごとに待つ（`backend_ops.rs:4834`）。
- conv db は eager でもホストの f64 逐次和（(n, p) 昇順。`crates/autodiff/src/conv_backward_resident.rs:6`・`:212-219`）。常駐部品の db は「Metal の実機 bit 比較は未検証」（`backend_ops.rs:3585`）、tape の conv 常駐逆伝播も「実機 bit 一致は未検証」（`crates/backend-metal/src/ops.rs:5268`）。試作で本番の soft-f64 縮約を GPU で使うと 5.6 ms かかった（§6.1）。
- embedding 逆伝播の CSR は、ids から区間をホストで毎 step 組み立てる（`crates/backend-metal/src/embedding_backward_csr_model.rs:50`）。常駐部品（`embedding_backward_device_tracked`）は別カーネル。
- dropout のマスクはホストのグローバル RNG で作り（`crates/autodiff/src/grad.rs:4047-4048`）、`Op::Dropout` の payload に持つ（`crates/autodiff/src/var.rs:4584`）。
- AdamW: ホスト実装は f32・`f32::mul_add`、`beta^t` は f64 逐次積（`crates/autodiff/src/nn/optim/adamw.rs:286-341`）。Metal の `adam.metal` はこれを逐語再現し FP 縮約を禁止する設計（`crates/backend-metal/src/shaders/adam.metal:12-30`）。`AdamStepConfig` は補正係数をホストで前計算して渡す（`backend_ops.rs:88-121`）ので、補正の有無は GPU の時間に影響しない。`DeviceParamStore::next_adam_state` は bias 補正を常に掛け、補正なしの経路がない（`crates/autodiff/src/optim/device_store.rs:3194-3218`）。
- bias 補正: MLX と揃えた比較（#895）では補正を切る `AdamW::with_bias_correction(false)`（`adamw.rs:136`）を使う。C3 の example（`crates/facade/examples/c3_train_breakdown.rs:551-555`）は補正ありの既定（`adamw.rs:117`）のままである。計画は両方を構造キーで区別して扱う（§4.4・§11 の 13）。
- C3 の example（`c3_train_breakdown.rs:220-330`）は毎 step `Tape` を作り、`tape.var` で重みを積み、`grads.get` と `AdamW::step` でホストの `Tensor` を受け取る。
- 同じ example は毎 step の更新後に、計時の外で埋め込みの 0 行目（詰め物 id 0）を 0 に戻す（`zero_row0`。`c3_train_breakdown.rs:330`・`:348-353`）。embedding の VJP は `padding_idx` の行の勾配を +0 にする（`crates/autodiff/src/grad.rs:2743` の `Op::Embedding`〈`b0dc10640`〉。CPU は `accumulate_embedding_grad_rows`、Metal は `embedding_backward_csr_model.rs:154`、契約は `tensor-core/src/backend_ops.rs:1207`）。example は `embedding(&batch.ids, Some(0))` で呼ぶ（`c3_train_breakdown.rs:369`）ため、0 行目の勾配は 0 になる。0 行目は `init_params` で非 0 に初期化されるので、`zero_row0` の書き込みは Tape の外にある。2026-12-14 訂正: 旧版は「一般に 0 にならない」と読んでいたが誤り。

## 4. 設計

### 4.1 記録の単位

- **Tape のノード列から作る**（推奨）。eager の 1 step を流した後の Tape は、順伝播の演算（`Op`）・形・葉の役割をすべて持つ。逆伝播はノードごとの VJP で決まり、AdamW は別に足す。計画はこれを「演算 1 個 → GPU の部品 1〜数個」に 1 対 1 で下ろしたもので、演算の並べ替え・定数畳み込み・コード生成はしない。
- バックエンドの呼び出しを記録する案は採らない。ホストで動く演算（CB_MAP §2.1）はバックエンドを呼ばないため記録に残らない。
- 葉は「重み」「毎 step の入力」「定数」に分ける。毎 step の入力は葉の値（add のマスク）と演算の payload（ids・targets・fill の bool マスク・dropout のマスク）。
- **配置**: 試作はモデル全体を `[C, B·T]` 配置で回した（表 F の値はこの配置）。Tape の配置（`[B, C, T]` 等）のまま 1 対 1 に下ろすと conv の前後の並べ替えが演算として残り、その費用は測っていない。計画が配置を選び直すのは演算の並べ替えではないが、グラフの書き換えに近づく。どちらにするかは §11 の 14。

### 4.2 置き場所と Tape との関係

| 層 | 置くもの | 公開 |
| --- | --- | --- |
| autodiff | 計画の組み立て（Tape のノード列を読むだけ）・再生のループ・常駐状態（重み・m・v・中間値） | しない（`pub(crate)`、測定用は `#[doc(hidden)]` の診断入口） |
| tensor-core | `BackendOps` の encode-only 部品の追加（既定 `Unsupported`・追加のみ） | 内部 trait（`docs/compat-api-scope.md` §0） |
| backend-metal | 新カーネルと encode-only 版 | 内部 |
| facade | 入口（§5 で決める） | 段 2a では足さない |

- 再生のループは常駐学習チェーン（`crates/autodiff/src/optim/device_store/train_chain.rs`）と同じく `BackendOps` の trait メソッドだけを呼び、バックエンドに依存しない。
- Tape は記録の 1 step で使うだけで、再生は `TapeNode` を作らない。デバイス値は計画が持つため `Tape: Send` は変わらない。これは `docs/compat-resident-train-step-decision.md` §3 の案 B（Tape のデバイス値化）の不採用理由 1〜4 に次のように当たる。
  1. `TapeNode.value` の型: 変えない。
  2. 勾配の型: 変えない（再生の勾配は計画のバッファにあり、`Gradients` を作らない）。
  3. `Tape: Send`: 変えない。計画は `DeviceBuffer` を持つため `!Send`（`DeviceParamStore` と同じ。`unsafe impl Send` を足さない）。
  4. 毎 step 作り直す動的グラフ: 再生は記録した計画を使い回すため、構造キー（§4.4）で同じ形の step を束ねられる。
- 同 §6 の「トレース・グラフ書き換え・`compile` 入口ではない」という REQ-12 整合の基準には、**内部に留める限り**当たらない。入口を利用者に見せると当たりうる（§5）。

### 4.3 再生の 1 step

1. ホスト: バッチ（ids・マスク・targets）と dropout のマスク（グローバル RNG。eager と同じ順に消費）を作り、embedding 逆伝播の CSR 区間を組む。
2. 入力を計画の持つバッファへ書く。前の step の待ちが済んでいて実行中の cb がないため、`upload_into` の `synchronize()` は待ちを生まない（§3）。
3. 計画の全演算を encode する（順伝播 → 逆伝播 → AdamW）。スカラー（lr・weight decay・補正係数）は encode 時の引数で渡すため、変わっても記録し直さない。試作ではホストの準備と encode が合わせて 0.2〜0.7 ms で、1 step の encode 呼び出しは 45 回（試作のログ。256 の自動 flush にはかからない）。
4. commit して待つ（段 2b は 1 回、段 2a は CE の前後で 2 回。`synchronize_coalesced` で、256 dispatch を超えて cb が分かれても待ちの回数は増えない）。失敗トークンを検査し、loss をバッファから読む（同じ待ちの後なので追加の待ちはない）。
5. 段 2a のホスト処理: 最後の待ちの後に conv db（eager と同じ f64 逐次和）と conv bias の AdamW をホストで行い、更新後の bias を次の step の前に書く（§6.1）。

### 4.4 再生の前提条件・構造キー・無効化

- 構造キー: 演算列・各演算の形と属性（kernel 幅・padding・`p`・`dim` など）・葉の役割と形・optimizer の種類と固定ハイパーパラメータ（β1・β2・eps・bias 補正の有無）・デバイスの世代。lr と weight decay はキーに入れない。
- **端数バッチ（53）**: 形が変わるので別の計画にする（推奨。計画の上限件数を持ち、超えたら eager）。eager に戻す案は、重み・m・v がデバイスにあるため、ホストへの読み戻しと AdamW の状態の受け渡しが要る。どちらにするかは §11 の 7。
- 無効化（記録し直すか eager に戻る）: 構造キーの不一致、hook・checkpoint・カスタム関数・計画が対応しない演算を含む Tape、デバイスの再初期化。計画の組み立てが失敗したら何も書かずに eager を続ける（部分的に再生しない。A08）。
- **トレースの危険**: 再生する step では利用者のコードが走らない。データに依存する分岐は再生に反映されない（`mx.compile`・`torch.jit.trace` と同じ性質）。Tape の外で利用者が重みを書き換える処理も記録に残らない。C3 の `zero_row0`（§3）がその例で、Tape の外の書き込みは記録に残らないため、計画に明示の演算として持つ必要がある（Phase 9 では #5175 の `post_update_zero_rows` を cb2 の最後に置く）。入口の形がこれを利用者に見せるかどうかが §5 の論点になる。
- dropout: マスクはホストで作って送るため、乱数の決定性は eager と同じに保てる（`docs/rng-global-contract-design.md` §8 の消費回数契約〈`dropout(shape)` は `rand(shape)` と同じ消費列〉を変えない）。条件は、記録した step と同じ順にグローバル RNG を消費すること。GPU 側で乱数を作る案はこの契約を変えるため採らない。

### 4.5 最初の 1 step の突き合わせ

- 記録の step は eager で流し（eager が正）、同じ入力・同じ重みで計画を 1 回「影で」流して（更新はかけない）loss と勾配を突き合わせる。外れたら計画を捨てて eager を続け、診断を残す。
- 記録の step の AdamW は、計画側の AdamW で eager の勾配から行う（m・v の置き場所を最初から 1 か所にするため。ホストの `AdamW` と bit 一致する前提は §6）。
- 判定は段 2a が bit 一致、段 2b が loss と勾配の REQ-2（§6）。

## 5. 公開 API と spec の境界

| 案 | 内容 | 区分・整合 | 欠点 |
| --- | --- | --- | --- |
| P0（推奨・当面） | 公開しない。autodiff 内部と `#[doc(hidden)]` の診断入口だけ。C3 の example から測る | 区分 B の延長と読める（確定は §11 の 1）。公開面は増えない | 利用者（fandhe-edge-model）は使えない |
| P1 | 記録入口（利用者が順伝播のクロージャ・重み・optimizer 設定を渡し、初回に記録、以後再生。`mx.compile` 型） | トレースを利用者向け入口にするもので区分 C（`docs/autodiff-graph-optimization-scope-decision.md` §5「汎用 JIT／トレース再コンパイル」「`torch.compile(model)` 相当の入口」）に当たる見込み。REQ-9 対象外・REQ-12 に触れ spec 改定が要る（`docs/graph-compile-scope-spec-proposal.md` §4。同 §7 は未承認） | §4.4 のトレースの危険を利用者に負わせる |
| P2 | 構造を受け取る入口（並列分岐・concat・conv1d・時間軸の masked max を持つ常駐対応のコンテナ。計画は内部で記録して作る） | #4702 の案 D（`docs/facade-resident-nonsequential-decision.md:38`）と同じ論点。#3249 の P5 と同じく「学習の手続き API」なら REQ-12 と整合しうる | 公開面が最大。REQ-9（薄いラッパー）との整合が重い |
| P3 | 既存の `Tape`／`Var` のまま透過的に再生する opt-in（composition root の setter） | — | 成り立たない。`grads.get`・`AdamW::step` がホストの `Tensor` を返す契約のため、値をホストへ戻さずに済ませるには Tape のデバイス値化（#3249 の案 B）が要る |

- **#4350 の決定**（`docs/facade-handson-usability-decision.md:107`。facade に `register_resident_leaves`・`snapshot_resident_leaves`・`linear_forward` の入口を足さない）: P0〜P2 はどれも store の低位操作を facade に出さないため、字面では覆さない。
- **`docs/compat-api-scope.md` §0**: P0 は内部クレートの診断入口で、サポート対象外のまま。P1・P2 は §5 の範囲拡張の手続き（所有者承認、P1 は spec 改定）を経る。
- **#4702 の案 A〜D**（同 doc §3・§5）: P0 は `DeviceParamStore` を公開面で作らず、計画の中に閉じた常駐のため、案 A（作らない）の結論には字面では触れない。ただし実質は「`Sequential` 以外のモデルの常駐学習」で #4702 の主題と同じである。同 §5 の再判断条件は「重み往復＋ホスト更新が step の一定割合（10% 前後）」で、今回の根拠はそれではない（逆伝播の CPU→GPU コピーは全部で 1.38 ms〈step の約 5%〉で、重みはその一部。葉の登録・勾配の取得・ホスト AdamW の区間は `train-c3-step-breakdown.md:13` で 0.1% 未満〈T=256・0.16.0 時点〉）。**今回の根拠は同期の回数とカーネル改善の組み合わせという別の根拠**であり、公開に進むときは案 C・D と一緒に所有者が判断する（§11 の 6）。

## 6. GPU 化が要るホスト処理と数値の契約

「eager」は今の Metal の Tape 経路（ホストと GPU の混在）。判定の比較先は同一デバイスの Tape 参照（`docs/compat-gpu-fit-entry-decision.md` §10 の先例）。

| 処理 | eager での場所 | 再生での部品 | eager との契約 |
| --- | --- | --- | --- |
| embedding 順伝播 | GPU（gather・待ちあり） | 既存の常駐部品 | bit（コピー） |
| transpose(1,2)・contiguous | ホスト | 新規（コピー）。配置を選び直すなら不要（§4.1） | bit |
| conv1d 順伝播 ×3 | GPU（常駐 forward） | 既存（`conv2d_forward_device_tracked`。eager と同じ実装）。段 1 で simdgroup の GEMM・32bit 添字 | bit |
| relu＋マスク＋時間軸 max（add）／relu＋masked_fill＋amax（fill） | GPU（融合・待ちあり） | 既存の融合カーネルの encode-only 版（逆伝播用に先勝ちの index か入力を保持） | bit |
| cat（順伝播） | ホスト | max の出力を列の区間へ直接書く | bit |
| dropout の乗算 | GPU（待ちあり） | 新規 encode-only。マスクはホストから | bit |
| linear の gemm・bias 加算 | GPU（別々の 2 cb） | 既存の gemm と、broadcast 加算の encode-only 版（新規。`binary_elementwise_device` は呼び出しごとに待つため）を別々に積む（epilogue の融合は FMA 契約の確認まで使わない。§24.7 の G） | bit |
| CE 順伝播・VJP | ホスト（f32 の `exp`・`ln`・逐次加算） | 段 2a はホスト（2 回目の待ち）、段 2b は既存の常駐部品 | 段 2a は bit。段 2b は **bit 一致しない**（Metal の CE × AdamW は 12 構成すべて bit 不一致、5 構成は更新後パラメータが REQ-2 も外れた。`docs/compat-gpu-fit-entry-decision.md:570`） |
| linear の dX・dW | GPU | 既存（MSE × AdamW の常駐チェーンは Tape 参照と 12 構成で bit 一致。同 `:569`） | bit（eager と同じ部品かは要確認） |
| linear の db（[64,9] → [9]） | ホスト f64 逐次和 | 既存の soft-f64 縮約（`gemm_bias_grad_reduce_f32`） | bit（`docs/metal-grad-reduction-parity-judgment-decision.md` §2） |
| dropout・cat の VJP | ホスト | 乗算（新規）・列の区間を読む | bit |
| max（先勝ち）・amax（`g/k`）の VJP | ホスト | 新規 | max は bit（選択）。amax は f32 除算 1 回で bit の見込み・未実測（`docs/autodiff-metal-vjp-gpu-fusion-decision.md` §5） |
| マスク加算・masked_fill の VJP | ホスト | 素通し・選択 | bit |
| relu の VJP | ホスト | 既存の ReLU マスク（rank 2 の view。`[B,C,T]` を渡せるかは要確認） | bit（選択） |
| conv の dW・dX ×3 | GPU（常駐 backward） | 既存の常駐部品。段 1 で dX の GEMM の simdgroup 化・col2im の 32bit 添字（soft-f64 のまま）・順伝播の col の使い回し | bit（試作で s2_cur と strict の dX が bit 一致。eager との実機 bit 比較は未検証） |
| conv の db ×3 | ホスト f64 逐次和（(n, p) 昇順） | **段 2a はホストに残す**（§6.1）。代替は 3 本 1 dispatch の soft-f64（新規） | bit（どちらも同じ順の逐次和。M4 の試作で strict・db1・dbhost が bit 一致を観測。構成から保証されるものではない） |
| 3 本の dX の合流 | ホスト f32 加算 | 加算の encode-only 版（新規。eager の加算順を写す。§25 の D1 が保った順） | bit |
| transpose の VJP | ホスト | コピー（配置を選び直すなら不要） | bit |
| embedding 逆伝播 | GPU（CSR・待ちあり） | CSR の encode-only 版（新規。常駐部品は 6.05 ms で遅い） | bit（同じカーネル） |
| AdamW ×9 | ホスト | 既存の Adam 部品（補正なしは `step_size = lr`・`bias_correction2_sqrt = 1.0` で表せる）。段 2a の conv bias 3 本はホスト | bit（`adam.metal` の設計と MSE × AdamW の実測。補正なしの経路は新規） |
| `zero_row0`（example の処理。0.17.2 の step の計時の外） | ホスト | 新規（0 行目の 64 要素を 0 で埋める）。Tape の外の書き込みを eager と同じにするため後処理として持つ（Phase 9 では #5175 の `post_update_zero_rows`。§3） | bit（0 の代入） |

- 契約の結論: CE 以外はすべて eager と bit 一致を狙える。CE の勾配は下流すべてに流れるため、段 2b では end-to-end の bit 一致は成り立たない。段 2b の判定は「loss と勾配が REQ-2、更新後パラメータは観測」とする案で、これは決定 11（`docs/compat-gpu-fit-entry-decision.md:388`。CE × Adam／AdamW の常駐チェーンだけの例外）を新経路へ広げるものなので**所有者承認が要る**（§11 の 8）。
- CPU 経路との比較は今と同じ REQ-2 統一複合判定（バックエンド間）。tolerance 定数・baseline は足さず変えない。
- 結合順: どの演算も eager と同じカーネル・同じ順を使い、結合順を変えない。変える案（split-K・結合順を変える dX・dW など）は baseline 方式の適用条件（`.claude/rules/coding-rust.md`）に当たるため本書では採らず、必要になったら所有者へ戻す（§11 の 9）。3 本 1 dispatch の db は 1 チャネルの逐次和の順を変えないので、これには当たらない。
- 段 2a と段 2b の両方で、新カーネルは手動の境界検査（REQ-8）を持ち、ホストの逐語モデルを Linux の CI でテストする。

### 6.1 conv db の置き場所

本番の soft-f64 縮約（`gemm_bias_grad_reduce_f32`）をそのまま使うと、1 チャネル 1 スレッドで 8,640 行を逐次に足すため 1 dispatch に 128 スレッドしかなく、5.6 ms かかる（表 F の strict − nodb）。

| 案 | 試作のモード | 周期 add／fill（ms） | 契約 | 利点 | 欠点 |
| --- | --- | --- | --- | --- | --- |
| G0: 本番の縮約をそのまま GPU | strict | 15.06／15.61 | bit | 新規カーネルなし | 遅延で律速し 5.6 ms |
| G1: 3 本 1 dispatch（384 スレッド） | db1 | 11.44／11.97（db の GPU 時間 約 2.0 ms） | bit（strict と一致） | 先行投入で重ねられる（db1_pipe 10.88／11.13） | 新カーネル（soft-f64 の逐語モデル・監査が要る） |
| G2: 2 本目の command queue で並行 | dbconc | 11.76／12.32 | bit | — | 重ならず、db1 より 0.3 ms 遅い。queue 間の同期が増える |
| H: ホストの f64（eager と同じ） | dbhost | 10.39／11.29（ホスト 0.94 ms・直列） | bit（eager と同じ実装・同じ順） | 新カーネルなし。GPU は nodb と同等 | 次の step の順伝播が更新後の bias を要るため、ホストの db と bias の AdamW を次の step の GPU 実行と重ねにくい。先行投入の効果が出ない |
| 参考: 省いた上限 | nodb | 9.43／9.98 | — | — | 正しくない |

- **推奨: 段 2a は H**。最後の待ちの直後にホストで db を計算し、conv bias の AdamW もホストで行う（m・v もホスト。式はホストの `AdamW` と同じ）。eager と同じ契約で bit 一致し、新しいカーネルが要らない。
- G1 は代替。段 3 の先行投入を採るときに切り替える。add では H（10.39）が db1_pipe（10.88）より速く、fill では db1_pipe（11.13）が H（11.29）より速い。
- G0・G2 は採らない。

## 7. 重みと Adam 状態の常駐

- 重み・m・v・中間値は計画（または計画が共有する常駐状態）が持つ。端数バッチの計画とは常駐状態を共有する。段 2a では conv bias 3 本とその m・v はホストに置く（§6.1）。
- `DeviceParamStore` は公開面に型ごと再エクスポートされている（`crates/facade/src/lib.rs:268`）。autodiff 側で `pub fn` を足すと facade の公開面になる（`docs/compat-resident-train-step-decision.md` §4「配置」）ため、`DeviceParamStore` には手を入れず、内部の新しい型に持たせる。AdamW の部品と失敗トークン・poison の考え方は再利用する。
- bias 補正なしの AdamW は `DeviceParamStore::next_adam_state` にない（§3）。内部の新しい型で、ホストの `AdamW` と同じ式（`adamw.rs:289-295`）で補正係数を出す。
- 利用者がホストの重みを要るとき（保存・評価）は読み戻しの口を用意する（1 回の待ち）。
- メモリ: 中間値を step をまたいで持つ。im2col の列行列を逆伝播で使い回す（段 1）なら、`[64, 64·k, 135]` の f32 とみなした概算で k=3・5・7 の合計約 33 MB（6.6＋11.1＋15.5 MB）。

## 8. unsafe・FFI・Send

- 完了ハンドラ（`addCompletedHandler`）・block FFI・`block2` の直接依存は使わない。待ちは既存の `waitUntilCompleted`（`synchronize_coalesced`）1 回で足りる。
- 新カーネルの起動は、既存の安全ヘルパ（`crates/backend-metal/src/encoder_args.rs:30`・`:47`。CSR の起動が新規 `unsafe` なしで使っている。`embedding_backward_csr.rs:7`）で書ける見込み。足りない場合に増えるのは既存と同型の FFI 境界（`setBuffer_offset_atIndex`・`setBytes_length_atIndex`。例 `crates/backend-metal/src/adam.rs:276`・`:291`）だけとし、security-auditor の監査を受ける。
- `Send`: 計画と常駐状態は `!Send`。`unsafe impl Send` を足さない。`MetalContext` の `Batch` の既存の `unsafe impl Send`（`context.rs:100`）は変えない。
- G2（2 本目の command queue）は採らないので、queue をまたぐ同期は要らない。
- 依存の追加はない。

## 9. 段階的な導入

### 9.1 当初案の段割り（常駐と 1 回待ち → VJP の GPU 化 → 先行投入）の成立条件

- 逆伝播では、ホストの VJP が GPU の演算の間に挟まる（CB_MAP §2 の順: CE の VJP〈ホスト〉→ linear の dX・dW〈GPU〉→ dropout・cat・max・relu の VJP〈ホスト〉→ conv 逆伝播〈GPU〉→ 3 本の合流・transpose〈ホスト〉→ embedding 逆伝播〈GPU〉→ AdamW）。順伝播にも transpose と cat のホスト処理がある。
- そのため「VJP がホストに残る段で 1 回待ち」は成り立たない。ホスト処理の前後で読み戻しと待ちが要り、待ちの回数はホスト区間の数で決まる（数えていない）。
- この段割りを使うなら、最初の段は「常駐だけ（待ちは減らない）」になる。本書は 9.2 の段割りを推奨し、どちらにするかは §11 の 10 で所有者が決める。

### 9.2 推奨の段割り（数値契約で切る）

実測は表 F（段 1 込み・`[C, B·T]` 配置・M4・ms）。

| 段 | 内容 | 待ち／step | eager との判定 | 実測・見込み | 検証 |
| --- | --- | --- | --- | --- | --- |
| 1 | 契約内のカーネル改善（別 issue） | — | bit | 段 1 単独（eager）は測っていない（順伝播出力の並べ替えが要る） | 別 issue |
| 2a | 記録・計画・常駐・CE と conv db 以外の GPU 化・conv bias 以外の AdamW を GPU。非公開・診断入口・既定 OFF | 2 | end-to-end bit 一致 | 未実測。dbhost（add 10.39・fill 11.29）に待ち 1 回分（0.21〜0.38 ms。`train-c3-step-breakdown.md:1086`）とホストの CE（未計測）を足したもの（推定） | 演算ごとの bit 一致テスト・影の再生の突き合わせ・Mac mini の 5 round |
| 2b | CE も GPU へ | 1 | loss と勾配は REQ-2、パラメータは観測（承認要） | dbhost の実測 add 10.39・fill 11.29 | 同上（判定だけ切り替える） |
| 2b′ | 2b で conv db を GPU の 3 本 1 dispatch に（代替） | 1 | 同上（db 自体は bit） | db1 の実測 add 11.44・fill 11.97 | 同上 ＋ 新カーネルの逐語モデル |
| 2c | 公開入口（P1 か P2） | — | — | — | `api_surface.rs` の正ガード・doctest |
| 3 | 先行投入（深さ 2。conv db は 2b′ が前提） | 1（1 step 遅れ） | 2b と同じ | db1_pipe の実測 add 10.88・fill 11.13 | 同上 |

- 段 2 だけ（段 1 なし）は、conv db を本番の GPU 縮約に置くと s2_cur の add 28.31・fill 26.77 ms で、0.17.2 の eager と変わらない。conv db をホストに置くと（s2_cur_dbhost。段 2a と同じ置き方）add 19.11・fill 17.86 ms で、eager より約 9〜10 ms 速い（事前の概算は約 17 ms）。段 1 を足した dbhost との差（add 8.72・fill 6.57 ms）が段 1 の効果で、段 1 と段 2 はどちらを先に入れても効く。
- 段 3 の要点: step i を commit したまま、ホストが step i+1 の入力を作り encode して commit し、その後で step i を待つ。
  - 入力の書き込み: `upload_into` は書き込み前に全バッチを待つ（`memory.rs:480`）ため使えない。入力は step ごとに新しいバッファ（プールから。D2 と同じく待たない見込み。`train-c3-step-breakdown.md` §25）か、実行中でないことを確かめた二重化バッファへ書く。
  - 待ち: `synchronize` は commit 済みの全バッチを待つため、「指定した cb までを待つ」内部 API が要る（既存の `waitUntilCompleted` の呼び方の変更で、新しい種類の `unsafe` は要らない見込み）。
  - loss の読み出しが 1 step 遅れる。公開入口ではハンドル（#3249 の `ResidentLoss` と同型）で表す。
  - conv db をホストに置く（H）と、次の step の順伝播が更新後の bias を待つので重ならない（§6.1）。
- 段 1 は別 issue で入れる。段 2 の効果は、conv db を GPU の本番縮約に置くと出ず、ホストに置くと段 2 単独でも出た（上の注・§2.2）。段 1 と段 2 はどちらを先に入れても効く。

## 10. 検証方法

- 試作実測（表 F）は参考にし、目標・baseline にはしない（§11.1）。実装後は同じ手順（5 round・warmup 10・計測 60 step）で測り直す。
- テスト:
  - 新カーネルごとに、ホストの逐語モデルと CPU 参照の bit 一致（Linux の CI）、Metal 実機での bit 一致（`#[ignore]`）。soft-f64 のカーネル（G1 の db・col2im）は既存の逐語モデル（`crates/backend-metal/src/soft_f64.rs`）の型にそろえる。
  - CPU バックエンドにも同じ部品を実装し、記録と再生を CI で eager と突き合わせる（#3253 の前例。§11 の 11）。縮小版 C3 の end-to-end は `crates/backend-cpu/tests/replay_c3_cpu.rs`（#5177）。
  - 計画の組み立ての fail-closed（未対応の演算・hook・形の不一致で何も書かずに eager）、端数バッチの計画の切り替え、失敗トークンと poison の境界。
  - Metal 実機: C3 の数 step で、段 2a は loss・全勾配・更新後パラメータの bit 一致、段 2b は loss と勾配の REQ-2 とパラメータの観測。待ちの回数（診断カウンタ）が 2a で 2、2b で 1。
- 計測: Mac mini（Apple M4）で 5 round・warmup 10・計測 60 step・round の中央値。add と fill を ABBA。判定規則と閾値は計測前に `PROCEDURE.txt` へ固定する。ps ゲート、loss の初回一致、all_finite・pad_row_zero を hard 条件にする（`train-c3-step-breakdown.md` §26 と同じ型）。Metal System Trace で cb の数と GPU 稼働も取る。

## 11. 所有者が決める点

| # | 点 | 選択肢 | 推奨と理由 | 確認がないときの扱い |
| --- | --- | --- | --- | --- |
| 1 | 内部に留めた記録と再生の区分 | (a) 区分 B（B-5・B-6）の延長 (b) 区分 C（トレース再コンパイル・guard 再コンパイル）に当たる | (a)。演算の並べ替え・融合の作り直し・コード生成をせず、利用者向けの入口も作らない。ただし初回の記録・構造キーの照合・形ごとの別計画は区分 C の列挙に近く、本書だけでは確定できない | (b) とみなし実装しない |
| 2 | 試作の実測が B-6 の着手条件「新規の測定根拠」（#1690・#1912 REJECT の後）にあたるか | (a) あたる (b) あたらない（段 2a の実装をリポジトリ内で測って記録してから判断） | (b)。試作のコードはリポジトリ外（push もマージもしない）で、値は baseline にしないため、同じ手順の実測を記録に残してから判断するのが安全 | (b) |
| 3 | VJP の GPU 化を含む段 2 に着手するか（§24.7 の「C2 は再提案しない」との関係） | (a) 段 1 と組み合わせて段 2a に着手 (b) 段 1 の結果を見てから (c) 見送る | (a)。段 1＋段 2 で add 28.01 → 10.4〜11.4 ms（試作実測）。段 2a と同じく conv db をホストに置けば段 2 単独でも add 19.11・fill 17.86 ms（試作実測）で、段 1 の完了を待たずに着手できる。VJP の GPU 化は 1 回待ちの前提で、C2 の再提案ではない | 着手しない |
| 4 | 記録の単位 | (a) Tape のノード列から下ろす (b) バックエンド呼び出しを記録 | (a)。ホストで動く演算は (b) では記録できない | (a) で設計を進めるが実装しない |
| 5 | 置き場所 | (a) autodiff 内部・tensor-core の追加のみ・backend-metal (b) backend-metal に閉じる | (a)。Tape の知識は autodiff にあり、ループを常駐チェーンと同じくバックエンド非依存にできる | 同上 |
| 6 | 公開入口 | P0／P1／P2（P3 は不成立）。§5 | 当面 P0。段 2a の実測後に P1（spec 改定）か P2（#4702 の案 D と一緒に判断）を選ぶ | P0 のまま |
| 7 | 端数バッチ（53） | (a) 形ごとの計画（上限件数つき） (b) eager に戻す | (a)。(b) は重み・m・v の読み戻しと状態の受け渡しが要る | (a) |
| 8 | CE を GPU に置く段 2b の判定 | (a) loss と勾配は REQ-2・パラメータは観測（決定 11 の型を広げる） (b) CE をホストに残し 2 回待ちで止める | (a)。CE の GPU 版が bit 一致しないことは実測済みで、差は待ち 1 回分（約 0.3 ms）。ただし判定が緩む範囲が広がり、区分 B（B-3〜B-5）の bit 同一契約からも外れるため承認が要る | (b)（段 2a で止める） |
| 9 | 結合順を変える高速化（結合順を変える dX・dW・split-K 等）が要ったとき | (a) 所有者へ戻す (b) baseline 方式で入れる | (a)。本書は結合順を変えない設計。MLX との残りの差（§0）を詰める候補の 1 つだが、契約の変更が要る | (a) |
| 10 | 段割り | 9.1（当初案）／9.2（数値契約で切る） | 9.2。9.1 の最初の段では待ちが減らない | 9.2 |
| 11 | CPU バックエンドにも部品を実装して CI で検証するか | する／しない | する。記録と再生の突き合わせを CI で回せる | する |
| 12 | 対象バックエンド | Metal のみ／CUDA も | Metal のみ。CUDA は step capture の経路（`docs/backend-cuda-graph-step-capture-design.md` §8）が別にある | Metal のみ |
| 13 | AdamW の bias 補正 | 補正なし／あり／両方 | 両方を構造キーで区別する。MLX と揃えた比較（#895）は `with_bias_correction(false)`、C3 の example は補正ありの既定。補正係数はホストで前計算して `AdamStepConfig` に渡すので GPU の時間には影響しない | 両方 |
| 14 | 計画の中の配置 | (a) Tape の配置のまま下ろし、並べ替えを演算として残す (b) 計画が `[C, B·T]` 配置を選ぶ（試作と同じ） | (b) を候補にし、段 2a の bit 一致試験で eager と一致するかを先に確かめる。表 F の値は (b) の配置で、(a) の並べ替えの費用は測っていない。(b) はグラフの書き換えに近づくため #1 と一緒に判断する | (a) |
| 15 | conv db の置き場所 | (a) ホスト（H） (b) GPU の 3 本 1 dispatch（G1） | 段 2a は (a)。eager と同じ契約・新カーネルなし・add で最速（10.39 ms）。段 3 を採るときは (b) に切り替える | (a) |

#3 は (c) 見送る（所有者判断・2026-12-13。記録: <https://github.com/Fandhe-AI/fandhe-ai/issues/5045#issuecomment-7663003380>）。これにより、ほかの点は決めずに終える。（履歴。2026-12-14 に撤回した。次節）

### 11.1 所有者の決定（2026-12-14）

出典: #5190 本文の承認節（2026-12-14）。撤回の理由は記録にない。

| # | 決定 |
| --- | --- |
| 1 | (a) 区分 B の延長 |
| 2 | (b) 段 2a をリポジトリ内で測って記録してから判断 |
| 3 | 着手。2026-12-13 の (c) 見送りを撤回する |
| 4 | (a) |
| 5 | (a) |
| 6 | P0 |
| 7 | (a) |
| 8 | (b) CE はホストに残し、2 回待ちの段 2a で止める |
| 9 | (a) |
| 10 | §9.2 |
| 11 | する |
| 12 | Metal のみ |
| 13 | 補正あり・なしの両方 |
| 14 | (b) |
| 15 | (b) に変更 |

- **#14(b)**: 確認がないときの扱い（表では (a)）と違う選択である。#5186 で、下ろし方 B を採るときに `[C, B·T]` の中間値を作らない読みとして適用される（#5186 本文の範囲だけ）。
- **#15**: 表の (b)（G1 = 新しい 3 本 1 dispatch カーネル）とは意味が違う。承認の内容は次の 2 点である。
  - conv db は GPU に置き、eager と同じ soft-f64 カーネルを使う。
  - conv bias も grouped AdamW（`adam_step_device_grouped_tracked`）に含める。
- **#15 で置き換わる本文**（本文は書き替えていない）: §0 推奨の進め方の 2、§6 表の conv の db 行と AdamW 行、§6.1 の推奨、§7 の 1 項目目、§9.2 の 2a 行、§11 #15 の推奨・既定、§4.3 の 5。段 2a で conv db と conv bias の AdamW をホストに置く記述はこの決定で置き換わる。
- **R1**: 既知のノード群（`Embedding + Transpose + Conv1dReluAddMax ×3` と 3 枝の VJP・合流。#5186）を、同じ結合順の融合カーネルへ置き換える下ろし方（下ろし方 B）を、区分 B の範囲として承認した。共通の仕組みと CPU の CI（#5170〜#5177）を先に作り、B 系列（#5184〜#5187）は保留にせず通常の issue として進める。結合順と eager との bit 一致の契約は変えない（#5186 の受け入れ条件の範囲）。
- **R4**: fill の経路（マスクを masked_fill で表す合成 Tape）は、P0 では計画を作らず eager に戻す。扱いは別 issue（#5188）で所有者が判断する。
- **試作値の扱い**: 試作の実測値（3.47 ms など）はリポジトリ外の試作による参考値で、baseline にも目標にもしない。採否は本実装を同じ回に測った結果で所有者が決める（#5182・#5183）。

### 11.2 所有者の決定（2026-12-21）: P0 を維持し、手本を整える

`Sequential::fit` へ再生を内部で自動適用して公開面を増やさずに速くする案を検討したが、成立しない。

- `Sequential` は 3 枝＋concat＋padding マスクを組めない（C3 型モデルを表せない）。
- `fit` のテープは CPU 固定で、Metal の `fit_on` の途中で Tape を切り替えることは `docs/compat-gpu-fit-entry-decision.md` が禁じている。
- 再生は AdamW と CE（Mean）に固定で、`fit` の optimizer・損失の選択と合わない。

決定は次のとおり。

- **P0 を維持する。** 再生は診断入口だけで公開しない。
- 代わりに、公開済みの融合 Op `Var::conv1d_relu_masked_max` で C3 型モデルを手組みする手本を整える。example は `crates/facade/examples/text_cnn_masked_max.rs`、ガイドは `site/guides/masked-max-pool.md`。
- 融合ブロック層（P2。#4702 の案 D と同じ論点）や P1 は、需要が確定した時点で所有者が判断する。

### 11.3 所有者の決定（2026-12-29）: 文章分類モデルの中だけで使う

[#5331](https://github.com/Fandhe-AI/fandhe-ai/issues/5331) で、`fandhe_ai::models` の `TextCnn`・`TextCnnTrainer` の中だけで記録と再生を使う形を選んだ。
§11.2 の「公開しない」を、この範囲だけ置き換える。

- 記録と再生そのもの（`__ReplayTrainer`・計画・任意の Tape を渡す入口）は、引き続き公開しない。
- 下ろし方は B を明示する（`with_lowering`）。B で扱えない形は、A へも通常の計算へも落とさずエラーで断る。
- 公開の形・断る所・spec の改定が要らない理由は `docs/reference-models-decision.md` §12。

## 12. 保守・運用チェックリスト

- 公開形（2026-12-21 に P0 維持を再確認。§11.2。2026-12-29 に `models::TextCnnTrainer` の中だけで使う形を足した。§11.3）: P0 では facade の公開面・`api_surface.rs` を変えない。例外は §11.3 の `models::TextCnn`・`TextCnnConfig`・`TextCnnTrainer` で、この 3 型は公開面と `api_surface.rs` に足した。記録と再生そのものは、ここでも公開しない。P1・P2 を採るときは `docs/compat-api-scope.md` §5 の手続きと適用記録、`docs/compat-matrix-ari-tracker.md` の更新が要る。
- エラー型: 新しい variant は足さず既存の `BackendError` を使う。encode 前に分かる未対応は `Unsupported` で eager に戻し、encode 後の失敗は黙ってホストへ落とさずエラーで返す（必要なら poison）。
- 数値契約: §6。tolerance・baseline・FMA 契約・f64 長軸縮約の契約は変えない。
- ベンチ: 既定は OFF のまま。既定 ON は事前登録した規則の判定の後に別 PR で決める。
- 依存: 追加なし。新規 `unsafe` は §8 の範囲に限り、security-auditor が監査する。
- 実測ログ: `docs/perf/logs/metal-train-step-single-wait-5045/`（`RULE.txt`・生 JSONL・集計スクリプト）。
- `docs/README.md` の索引は更新した。

## 13. セキュリティ観点・スコープ外・Refs

- A03・REQ-8: 形・長さ・offset の検査を encode より前に行い、新カーネルは手動の境界検査を持つ。
- A04: 計画と常駐状態はデバイスと世代に束縛し、別の計画のバッファを受け取らない。
- A06: 依存の追加なし。
- A08: 判定の迂回経路を作らない（計画の組み立ての失敗は eager に戻るだけで、部分的に再生しない）。tolerance・ガードレール閾値は変えない。
- スコープ外: 実装・実装 issue の起票・所有者の承認（2026-12-14 以降の実装は Phase 9〈#5190〉の issue で扱い、本書自体は引き続きコードを変えない）、段 1 のカーネル改善、CUDA・ROCm への展開、ICB（indirect command buffer）による encode の使い回し、spec の提案。
- Refs: #4700・#4701・#4702・#4962・#4973・#4974・#4985・#4992・#5003・#5012・#5024・#3249・#3251・#3259・#2615・#4350。

## 14. 確かめられなかった点

- 数値は試作（`e83e85cf4`・`5d1ca6d10`・マージしない）の実測と、その生ログ（`docs/perf/logs/metal-train-step-single-wait-5045/`）による。試作のコードは本書の記述と突き合わせていない。
- 試作は CE を GPU に置いており、段 2a（CE をホストに残す 2 回待ち）は測っていない。試作と eager の Tape 経路の bit 比較もしていない（確かめたのは試作のモード間の bit 一致と、CPU 参照との REQ-2 だけ）。
- 試作は `[C, B·T]` 配置で回した。Tape の配置のまま下ろす場合の並べ替えの費用と、段 1 単独（eager）の効果は測っていない。
- s2_cur の conv db の「転置を含め 12 ms 前後」は cb を分けた内訳による目安で、表 F と同じ計測ではない。表 D の項目ごとの見込みと、s2_cur → strict の差の対応も分解していない。s2_cur_dbhost の bit 一致は 10 step の事前確認 run で確かめたもので、60 step の本計測では bit 比較を走らせていない。
- eager の linear の dX・dW と conv の dW・dX が、再生で使う常駐部品と同じカーネル・同じ順かは、コードを全部は追っていない（要確認）。
- `relu_backward_mask_device` が `[B,C,T]` を受けられるか、amax の `g/k` の GPU とホストの bit 一致は未確認（試作の fill は CPU 参照との REQ-2 だけ確かめた）。
- 2026-12-14 に、実装（VJP が padding 行を 0 にする）を確かめて §3 を訂正した。0 埋めを計画に持つ理由は、Tape の外の書き込みを再現するためである。更新後に 0 行目が 0 のまま保たれるか（AdamW の weight decay と m・v が 0 の場合）は実測していない。
- CB_MAP の行番号は `b918be41a` 基準で、本書の `5a505572d` とは異なる。CB_MAP は E の前の記録で、E の後の cb ごとの対応は確かめていない（個数は add・fill とも 16 個）。

## 15. 診断入口 `__ReplayTrainer` の呼び出し規約（#5176）

`crates/autodiff/src/replay/diag.rs`（`#[doc(hidden)] pub`。facade では再公開しない。本番経路で呼ぶのは `models::TextCnnTrainer` の Metal の学習だけ〈§11.3〉）。

- 順序: `step` が `Unsupported(why)` なら、`why != "state_not_imported"` のとき `export` してから eager を 1 step 流し、`try_record` を呼ぶ。`Diverged` は `export` → eager でやり直し → `try_record`（既知の形なら import のみ）。
- `try_record` は eager の 1 step 直後、`Tape` が生きている間に呼ぶ。`params`・`eager_grads`・`post_params` は同じ順・同じ長さで、違反は `InvalidArgument`。
- RNG: 影は記録した dropout 乱数で流すため、eager と同じ乱数で進めた step を渡す。違えば影が不一致になり拒否される。
- `zero_rows` の `(param, rows)`: `param` は `params` の添字、`rows` は 2 軸 param の行数内の半開区間。範囲外・2 軸未満・`start > end` は影を流す前に `InvalidArgument`。
- 下ろし方の選択（#5186・#5226）: `new`・`with_max_plans`・`ReplaySet::with_default_plans` は記録時に `ops` の device で決める。Metal は B、Metal 以外は A。自動で選んだ B が扱えない形（4 枝以上など。`lowering_unsupported`）は eager へ戻さず A で計画を作り、`fallbacks` には数えない。B の影の不一致・組み立て失敗は従来どおり eager へ戻す。`__ReplayTrainer::with_lowering(n, A|B)` で明示したときはその下ろし方だけを使う（B が扱えない形は拒否）。環境変数は読まない。構造キーの `lowering` が A と B を分け、別の下ろし方の計画・バッファを取り違えない。
- B の部品列（#14(b) の適用箇所）: 順伝播は融合順伝播（`embed_conv_pool_multi_forward_tracked`）→ 全幅の `concat_dropout` → GEMM → bias の写し、逆伝播は dropout 以降の A と同じ部品の後に融合逆伝播（`conv_pool_multi_backward_tracked`。dX の合流を含む）→ CSR。`[B,C,T]` の転置中間値・枝ごとの pooled／arg／dX・`MergeAdd`・`TransposeBackward` は作らない。
- B の前提: 枝数が 1〜3・全枝で `need.dx`・N >= 2・各枝の `T_out` が mask 葉と一致。満たさない Tape は、B を明示したときは `lowering_unsupported` で eager のまま（A へ黙って落とさない）、自動で選んだときは上のとおり A で計画を作る。
- 検証: CPU は参照核で B を実装し、枝ごとの部品（A）の合成と、`replay_c3_cpu` の記録・再生が eager と `to_bits` 一致する（CI）。Metal 実機での B の bit 一致と計測は #5187。
