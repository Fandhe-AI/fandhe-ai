# Metal で学習 1 step を完了待ち 1 回で流す（記録と再生）設計記録（下書き）

イシュー #TBD（段 2 設計 issue）。関連: #4700・#4701・#4702・#4962・#4973／#4974・#4985・#5003・#5024。基準は HEAD `5a505572d`（行番号はこの sha で取った）。**設計の下書きで、コード・依存・CI・`docs/spec`・tolerance・baseline は変えない。承認は未取得**で、所有者が採否を決める材料である。

## 0. 結論（推奨）

- C3 バイト CNN の学習 1 step を、Metal で「コマンドバッファ（cb）1 個・完了待ち 1 回」にする実行フローは作れる見込み。**Tape の意味（値はホスト・`Tape: Send`）を変えず、Tape の横に「再生計画」を置く**。最初の 1 step を今の eager で流し、その Tape のノード列（演算と形）から GPU の演算列を作り、2 step 目からはその列を encode して流す（CUDA Graphs・MLX の `mx.compile` と同じ発想。Metal には graph 相当の物がないため、毎 step 計画を encode し直す）。重み・Adam の m と v・中間値は計画が持つ GPU バッファに置き、今ホストで動く VJP と AdamW も GPU で動かす。
- 根拠（§2）: 試作で待ち方だけを変えると、演算ごと（14 回待ち）24.34 ms → 1 回待ち 21.40 ms。embedding 逆伝播を実 step のカーネル時間で補正した下限は add 約 19.1・fill 約 17.1 ms で、ホスト VJP の GPU 化分（推定 0.5〜1 ms）を足しても 0.17.2（add 28.01・fill 27.72 ms）より 8〜10 ms 短い見込み（推定）。
- 推奨の進め方（§9）:
  1. **段 2a**: 公開しない内部実装（診断入口・既定 OFF）で、CE（cross entropy）だけをホストに残した「1 step 2 回待ち」を作る。eager の Metal 経路と **end-to-end で bit 一致**させ、機構を最も強い判定で固める。
  2. **段 2b**: CE も GPU に置いて 1 回待ちにする。CE の GPU 版はホストの CE と bit 一致しない（先例 §6）ため、loss と勾配は REQ-2 統一複合判定、更新後パラメータは観測とする（`docs/compat-gpu-fit-entry-decision.md` §13 決定 11 の型を新経路へ広げる。**所有者承認が要る**）。
  3. **公開入口の形は段 2a の実測後に決める**（§5）。記録（トレース）を利用者向け入口にすると区分 C に当たり spec 改定が要る見込みで、構造を受け取る入口にすると #4702 の案 D と同じ論点になる。
  4. 段 3 で先行投入（ホストが次の step を先に積む）を検討する。
- 区分の判定（§5。**本書の読みで、確定は所有者**）: 記録と再生を内部の仕組みに留め、演算の並べ替え・融合の作り直し・コード生成をしないなら、区分 B の B-5（tape レベル構造キー）・B-6（Metal の同型延長。encode-only バッチングの延長）の延長と読める（`docs/autodiff-graph-optimization-scope-decision.md` §5）。一方、区分 C には「汎用 JIT／トレース再コンパイル」と「dynamic shape specialization・guard 再コンパイル」が並び、初回の記録・構造キーの照合・端数バッチの別計画はこれらに近い。どちらに当たるかは §11 の 1。B-3〜B-5 の数値契約は bit 同一（同 §6）で、これを満たすのは段 2a まで。B-6 は #1690・#1912 の REJECT で、着手条件は「新規の測定根拠」（`docs/graph-compile-scope-spec-proposal.md:45`）。今回の試作の実測がそれにあたるかは §11 の 2。
- 所有者が決める点は §11。

## 1. 位置づけ・境界

- 主題: C3（Embedding(257,64) → conv1d 64→128 の k=3/5/7 を 3 本並列・padding k//2 → relu → マスク〈add で `PAD_NEG` を足すか masked_fill〉→ 時間軸 max → concat 384 → dropout 0.3 → Linear 384→9 → cross entropy）。AdamW lr 1e-3・weight decay 1e-4。batch 64・T=135、エポック末の端数バッチ 53。
- 段 1（契約内のカーネル改善。§2.1 の表 D）は別 issue で、本書は扱わない。段 1 と段 2 は独立に入れられる。
- **C2 の扱い**: `docs/perf/train-c3-step-breakdown.md:1112`（§24.7 の B 行）は「C2 は #4974 で見送り。再提案はしない」とする。本書は C2（完了待ちを cb ごとに残したまま VJP を GPU へ移す案）を再提案しない。本書の VJP の GPU 化は、1 回待ちを成り立たせる前提条件として含む。この区別を認めるかは §11 の 3 で所有者が決める。
- 見送りの理由の記録は、A・B・C が §24.7 と #5003 本文の「所有者判断（2026-12-09）」、C2 が #4974 のコメント（見込みが小さく推定、`BackendOps` 拡張・先読み・実機 A/B が要る）だけである。本書はそれ以上の理由を補わない。
- 実機ホスト名は書かず「Mac mini（Apple M4）」と表す。

## 2. 根拠

### 2.1 依頼文で渡された実測（Mac mini（Apple M4）・2026-12-10）

**リポジトリ内に出典がない値**である。試作は push しない別ブランチで、値は baseline にしない。ログはコミットされていない。

表 A: 1 step（5 round の中央値・ms）

| 実装 | 装置 | 1 step |
| --- | --- | --- |
| MLX 0.32.2 | GPU | 6.58（`mx.compile` 付き 5.19。マスク方式の別は依頼文にない） |
| MLX 0.32.2 | CPU | 20.12（同上） |
| fandhe 0.17.2 | Metal | add 28.01・fill 27.72 |
| fandhe 0.17.2 | CPU | add 27.68・fill 31.84 |

表 B: 0.17.2 Metal の内訳（Metal System Trace・6 run の中央値・ms）。cb は 1 step 16 個（依頼文の値。add と fill の別は書かれていない）。

| 項目 | add | fill |
| --- | --- | --- |
| GPU 稼働 | 17.41 | 15.44 |
| ホスト処理 | 7.08 | 8.77 |
| 完了待ちのうち GPU が動いていない時間 | 4.36 | 4.71 |

- cb 1 個あたりの空きは約 0.27 ms。cb 別の GPU 時間: conv 逆伝播 3 本の和集合 8.68、conv 順伝播 0.89／1.44／1.99、融合 max 1 本あたり 0.94（add）・0.30（fill）、embedding 逆伝播（CSR）1.25、embedding 順伝播 0.29、linear・dropout ほか計 0.03。
- 逆伝播の CPU→GPU コピー 13 回・20.5 MB（1.38 ms）、GPU→CPU 8 回・7.2 MB（0.17 ms）。

表 C: 試作の同期粒度（GPU の仕事を同じにして待ち方だけを変える。5 round の中央値・ms）

| 同期 | step | GPU | 完了待ち／step |
| --- | --- | --- | --- |
| 1 step で 1 回 | 21.40 | 19.78 | 1 |
| 同上 ＋ GPU 上の AdamW | 21.49 | 19.81 | 1 |
| 演算ごと | 24.34 | — | 14 |

- 試作の embedding 逆伝播は常駐学習チェーン用の部品（6.05 ms）で、実 step の CSR（1.25 ms）と違う。実 step のカーネル時間で補正した 1 回待ちの下限は add 約 19.1・fill 約 17.1 ms（依頼文の補正値。補正の式の内訳は本書では再現していない）。
- 今ホストで動く VJP を GPU に移す分（推定 0.5〜1 ms）は含まない。

表 D: 段 1（契約内のカーネル改善。別 issue）

| 変更 | 見込み | 数値 |
| --- | --- | --- |
| conv 順伝播・dX の GEMM の simdgroup 化 | −3.7 ms | M4 で現行・CPU 参照と bit 一致 |
| im2col・col2im の添字を 32bit に | −1.6 ms | bit 一致 |
| broadcast add の添字を 32bit に（add のみ） | −2.0 ms | bit 一致 |

表 E: 見込み（M4。推定）

| 構成 | step |
| --- | --- |
| 段 2 だけ | 18〜20 ms |
| 段 1 ＋ 段 2 | 11〜13 ms |
| ＋ 先行投入（段 3） | 10〜11 ms |
| 参考: 順伝播の im2col を逆伝播で使い回す（32bit 化後） | 約 −0.8 ms |

表 E の式は依頼文にない。本書の読みでは、段 2 だけの値は補正後の下限（add 19.1・fill 17.1）に VJP の GPU 化分（0.5〜1）を足した add 19.6〜20.1・fill 17.6〜18.1 を丸めたものと合う。0.17.2 との差は add 7.9〜8.4・fill 9.6〜10.1 ms で、本書の「8〜10 ms 短い」はこの式による（推定）。

### 2.2 実測から読めること（差し引きは推定）

- 待ちの回数だけの効果: 14 回 → 1 回で 2.94 ms（表 C）。1 回あたり約 0.23 ms で、表 B の cb 1 個あたりの空き（約 0.27 ms）と同じ桁。
- ホスト側の空きが縮む: 0.17.2 は「step − GPU 稼働」が add 28.01 − 17.41 = 10.6 ms、試作の 1 回待ちは 21.40 − 19.78 = 1.62 ms。前者は wall の step（5 round）と trace の GPU 稼働（6 run）という**別の計測の差し引き**で、trace の観測負荷（§23.7 で +3.0〜3.8%）を含む。
- このため、§24.6 の候補 A の下限（待ち中の空きだけを数えた add 5.1〜5.2・fill 7.2〜7.4 ms。`docs/perf/train-c3-step-breakdown.md:1096`）は控えめすぎた見込み。1 回待ちにするとホスト処理中の空き（同 `:1079`。add 9.34・fill 13.67 ms）の大部分も消えうる。同じ行が「非現実的な上限」とした約 15.0／21.3 ms の側に近い（推定）。

### 2.3 見送った候補との違い（何が新しく分かったか）

| 候補 | 見送り時の見込み・理由（記録にある範囲） | 本書との違い |
| --- | --- | --- |
| A（常駐チェーンへ寄せる。§24.6） | 下限 5.1〜5.2／7.2〜7.4 ms。`Sequential` のノード拡張・並列分岐の表現・公開入口が要る（§24.7） | 試作の実測から、1 回待ちの効果を 8〜10 ms 規模と見直した（推定。§2.2）。計画を `Sequential` の層列ではなく Tape の記録から作るため、並列分岐と `cat` をそのまま表せる |
| B（Tape の逆伝播を encode-only に） | `TapeNode.value`・勾配・全 VJP の型と `Tape: Send` に波及（§24.7） | Tape を変えない。デバイス値は計画が持ち、`TapeNode` に入らない（§4.2） |
| C（`addCompletedHandler`） | block FFI の `unsafe`・`block2` の直接依存（deps-policy の承認）が要る（§24.7） | 完了ハンドラを使わない。`waitUntilCompleted` 1 回で足りる（§8） |
| C2（#4973。VJP の GPU 融合） | 見込み add −0.2〜＋1.3・fill ＋0.7〜＋2.9 ms（step の −0.6〜＋8%。推定）。ホストが 1 個ごとに完了を待つため「置き換わるだけ」（`docs/autodiff-metal-vjp-gpu-fusion-decision.md` §6.2）。#4974 で見送り | 待ちを 1 回にした上で VJP を GPU に置く。VJP の GPU 化そのものの節約ではなく、1 回待ちの前提として要る |
| D1・D2・E | 採用・実装済み（#5016〜#5018・#5025。§26） | 段 2 は D の「読み戻しを遅らせる」を包含し、E の融合カーネルは encode-only 版として使い回す |

## 3. 現状のコードの事実（`5a505572d`）

- Tape の値はホスト。`TapeNode.value` は `OnceCell<Tensor<f32>>`（`crates/autodiff/src/tape.rs:2722`）、eager 演算は `push_eager` で値を持って積む（同 `:3605`）。勾配も `Vec<Option<Tensor<f32>>>`（`crates/autodiff/src/backward.rs:285`）。`Tape: Send` は静的に固定（`crates/autodiff/tests/fusion_backend_integration.rs:387-391`）。
- 1 step の cb 16 個の出どころと、cb を出さないホスト処理（transpose・reshape・contiguous、cat、CE の値と VJP、Add・Relu・Max／Amax／MaskedFill・Dropout・Concat の VJP、AdamW、`zero_row0`）は `docs/perf/logs/train-c3-breakdown-4701/cb-map-4985/CB_MAP.md:34-72`（§2・§2.1。行番号は `b918be41a` 基準）。
- Metal の commit と待ち: `encode` は積むだけ（`crates/backend-metal/src/context.rs:494`）、`commit_open_batch` は commit して待たない（`:658`）、`synchronize` は全バッチを待つ（`:685`）、`synchronize_coalesced` は複数 cb の待ちを最後の 1 個に集約（`:699`）。1 バッチ 256 dispatch で自動 flush（`crates/backend-metal/src/batch_state.rs:32`）。完了ハンドラは使っていない。
- Metal の `upload_into` は書き込み前に `synchronize()` する（`crates/backend-metal/src/memory.rs:480`）。開いたバッチも commit 済みバッチもなければ待ちは生じない（CB_MAP §1 の 1）。
- `BackendOps` の常駐部品（encode-only・`_tracked`）は Metal に conv 順伝播・dW／db・dX、embedding 順伝播・逆伝播、CE 順伝播・逆伝播、gemm（`gemm_fp32_strict_into`・`gemm_resident_lhs`）、ReLU マスク、Adam／AdamW がある（`crates/tensor-core/src/backend_ops.rs` の各既定 `Unsupported` と `crates/backend-metal/src/ops.rs` のオーバーライド）。transpose・concat・時間軸 max の index つき順伝播と逆伝播・masked_fill の逆伝播・dropout の乗算の encode-only 版はない。`binary_elementwise_device` は Metal では呼び出しごとに待つ（`backend_ops.rs:4834`）。
- conv の db は eager でもホストの f64 逐次和（(n, p) 昇順。`crates/autodiff/src/conv_backward_resident.rs:6`・`:212-219`）。常駐部品の db は「Metal の実機 bit 比較は未検証」（`backend_ops.rs:3585`）、tape の conv 常駐逆伝播も「実機 bit 一致は未検証」（`crates/backend-metal/src/ops.rs:5268`）。
- embedding 逆伝播の CSR は、ids から区間をホストで毎 step 組み立てる（`crates/backend-metal/src/embedding_backward_csr_model.rs:50`）。常駐部品（`embedding_backward_device_tracked`）は別カーネル。
- dropout のマスクはホストのグローバル RNG で作り（`crates/autodiff/src/grad.rs:4047-4048`）、`Op::Dropout` の payload に持つ（`crates/autodiff/src/var.rs:4584`）。
- AdamW: ホスト実装は f32・`f32::mul_add`、`beta^t` は f64 逐次積（`crates/autodiff/src/nn/optim/adamw.rs:286-341`）。Metal の `adam.metal` はこれを逐語再現し FP 縮約を禁止する設計（`crates/backend-metal/src/shaders/adam.metal:12-30`）。`AdamStepConfig` は補正係数をホストで事前計算して渡す（`backend_ops.rs:88-121`）。`DeviceParamStore::next_adam_state` は bias 補正を常に掛け、補正なしの経路がない（`crates/autodiff/src/optim/device_store.rs:3194-3218`）。
- C3 の example（`crates/facade/examples/c3_train_breakdown.rs:220-330`）は毎 step `Tape` を作り、`tape.var` で重みを積み、`grads.get` と `AdamW::step` でホストの `Tensor` を受け取る。`AdamW::new`（`:551-555`）は bias 補正あり（既定 `adamw.rs:117`）で、補正を切る `AdamW::with_bias_correction(false)`（`adamw.rs:136`）を呼んでいない。依頼文の「bias 補正なし」と食い違う（§14）。
- 同じ example は毎 step の更新後に、計時の外で埋め込みの 0 行目（詰め物 id 0）を 0 に戻す（`zero_row0`。`c3_train_breakdown.rs:330`・`:348-353`）。詰め物の位置は時間軸 max の前にマスクされるが、実トークンの位置の conv 出力は受容野（左右 k//2）に詰め物の位置を含むため、0 行目の勾配は一般に 0 にならない（コードの読み。実測していない）。

## 4. 設計

### 4.1 記録の単位

- **Tape のノード列から作る**（推奨）。eager の 1 step を流した後の Tape は、順伝播の演算（`Op`）・形・葉の役割をすべて持つ。逆伝播はノードごとの VJP で決まり、AdamW は別に足す。計画はこれを「演算 1 個 → GPU の部品 1〜数個」に 1 対 1 で下ろしたもので、演算の並べ替え・定数畳み込み・コード生成はしない。
- バックエンドの呼び出しを記録する案は採らない。ホストで動く演算（CB_MAP §2.1）はバックエンドを呼ばないため記録に残らない。
- 葉は「重み」「毎 step の入力」「定数」に分ける。毎 step の入力は葉の値（add のマスク）と演算の payload（ids・targets・fill の bool マスク・dropout のマスク）。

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
3. 計画の全演算を encode する（順伝播 → 逆伝播 → AdamW）。スカラー（lr・weight decay・補正係数）は encode 時の引数で渡すため、変わっても記録し直さない。encode の費用は常駐チェーンの実測で 10 encode 7.958 µs（`docs/compat-resident-train-step-decision.md:767`）で、C3 の 1 step の dispatch 数は数えていない。
4. commit して 1 回待つ（`synchronize_coalesced`。256 dispatch を超えて cb が分かれても待ちは 1 回）。失敗トークンを検査し、loss をバッファから読む（同じ待ちの後なので追加の待ちはない）。

### 4.4 再生の前提条件・構造キー・無効化

- 構造キー: 演算列・各演算の形と属性（kernel 幅・padding・`p`・`dim` など）・葉の役割と形・optimizer の種類と固定ハイパーパラメータ（β1・β2・eps・補正の有無）・デバイスの世代。lr と weight decay はキーに入れない。
- **端数バッチ（53）**: 形が変わるので別の計画にする（推奨。計画の上限件数を持ち、超えたら eager）。eager に戻す案は、重み・m・v がデバイスにあるため、ホストへの読み戻しと AdamW の状態の受け渡しが要る。どちらにするかは §11 の 7。
- 無効化（記録し直すか eager に戻る）: 構造キーの不一致、hook・checkpoint・カスタム関数・計画が対応しない演算を含む Tape、デバイスの再初期化。計画の組み立てが失敗したら何も書かずに eager を続ける（部分的に再生しない。A08）。
- **トレースの危険**: 再生する step では利用者のコードが走らない。データに依存する分岐は再生に反映されない（`mx.compile`・`torch.jit.trace` と同じ性質）。Tape の外で利用者が重みを書き換える処理も記録に残らない。C3 の `zero_row0`（§3）がその例で、計画に明示の演算（AdamW の後に 0 行目を 0 で埋める）として入れる必要がある。入口の形がこれを利用者に見せるかどうかが §5 の論点になる。
- dropout: マスクはホストで作って送るため、乱数の決定性は eager と同じに保てる（`docs/rng-global-contract-design.md` §8 の消費回数契約〈`dropout(shape)` は `rand(shape)` と同じ消費列〉を変えない）。条件は、記録した step と同じ順にグローバル RNG を消費すること。GPU 側で乱数を作る案はこの契約を変えるため採らない。

### 4.5 最初の 1 step の突き合わせ

- 記録の step は eager で流し（eager が正）、同じ入力・同じ重みで計画を 1 回「影で」流して（更新はかけない）loss と勾配を突き合わせる。外れたら計画を捨てて eager を続け、診断を残す。
- 記録の step の AdamW は、計画側の GPU の AdamW で eager の勾配から行う（m・v の置き場所を最初から 1 か所にするため。ホストの `AdamW` と bit 一致する前提は §6）。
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
- **#4702 の案 A〜D**（同 doc §3・§5）: P0 は `DeviceParamStore` を公開面で作らず、計画の中に閉じた常駐のため、案 A（作らない）の結論には字面では触れない。ただし実質は「`Sequential` 以外のモデルの常駐学習」で #4702 の主題と同じである。同 §5 の再判断条件は「重み往復＋ホスト更新が step の一定割合（10% 前後）」で、今回の根拠はそれではない（逆伝播の CPU→GPU コピーは全部で 1.38 ms〈step の約 5%〉で、重みはその一部。葉の登録・勾配の取得・ホスト AdamW の区間は `train-c3-step-breakdown.md:13` で 0.1% 未満〈T=256・0.16.0 時点〉）。**今回の根拠は同期の回数という別の根拠**であり、公開に進むときは案 C・D と一緒に所有者が判断する（§11 の 6）。

## 6. GPU 化が要るホスト処理と数値の契約

「eager」は今の Metal の Tape 経路（ホストと GPU の混在）。判定の比較先は同一デバイスの Tape 参照（`docs/compat-gpu-fit-entry-decision.md` §10 の先例）。

| 処理 | eager での場所 | 再生での部品 | eager との契約 |
| --- | --- | --- | --- |
| embedding 順伝播 | GPU（gather・待ちあり） | 既存の常駐部品 | bit（コピー） |
| transpose(1,2)・contiguous | ホスト | 新規（コピー） | bit |
| conv1d 順伝播 ×3 | GPU（常駐 forward） | 既存（`conv2d_forward_device_tracked`。eager と同じ実装） | bit |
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
| conv の dW・dX ×3 | GPU（常駐 backward） | 既存の常駐部品 | bit（eager も同じ系統の部品。実機 bit 比較は未検証） |
| conv の db ×3 | ホスト f64 逐次和（(n, p) 昇順） | 新規 soft-f64（同じ順の逐次和） | bit。1 チャネル 8,640 回の逐次加算で並列度が低く、GPU 時間は未見積り |
| 3 本の dX の合流 | ホスト f32 加算 | 加算の encode-only 版（新規。eager の加算順を写す。§25 の D1 が保った順） | bit |
| transpose の VJP | ホスト | コピー | bit |
| embedding 逆伝播 | GPU（CSR・待ちあり） | CSR の encode-only 版（新規。常駐部品は 6.05 ms で遅い） | bit（同じカーネル） |
| AdamW ×9 | ホスト | 既存の Adam 部品（補正なしは `step_size = lr`・`bias_correction2_sqrt = 1.0` で表せる） | bit（`adam.metal` の設計と MSE × AdamW の実測。補正なしの経路は新規） |
| `zero_row0`（example の処理。0.17.2 の step の計時の外） | ホスト | 新規（0 行目の 64 要素を 0 で埋める）。0 行目の勾配は一般に 0 でないため省けない（§3） | bit（0 の代入） |

- 契約の結論: CE 以外はすべて eager と bit 一致を狙える。CE の勾配は下流すべてに流れるため、段 2b では end-to-end の bit 一致は成り立たない。段 2b の判定は「loss と勾配が REQ-2、更新後パラメータは観測」とする案で、これは決定 11（`docs/compat-gpu-fit-entry-decision.md:388`。CE × Adam／AdamW の常駐チェーンだけの例外）を新経路へ広げるものなので**所有者承認が要る**（§11 の 8）。
- CPU 経路との比較は今と同じ REQ-2 統一複合判定（バックエンド間）。tolerance 定数・baseline は足さず変えない。
- 結合順: どの演算も eager と同じカーネル・同じ順を使い、結合順を変えない。変える案（並列化した db・split-K など）は baseline 方式の適用条件（`.claude/rules/coding-rust.md`）に当たるため本書では採らず、必要になったら所有者へ戻す（§11 の 9）。
- 段 2a と段 2b の両方で、新カーネルは手動の境界検査（REQ-8）を持ち、ホストの逐語モデルを Linux の CI でテストする。

## 7. 重みと Adam 状態の常駐

- 重み・m・v・中間値は計画（または計画が共有する常駐状態）が持つ。端数バッチの計画とは常駐状態を共有する。
- `DeviceParamStore` は公開面に型ごと再エクスポートされている（`crates/facade/src/lib.rs:268`）。autodiff 側で `pub fn` を足すと facade の公開面になる（`docs/compat-resident-train-step-decision.md` §4「配置」）ため、`DeviceParamStore` には手を入れず、内部の新しい型に持たせる。AdamW の部品と失敗トークン・poison の考え方は再利用する。
- bias 補正なしの AdamW は `DeviceParamStore::next_adam_state` にない（§3）。内部の新しい型で、ホストの `AdamW` と同じ式（`adamw.rs:289-295`）で補正係数を出す。
- 利用者がホストの重みを要るとき（保存・評価）は読み戻しの口を用意する（1 回の待ち）。
- メモリ: 中間値を step をまたいで持つ。im2col の列行列を逆伝播で使い回すなら、`[64, 64·k, 135]` の f32 とみなした概算で k=3・5・7 の合計約 33 MB（6.6＋11.1＋15.5 MB）。

## 8. unsafe・FFI・Send

- 完了ハンドラ（`addCompletedHandler`）・block FFI・`block2` の直接依存は使わない。待ちは既存の `waitUntilCompleted`（`synchronize_coalesced`）1 回で足りる。
- 新カーネルの起動は、既存の安全ヘルパ（`crates/backend-metal/src/encoder_args.rs:30`・`:47`。CSR の起動が新規 `unsafe` なしで使っている。`embedding_backward_csr.rs:7`）で書ける見込み。足りない場合に増えるのは既存と同型の FFI 境界（`setBuffer_offset_atIndex`・`setBytes_length_atIndex`。例 `crates/backend-metal/src/adam.rs:276`・`:291`）だけとし、security-auditor の監査を受ける。
- `Send`: 計画と常駐状態は `!Send`。`unsafe impl Send` を足さない。`MetalContext` の `Batch` の既存の `unsafe impl Send`（`context.rs:100`）は変えない。
- 依存の追加はない。

## 9. 段階的な導入

### 9.1 依頼文の例の段割り（常駐と 1 回待ち → VJP の GPU 化 → 先行投入）の成立条件

- 逆伝播では、ホストの VJP が GPU の演算の間に挟まる（CB_MAP §2 の順: CE の VJP〈ホスト〉→ linear の dX・dW〈GPU〉→ dropout・cat・max・relu の VJP〈ホスト〉→ conv 逆伝播〈GPU〉→ 3 本の合流・transpose〈ホスト〉→ embedding 逆伝播〈GPU〉→ AdamW）。順伝播にも transpose と cat のホスト処理がある。
- そのため「VJP がホストに残る段で 1 回待ち」は成り立たない。ホスト処理の前後で読み戻しと待ちが要り、待ちの回数はホスト区間の数で決まる（数えていない）。
- この段割りを使うなら、最初の段は「常駐だけ（待ちは減らない）」になる。本書は 9.2 の段割りを推奨し、どちらにするかは §11 の 10 で所有者が決める。

### 9.2 推奨の段割り（数値契約で切る）

| 段 | 内容 | 待ち／step | eager との判定 | 見込み（推定） | 検証 |
| --- | --- | --- | --- | --- | --- |
| 2a | 記録・計画・常駐・CE 以外の全演算の GPU 化・GPU の AdamW。非公開・診断入口・既定 OFF | 2 | end-to-end bit 一致 | 段 2 の値（18〜20 ms）に、待ち 1 回分（0.21〜0.38 ms。`train-c3-step-breakdown.md:1086`）とホストの CE（未計測）を足したもの | 演算ごとの bit 一致テスト・影の再生の突き合わせ・Mac mini の 5 round |
| 2b | CE を GPU へ | 1 | loss と勾配は REQ-2、パラメータは観測（承認要） | 18〜20 ms | 同上（判定だけ切り替える） |
| 2c | 公開入口（P1 か P2） | — | — | — | `api_surface.rs` の正ガード・doctest |
| 3 | 先行投入 | 1（1 step 遅れ） | 2b と同じ | 段 1 込みで 10〜11 ms | 同上 |

- 段 3 の要点: step i を commit したまま、ホストが step i+1 の入力を作り encode して commit し、その後で step i を待つ。
  - 入力の書き込み: `upload_into` は書き込み前に全バッチを待つ（`memory.rs:480`）ため使えない。入力は step ごとに新しいバッファ（プールから。D2 と同じく待たない見込み。`train-c3-step-breakdown.md` §25）か、実行中でないことを確かめた二重化バッファへ書く。
  - 待ち: `synchronize` は commit 済みの全バッチを待つため、「指定した cb までを待つ」内部 API が要る（既存の `waitUntilCompleted` の呼び方の変更で、新しい種類の `unsafe` は要らない見込み）。
  - loss の読み出しが 1 step 遅れる。公開入口ではハンドル（#3249 の `ResidentLoss` と同型）で表す。
- 段 1 は独立で、段 2 の前後どちらでも入れられる。表 E の「段 1 ＋ 段 2」は両方が入った後の見込み。

## 10. 検証方法

- 試作の実測（済み。表 C）を段 2a の目標の根拠にする。段 2a の実装後は同じ手順で測り直す。
- テスト:
  - 新カーネルごとに、ホストの逐語モデルと CPU 参照の bit 一致（Linux の CI）、Metal 実機での bit 一致（`#[ignore]`）。soft-f64 の db は既存の逐語モデル（`crates/backend-metal/src/soft_f64.rs`）の型にそろえる。
  - CPU バックエンドにも同じ部品を実装し、記録と再生を CI で eager と突き合わせる（#3253 の前例。§11 の 11）。
  - 計画の組み立ての fail-closed（未対応の演算・hook・形の不一致で何も書かずに eager）、端数バッチの計画の切り替え、失敗トークンと poison の境界。
  - Metal 実機: C3 の数 step で、段 2a は loss・全勾配・更新後パラメータの bit 一致、段 2b は loss と勾配の REQ-2 とパラメータの観測。待ちの回数（診断カウンタ）が 2a で 2、2b で 1。
- 計測: Mac mini（Apple M4）で 5 round・warmup 10・計測 60 step・round の中央値。add と fill を ABBA。判定規則と閾値は計測前に `PROCEDURE.txt` へ固定する。ps ゲート、loss の初回一致、all_finite・pad_row_zero を hard 条件にする（`train-c3-step-breakdown.md` §26 と同じ型）。Metal System Trace で cb の数と GPU 稼働も取る。

## 11. 所有者が決める点

| # | 点 | 選択肢 | 推奨と理由 | 確認がないときの扱い |
| --- | --- | --- | --- | --- |
| 1 | 内部に留めた記録と再生の区分 | (a) 区分 B（B-5・B-6）の延長 (b) 区分 C（トレース再コンパイル・guard 再コンパイル）に当たる | (a)。演算の並べ替え・融合の作り直し・コード生成をせず、利用者向けの入口も作らない。ただし初回の記録・構造キーの照合・形ごとの別計画は区分 C の列挙に近く、本書だけでは確定できない | (b) とみなし実装しない |
| 2 | 試作の実測が B-6 の着手条件「新規の測定根拠」（#1690・#1912 REJECT の後）にあたるか | (a) あたる (b) あたらない（段 2a の試作をリポジトリ内で測り直して記録してから判断） | (b)。試作のログはコミットされておらず baseline にもしないため、同じ手順の実測を記録に残してから判断するのが安全 | (b) |
| 3 | VJP の GPU 化を含む段 2 に着手するか（§24.7 の「C2 は再提案しない」との関係） | (a) 段 2a に着手 (b) 段 1 の結果を見てから (c) 見送る | (a)。見込み 8〜10 ms は §24・§26 の候補より大きい。VJP の GPU 化は 1 回待ちの前提で、C2 の再提案ではない | 着手しない |
| 4 | 記録の単位 | (a) Tape のノード列から下ろす (b) バックエンド呼び出しを記録 | (a)。ホストで動く演算は (b) では記録できない | (a) で設計を進めるが実装しない |
| 5 | 置き場所 | (a) autodiff 内部・tensor-core の追加のみ・backend-metal (b) backend-metal に閉じる | (a)。Tape の知識は autodiff にあり、ループを常駐チェーンと同じくバックエンド非依存にできる | 同上 |
| 6 | 公開入口 | P0／P1／P2（P3 は不成立）。§5 | 当面 P0。段 2a の実測後に P1（spec 改定）か P2（#4702 の案 D と一緒に判断）を選ぶ | P0 のまま |
| 7 | 端数バッチ（53） | (a) 形ごとの計画（上限件数つき） (b) eager に戻す | (a)。(b) は重み・m・v の読み戻しと状態の受け渡しが要る | (a) |
| 8 | CE を GPU に置く段 2b の判定 | (a) loss と勾配は REQ-2・パラメータは観測（決定 11 の型を広げる） (b) CE をホストに残し 2 回待ちで止める | (a)。CE の GPU 版が bit 一致しないことは実測済みで、差は待ち 1 回分（約 0.3 ms）。ただし判定が緩む範囲が広がり、区分 B（B-3〜B-5）の bit 同一契約からも外れるため承認が要る | (b)（段 2a で止める） |
| 9 | 結合順を変える高速化（並列 db 等）が要ったとき | (a) 所有者へ戻す (b) baseline 方式で入れる | (a)。本書は結合順を変えない設計 | (a) |
| 10 | 段割り | 9.1（依頼文の例）／9.2（数値契約で切る） | 9.2。9.1 の最初の段では待ちが減らない | 9.2 |
| 11 | CPU バックエンドにも部品を実装して CI で検証するか | する／しない | する。記録と再生の突き合わせを CI で回せる | する |
| 12 | 対象バックエンド | Metal のみ／CUDA も | Metal のみ。CUDA は step capture の経路（`docs/backend-cuda-graph-step-capture-design.md` §8）が別にある | Metal のみ |
| 13 | AdamW の bias 補正 | 補正なし／あり／両方 | 両方を構造キーで区別する。example は補正あり、依頼文は補正なしで、どちらが対象か確認が要る | 両方 |

承認の記録は `承認: <URL>・<日付>` の形で #TBD（段 2 設計 issue）に書く（現時点は未取得）。

## 12. 保守・運用チェックリスト

- 公開形: P0 では facade の公開面・`api_surface.rs` を変えない。P1・P2 を採るときは `docs/compat-api-scope.md` §5 の手続きと適用記録、`docs/compat-matrix-ari-tracker.md` の更新が要る。
- エラー型: 新しい variant は足さず既存の `BackendError` を使う。encode 前に分かる未対応は `Unsupported` で eager に戻し、encode 後の失敗は黙ってホストへ落とさずエラーで返す（必要なら poison）。
- 数値契約: §6。tolerance・baseline・FMA 契約・f64 長軸縮約の契約は変えない。
- ベンチ: 既定は OFF のまま。既定 ON は事前登録した規則の判定の後に別 PR で決める。
- 依存: 追加なし。新規 `unsafe` は §8 の範囲に限り、security-auditor が監査する。
- `docs/README.md` の索引は更新した。

## 13. セキュリティ観点・スコープ外・Refs

- A03・REQ-8: 形・長さ・offset の検査を encode より前に行い、新カーネルは手動の境界検査を持つ。
- A04: 計画と常駐状態はデバイスと世代に束縛し、別の計画のバッファを受け取らない。
- A06: 依存の追加なし。
- A08: 判定の迂回経路を作らない（計画の組み立ての失敗は eager に戻るだけで、部分的に再生しない）。tolerance・ガードレール閾値は変えない。
- スコープ外: 実装・実装 issue の起票・所有者の承認、段 1 のカーネル改善、CUDA・ROCm への展開、ICB（indirect command buffer）による encode の使い回し、spec の提案。
- Refs: #4700・#4701・#4702・#4962・#4973・#4974・#4985・#4992・#5003・#5012・#5024・#3249・#3251・#3259・#2615・#4350。

## 14. 確かめられなかった点

- 依頼文の実測（表 A〜E）のログと、試作のコード（別ブランチ・未 push）は見ていない。補正後の下限（add 19.1・fill 17.1）の式の内訳、試作がホスト VJP をどう扱ったか（GPU に置いたのか、省いたのか）は依頼文から読めない。
- C3 の 1 step の dispatch 数（256 の自動 flush にかかるか）・計画の encode 費用・soft-f64 の conv db の GPU 時間は数えていない。
- eager の linear の dX・dW と conv の dW・dX が、再生で使う常駐部品と同じカーネル・同じ順かは、コードを全部は追っていない（要確認）。
- `relu_backward_mask_device` が `[B,C,T]` を受けられるか、amax の `g/k` の GPU と CPU の bit 一致は未確認。
- 0 行目（詰め物 id 0）の勾配が非 0 になること（§3）はコードの読みだけで、実測していない。`zero_row0` を計画に入れる設計はこの読みに拠る。
- 依頼文の「bias 補正なし」と example（補正あり）のどちらが対象か。
- CB_MAP の行番号は `b918be41a` 基準で、本書の `5a505572d` とは異なる。CB_MAP の中身（add 16 個・fill 22 個の cb の対応）が D・E の後の `5a505572d` でも同じかは確かめていない（E は設計上 fill を 22 → 16 にする。`docs/perf/train-c3-step-breakdown.md:1100`）。表 B の「cb 16 個」は依頼文の値で、add と fill のどちらか（両方か）は書かれていない。
