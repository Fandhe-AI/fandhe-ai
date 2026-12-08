# C3 学習 1 step のコマンドバッファ（cb）と完了待ちの呼び出し元の対応表（イシュー #4987・親 #4985）

Metal System Trace（#4972・`docs/perf/train-c3-step-breakdown.md` §23）で見えた 1 step の cb（add 16 個・fill 22 個）が、コード上のどの呼び出しの commit と完了待ちから出るかを、静的に追って表にした記録。

- 範囲: 層 0（`prof_on=false`・`bd_on=false`）の 1 step。T=135・batch 64・既定設定・`--mask-mode add` と `fill`。
- 方法: Linux でコードを読んだだけである。Metal は実行していない。実測値を新たに作っていない。引用する数値は §23・`gpu-trace-4972/`（`summary.txt`・`plain/*/cb.tsv.gz`・`plain/Pd-*/example.jsonl`）の既存ログによる。
- 調査は 1 エージェントで行った（調査用サブエージェントを起動できない環境のため、追跡も行番号の照合も同じエージェントが行った。行番号は下の sha の作業ツリーで確かめた）。
- `docs/perf/train-c3-step-breakdown.md` と `docs/README.md` は変えていない（本文と索引への記録は #4992 で行う）。

## 0. リビジョンと判定規則

- 行番号の基準: `b918be41a`（`origin/main`）。表の `file:line` は関数名と併記する。
- trace を取ったリビジョン `ca51ffb55` との差: `crates/` の差分は 0 件（`ca51ffb55` と `b918be41a` の `crates/` 配下の diff が空）。このため表の行は trace を取ったコードと同一である。
- **「コードで確定」**: 呼び出し元から `MetalContext::synchronize_observed`（`crates/backend-metal/src/context.rs:665`。`waitUntilCompleted` の呼び出しは `:681`・`:699`）まで静的にたどれ、途中の分岐がこの例の定数（T・batch・既定設定・`mask-mode`）だけで決まる行。
- **「推定」**: 実行時の値・形状しきい値・データ・デバイス能力で決まる分岐に依る行。または trace の位置への割り当てのように、ログと順序の一致だけから対応づけた行。
- 表には 2 つの確度を分けて持たせる。「出どころ」はコード上の呼び出しの確度。「位置」はその cb が trace のどの位置に当たるかの確度である。

## 1. commit と完了待ちの単位（コードで確定）

1. cb は `encode` が積んだ dispatch があるときだけ生まれる。`synchronize_observed`（`context.rs:665`）は、まず `flush_locked`（`:604`。開いたバッチを `commit()`〈`:609`〉）してから、commit 済みバッチを待つ。**開いたバッチが空のときの `synchronize()` は cb も待ちも作らない**。
2. `encode`（`context.rs:458`）は積むだけで commit も待ちもしない。1 バッチに積める dispatch は 256 まで（`batch_state.rs:32` の `MAX_DISPATCHES_PER_BATCH`）。1 バッチは 1 cb・1 encoder である（trace の「各 1 encoder」と合う）。
3. 待ちを作る入口は次のとおり。C3 の 1 step が通るのは `dispatch_sync`・`synchronize()` 直接呼び出し・`download`・`download_many` の 4 つである。
   - `dispatch_sync`（`context.rs:833`。`encode` の直後に `synchronize()`〈`:837-838`〉）。非常駐の演算がすべてこの形。
   - `synchronize()` の直接呼び出し: `gemm_strided_nt_tn` 経路の `dispatch_strided_bias_act_prepared`（`gemm.rs:3740`）。
   - `MemoryOps::download`（`memory.rs:338` の `download_inner` が `:342` で `synchronize()`）。
   - `MemoryOps::download_many`（`memory.rs:409`。`:424` の `synchronize_coalesced()`〈`context.rs:647`〉。最後の 1 個だけを待つ）。
   - 通らない入口: `upload_into`（`memory.rs:480`）・`PoolZeroFill::zero_fill`（`:557`）。`MetalMemory::alloc_zeroed`（`:213`）はプールのホスト側ゼロ埋め（`pool.rs:240`・`:258`）で同期しない。conv の確保（`ops.rs:2743`・`:3012` の `static_metal_memory()` 経由）は encode の途中でも cb を割らない。
4. 「cb 1 個 = 完了待ち 1 回」は C3 の全 cb で成り立つ。`synchronize_coalesced` を使うのは conv 逆伝播の `download_many` だけで、その dW と dX の encode は同じ開いたバッチに入る（`conv_backward_resident.rs:105`・`:119`・`:122`）ので、cb も待ちも 1 つである。trace では 799／799 組（add）・1099／1099 組（fill）で commit が直前の完了通知より後だった（§23.1）。
5. 値は Tape の `Tensor`（ホスト）で持つので、演算の出力は必ずホストへ戻る（`Tape::push_eager`〈`tape.rs:3589`〉は `Tensor<f32>` を保持）。これが全 cb の根の理由であり、待つ理由は次の 2 つに分かれる。
   - **ホストへの読み戻し**: 常駐 encode（待たない）で積み、結果を `download`／`download_many` で読み戻す経路（conv 順伝播・逆伝播）。
   - **非常駐の演算の実体化**: 演算 1 回ごとに「ホスト入力 → バッファ → dispatch → 読み戻し」を行う経路（設計 `docs/backend-metal-command-batching-design.md` §2.2・§3.5）。
   - 「その他」に分類した行はない。

## 2. 対応表（add）

コード順は 1 step の実行順（順伝播 → 逆伝播）の 1〜16。cb 総数はコードから数えて 16 個で、§23 の 16 個と一致する。

| コード順 | 区間 | 呼び出し元（関数・file:line @b918be41a） | 完了待ちに至る経路 | 待つ理由 | 出どころ | trace の位置 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 埋め込みの順伝播 | `train_step` の `leaves[0].embedding`（`c3_train_breakdown.rs:253`）→ `Var::embedding`（`var.rs:6299`）→ `embedding_core`（`:6402`・`:6413`）→ `embedding_forward_with_fallback`（`grad.rs:4899`） | `BackendOps::embedding_forward` は Metal が実装せず既定 `Unsupported`（`tensor-core/src/backend_ops.rs:4303`）→ `gather_with_fallback`（`grad.rs:4830`）→ `ops.rs:6541` の `gather` → `gather_scatter.rs:101` の `run_gather_f32`（`:130` で `dispatch_sync`） | 非常駐の演算の実体化 | コードで確定 | 4（GPU 0.29 ms） |
| 2 | conv1d k=3 の順伝播 | `x.conv1d`（`:259`）→ `Var::conv1d`（`var.rs:3756`）→ `Var::conv2d`（`:3354`）→ `conv2d_forward_resident`（`conv_forward_resident.rs:24`） | 常駐 forward が既定 ON（`ops.rs:5254`・`conv_forward_resident_runtime.rs:15`）。`mem.upload`（`:64`）→ `conv2d_forward_device_tracked`（`:77`。待たない encode。`ops.rs:5213`）→ `mem.download`（`:90`）が `synchronize()` | ホストへの読み戻し | コードで確定 | 5（0.89 ms） |
| 3 | relu＋マスク加算＋max（k=3） | `mask_max`（`:76` の `r.add(mask)?.max(Some(2))`）。`relu` は遅延（`var.rs:2363`）・`add` も遅延（`:601`） | `Var::max`（`var.rs:1120`）→ `materialize_input_and_try_fused_max`（`fused_max.rs:30` の `run_fused_then_max`）→ `ops.rs:8211` → `relu_add_max.rs:24` の `run`（`:77` で `dispatch_sync`。relu・add・max の 3 カーネルが 1 エンコーダ） | 非常駐の演算の実体化 | コードで確定（融合の形状一致は `relu_add_max_model.rs:30` の `match_relu_add_max`。leaf は contiguous の 2 本・演算 4 個で、この例の形状は定数。一致しなければ relu・add・max の 3 cb になるが、観測は 1 個のため成立している） | 6（0.94 ms） |
| 4 | conv1d k=5 の順伝播 | 2 と同じ（`:259`） | 2 と同じ | ホストへの読み戻し | コードで確定 | 7（1.44 ms） |
| 5 | relu＋マスク加算＋max（k=5） | 3 と同じ | 3 と同じ | 非常駐の演算の実体化 | コードで確定 | 8（0.94 ms） |
| 6 | conv1d k=7 の順伝播 | 2 と同じ | 2 と同じ | ホストへの読み戻し | コードで確定 | 9（1.99 ms） |
| 7 | relu＋マスク加算＋max（k=7） | 3 と同じ | 3 と同じ | 非常駐の演算の実体化 | コードで確定 | 10（0.94 ms） |
| 8 | dropout の乗算 | `feat.dropout`（`:272`）→ `Var::dropout`（`var.rs:4513`）→ `dropout_with_mask`（`:4548`）→ `dropout_with_fallback`（`grad.rs:3969` の `ops.mul`） | `ops.rs:5974` の `mul` → `elementwise_binary` → `elementwise.rs:167` の `run_binary`（`:187` で `dispatch_sync`）。直前の `cat`（`:270`）は Metal 未実装の `concat`（`backend_ops.rs:2775`）のためホスト実装で cb を出さない | 非常駐の演算の実体化 | コードで確定（乗算は同形状で `elementwise_binary_bcast`〈`ops.rs:677`〉が `None`） | 11（推定。§5） |
| 9 | linear の matmul（順伝播） | `feat.matmul`（`:274`）→ `Var::matmul`（`var.rs:357`・`:370`）→ `matmul_forward`（`var.rs:91`）→ `ops.gemm` | `ops.rs:4422` の `gemm` → `gemm.rs` の `dispatch_auto`（経路は形状・ゲートで分岐。classic も split-K も `dispatch_sync` 1 回。`gemm.rs:3501`・`:3627` ほか） | 非常駐の演算の実体化 | 経路は推定・cb 1 個はコードで確定 | 12（推定） |
| 10 | linear のバイアス加算（遅延 `add` の実体化） | `.add(&leaves[8])`（`:274`。遅延。`var.rs:601`）。実体化はロス入力の読みで起きる | `cross_entropy_loss`（`:276`・`var.rs:2144`）が `materialize_fallible` → `finish_materialize_with_plan`（`tape.rs:4685`）→ `run_fused`（`ops.rs:8178`。elementwise 融合は既定 OFF〈`fused_elementwise.rs:34`〉で `Unsupported`）→ `fallback_per_op`（`tape.rs:4510`・`:4558` の `ops.add`）→ `ops.rs:5967` の `add` → `elementwise_binary_bcast`（`:677`）→ `elementwise.rs:350` の `run_binary_broadcast_f32`（`:380` で `dispatch_sync`）。ロス自体はホスト計算（`var.rs:2165`） | 非常駐の演算の実体化 | コードで確定 | 13（推定） |
| 11 | linear の逆伝播: dX の gemm | `tape.backward`（`:303`）→ `grad.rs:211` の `matmul_vjp`（`:6586`）の `gemm_fp32_strict(g, &b_t)`（`:6596`） | `gemm_fp32_strict` は既定で `gemm` を呼ぶ（`backend_ops.rs:1812`）。転置 view との組み合わせなので `ops.rs:939` の `gemm_strided_nt_tn` → `gemm.rs:3740` の `ctx.synchronize()`（ここで commit と待ち）→ `ops.rs:1000` の `mem.download`（開いたバッチは空で cb なし） | 非常駐の演算の実体化 | コードで確定（strided 経路か否かは転置の有無で決まる定数。どちらの経路でも cb は 1 個） | 14（推定） |
| 12 | linear の逆伝播: dW の gemm | 同上の `gemm_fp32_strict(&a_t, g)`（`grad.rs:6599`） | 11 と同じ | 非常駐の演算の実体化 | コードで確定 | 15（推定） |
| 13 | conv1d k=7 の逆伝播 | `grad.rs:1373` の `conv2d_backward_resident` | `conv_backward_resident.rs:105`（dW の encode）・`:119`（dX の encode）はどちらも待たない。`:122` の `download_many` が `synchronize_coalesced`（`memory.rs:424`）。dW と dX は同じ開いたバッチなので cb 1 個 | ホストへの読み戻し | コードで確定（逆伝播は Tape が node id の逆順に VJP を呼ぶ〈`backward.rs`〉ので k=7 → 5 → 3） | 0（4.11 ms） |
| 14 | conv1d k=5 の逆伝播 | 13 と同じ | 13 と同じ | ホストへの読み戻し | コードで確定 | 1（3.03 ms） |
| 15 | conv1d k=3 の逆伝播 | 13 と同じ | 13 と同じ | ホストへの読み戻し | コードで確定 | 2（1.88 ms） |
| 16 | 埋め込みの逆伝播 | `grad.rs:2595` の `Op::Embedding` → `embedding_backward_with_fallback`（`:4921`・`:4928`） | `ops.rs:6785` の `embedding_backward` → `embedding_backward_csr.rs:53` の `run_f32`（`:89` で `dispatch_sync`）。`CsrPlan::Zeros`（cb なし）になるのは空入力だけ（`embedding_backward_csr_model.rs:113`） | 非常駐の演算の実体化 | コードで確定 | 3（1.23 ms） |

### 2.1 cb を出さない呼び出し（add・fill 共通。コードで確定）

| 呼び出し | 場所 | 根拠 |
| --- | --- | --- |
| `Tape::var`・`var_no_grad` のアップロード | `tape.rs:3007-3014` | ホスト `Tensor` を leaf に積むだけ |
| `transpose`・`reshape`・`contiguous`（`contiguous_shared`） | `var.rs:2627`・`:2644` | ホストの view と複製。conv の入力は `contiguous_shared` の結果を 3 本で共有する |
| `cat` | `var.rs:3098`・`grad.rs:3771` | Metal は `concat` 未実装でホスト実装 |
| `cross_entropy_loss` の値 | `var.rs:2165` | `eval::cross_entropy_loss`（ホスト） |
| Add の VJP（バイアスの縮約を含む） | `grad.rs:227` | `reduce_bias_grad`（ホスト。f64 蓄積） |
| Relu の VJP | `grad.rs:245` | `elementwise_mul_mask`（ホスト） |
| Max／Amax／MaskedFill の VJP | `grad.rs:390`・`:444`・`:2542` | ホスト |
| Dropout の VJP | `grad.rs:2551` | `vjp_elementwise_mul` は `ELEMENTWISE_VJP_VIA_BACKEND_OPS = false`（`grad.rs:52`）のためホストの `eval::mul` |
| Concat の VJP・CrossEntropy の VJP | `grad.rs:2478`・`:604` | `narrow`（view）・ホスト |
| 逆伝播での各ノードの出力値の実体化 | `backward.rs:365`・`tape.rs:1771` | `Leaf`／`Add`／`Mul`／`Relu` は出力値を読まず実体化を省く。省かれなければ add の relu が逆伝播中に cb を出す。他の eager ノードは順伝播で値が入っている。view ノードは `recompute_fallible` でホスト |
| `grads.get`・`opt.step`（AdamW）・`loss.to_tensor`・`zero_row0` | `c3_train_breakdown.rs:309`・`:314`・`:320`・`:330`。AdamW は `adamw.rs:181`・`:214` | バックエンドを呼ばないホスト処理 |
| `make_batch`・`pad_mask` | `c3_train_breakdown.rs` | ホストのみ |

層 0 では `Prof::end` が `on=false` で即 return するため（`c3_train_breakdown.rs:180`）、層 A の `to_tensor()` 同期はこの step に混ざらない。

## 3. 対応表（fill）

fill は順伝播の `relu＋マスク＋max` が `relu → masked_fill → amax` の別々の eager 演算になり、1 カーネルあたり cb が 3 個になる。ほかは add と同じ。コード順の総数は 22 個で、§23 の 22 個と一致する。

| コード順 | 区間 | 呼び出し元（file:line @b918be41a） | 完了待ちに至る経路 | 待つ理由 | 出どころ | trace の位置 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 埋め込みの順伝播 | add の 1 と同じ | add の 1 と同じ | 非常駐の演算の実体化 | コードで確定 | 4 |
| 2 | conv1d k=3 | add の 2 と同じ | add の 2 と同じ | ホストへの読み戻し | コードで確定 | 5 |
| 3 | relu（k=3） | `r.masked_fill`（`:77`）→ `Var::masked_fill`（`var.rs:4462`）が入力の遅延 `relu` を実体化 | `finish_materialize_with_plan`（`tape.rs:4685`）→ `run_fused`〈`Unsupported`〉→ `fallback_per_op`（`:4567` の `ops.relu`）→ `ops.rs:6030` の `relu` → `elementwise_unary`（`:707`）→ `elementwise.rs:296` の `run_unary`（`:315` で `dispatch_sync`） | 非常駐の演算の実体化 | コードで確定 | 6（GPU 0.05 ms） |
| 4 | masked_fill（k=3） | `var.rs:4475` → `masked_fill_with_fallback`（`grad.rs:3885`） | `ops.rs:5995` の `masked_fill` → `elementwise_binary_scalar`（`:783`）→ `elementwise.rs:233` の `run_binary_scalar`（`:251` で `dispatch_sync`） | 非常駐の演算の実体化 | コードで確定 | 7（0.10 ms） |
| 5 | amax（k=3） | `.amax(Some(2))`（`:77`）→ `Var::amax`（`var.rs:6271`）→ `extremum_ops.rs:64` の `amax`（`:72` の `ops.max`） | `ops.rs:6132` の `max` → `reduce.rs:666` の `run_max_axis_f32`（`:717` で `dispatch_sync`） | 非常駐の演算の実体化 | コードで確定 | 8（0.05 ms） |
| 6 | conv1d k=5 | 2 と同じ | 2 と同じ | ホストへの読み戻し | コードで確定 | 9 |
| 7〜9 | relu・masked_fill・amax（k=5） | 3〜5 と同じ | 3〜5 と同じ | 非常駐の演算の実体化 | コードで確定 | 10〜12 |
| 10 | conv1d k=7 | 2 と同じ | 2 と同じ | ホストへの読み戻し | コードで確定 | 13 |
| 11〜13 | relu・masked_fill・amax（k=7） | 3〜5 と同じ | 3〜5 と同じ | 非常駐の演算の実体化 | コードで確定 | 14〜16 |
| 14 | dropout の乗算 | add の 8 と同じ | add の 8 と同じ | 非常駐の演算の実体化 | コードで確定 | 17（推定） |
| 15 | linear の matmul | add の 9 と同じ | add の 9 と同じ | 非常駐の演算の実体化 | 経路は推定・cb 1 個はコードで確定 | 18（推定） |
| 16 | バイアス加算の実体化 | add の 10 と同じ | add の 10 と同じ | 非常駐の演算の実体化 | コードで確定 | 19（推定） |
| 17・18 | linear の逆伝播（dX・dW の gemm） | add の 11・12 と同じ | add の 11・12 と同じ | 非常駐の演算の実体化 | コードで確定 | 20・21（推定） |
| 19〜21 | conv1d k=7・5・3 の逆伝播 | add の 13〜15 と同じ | 同じ | ホストへの読み戻し | コードで確定 | 0〜2 |
| 22 | 埋め込みの逆伝播 | add の 16 と同じ | 同じ | 非常駐の演算の実体化 | コードで確定 | 3 |

add との差は順伝播の 1 カーネルあたり +2 個（3 カーネルで +6 個）だけで、16 + 6 = 22 と閉じる。fill の relu の値は masked_fill が順伝播で実体化済みで、Relu の VJP は出力値を読まない（`backward.rs:365`）ため、逆伝播では relu の cb は出ない。

## 4. trace の位置との対応づけ（回転）

- 規則: step の区切りは「GPU 時間 30 µs 未満の cb が 3 個以上続いた直後を step の先頭」（`gpu-trace-4972/PROCEDURE.txt` 20 行目。`scripts/bench/framework-compare/summarize_gpu_trace_c3_4972.py`）。
- コード上の step の先頭は埋め込みの順伝播だが、trace の「位置 0」は 3 個以上続く小さい cb の直後に来る。小さい cb は dropout の乗算・順伝播 gemm・バイアス加算・linear 逆伝播の gemm 2 個（add のコード順 8〜12）で、連続する。このため trace の位置は次のように**回転**する。
  - add: 位置 0〜3 = コード順 13〜16（conv 逆伝播 3 個・埋め込みの逆伝播）、位置 4〜15 = コード順 1〜12（位置 = コード順 + 3）。
  - fill: 位置 0〜3 = コード順 19〜22、位置 4〜21 = コード順 1〜18（位置 = コード順 + 3）。
  - したがって trace の位置 0〜3 は step i の逆伝播、位置 4 以降は次の step i+1 の順伝播に当たる。
- 既存ログによる照合（`plain/P0-add-r1-a/cb.tsv.gz`・`P0-fill-r1-a/cb.tsv.gz` から step の区切りを規則どおりに引き直した。add 800 個・fill 1100 個・step 50 個・周期は add 16・fill 22 のみ）。1 step（10 番目）の GPU 時間（µs）は次のとおり。
  - add: 4115・3030・1878・1229・291・888・938・1443・938・1990・939・3・12・4・5・6
  - fill: 4120・3023・1883・1231・291・894・55・96・47・1448・49・87・46・2001・50・96・47・3・12・4・5・6
  - 合った点:
    - 位置 0〜2 は 4.1・3.0・1.9 ms と下がる。逆伝播が k=7 → 5 → 3 の逆順で呼ばれるコードと合う。
    - 位置 5・7・9 の conv は 0.89・1.44・1.99 ms と k=3・5・7 の順に上がる。順伝播の順序と合う。
    - fill の relu・masked_fill・amax は 3 個ずつ（55・96・47 µs 等）。add の融合 cb（0.94 ms）は fill の 3 個の和（約 0.2 ms）より大きい（事実のみ。原因は調べていない）。
  - 層 d の既存ログ（`plain/Pd-add-7`・`Pd-fill-8` の `example.jsonl`）の `vjp_by_label` と `metal_counters`（逆伝播の窓）:
    - `device_wait` の合計は 6 回（add・fill とも）。内訳は Conv2d 3 回・Embedding 1 回・MatMul 2 回で、それ以外のラベル（Max・Amax・MaskedFill・Relu・Add・Dropout・CrossEntropyLoss・Concat ほか）は 0 回。add のコード順 11〜16 の 6 個と一致する。
    - `host_uploads` は 13 回。Conv2d 9（入力・重み・上流 × 3）と MatMul 4（`upload_view` の a・b × 2）の和と合う。`host_downloads` は 8 回。Conv2d 6（`download_many` の 2 本 × 3）と MatMul 2（`gemm_strided_nt_tn` の `mem.download` × 2）の和と合う。
- 合わなかった点（§23.3 の推定との差）:
  - §23.3 は位置 11〜15 の小さい 5 個を「cat・dropout・linear・loss・更新」とし、逆伝播を位置 0〜3 の 4 個としている。コードでは **cat・loss・AdamW は cb を出さず**（§2.1。ホスト処理）、小さい 5 個は「dropout の乗算・順伝播 gemm・バイアス加算・linear 逆伝播の gemm 2 個」である。逆伝播の窓の cb は 4 個ではなく 6 個（位置 0〜3 の 4 個と、位置 11〜15 の末尾 2 個）になる。
  - 位置 0〜3 の割り当て（conv 逆伝播 3 個・埋め込みの逆伝播）は §23.3 と同じで、コードと合う。
- 数の閉じ方: add は順伝播 10（埋め込み 1・conv 3・融合 3・dropout・gemm・バイアス加算）+ 逆伝播 6（gemm 2・conv 3・埋め込み 1）= 16。fill は順伝播 16（埋め込み 1・conv 3・relu／masked_fill／amax 9・dropout・gemm・バイアス加算）+ 逆伝播 6 = 22。合わせ込みは行っていない。

## 5. 推定の行と、確かめる方法

| 推定の内容 | 理由 | 確かめる方法（#4985 配下の Mac mini の記録） |
| --- | --- | --- |
| 位置 11〜15（add）・17〜21（fill）の小さい 5 個のうち、どれが dropout・順伝播 gemm・バイアス加算・dX gemm・dW gemm か | 5 個とも GPU 時間が 3〜12 µs で、時間では見分けられない（上の 3・12・4・5・6 µs）。順序はコード順からの割り当て | #4988 の cb ラベル付け（#4989 のラベル付き trace）で、cb に付いたラベルと位置を突き合わせる |
| 位置の回転規則（コード順 13〜16 が位置 0〜3）と位置 4〜15 の 1 対 1 対応 | 区切り規則の結果と GPU 時間の傾向（上記）からの推定。周期 16・22 は `cb.tsv.gz` で確認済み | 同上 |
| gemm の経路（classic・split-K・strided）と、経路ごとの dispatch の数 | 経路は形状・ゲート（`gemm.rs:2554` の `split_k_auto_gates_open`・`split_k_runtime`）・デバイスで決まる。cb は 1 個で変わらない | 位置 11〜15 の cb のエンコーダ内カーネル数（ラベル付き trace）。cb の数は変わらない |
| conv 逆伝播の cb が 1 個であること（256 dispatch 未満の前提） | encode 数は数えていない。ただし trace の周期（16・22）と層 d の `device_wait`（Conv2d 3 回）が整合する | 同上（cb 内の encoder 数・kernel 数） |
| 埋め込みの逆伝播が `CsrPlan::Launch` であること | index の内容（各行が一様）に依る分岐（`embedding_backward_csr_model.rs:104-113`）。外れても scatter 経路で cb は 1 個 | 位置 3 の GPU 時間 1.23 ms（既存）と整合 |

読み戻し先の置き方を変える環境変数（`readback_policy.rs:59` の `READBACK_DEST_ENV`）は、同期の数には影響しない（読んだ範囲では。既定 OFF）。

### 5.1 ラベル付き trace による確認（#4989）

`0ea903275`（cb と encoder にラベルあり）の Metal System Trace（Mac mini・M4・層 0・add／fill 各 6 run・各 intact step 240 個）で、cb ごとのラベルを位置に結んだ。期待ラベルは計測前に固定した（`label-trace-4989/EXPECTED_LABELS.txt`）。結果の表は `label-trace-4989/labels.txt`、手順は `label-trace-4989/PROCEDURE.txt`。

- **回転規則と位置 0〜15（add）・0〜21（fill）の対応: 支持された。** 位置ごとのラベルの最頻値は全位置で期待列と一致し、一致率は 100%。ラベル列全体が期待列と一致した step は add・fill とも 240／240。この表の「trace の位置」で直す行はない。
- **小さい 5 個（add の位置 11〜15・fill の位置 17〜21）: 部分的に確かめられた。** 先頭の 3 個（dropout の乗算・順伝播 gemm・バイアス加算）は `dispatch_sync`、末尾の 2 個（linear 逆伝播の dX・dW の gemm）は `gemm_bias_act_strided` だった。dX・dW の 2 個が末尾 2 位置にあることと、先頭 3 個が strided 経路でないことは確定した。**先頭 3 個の間の順序（dropout → gemm → バイアス加算）と、末尾 2 個の間の順序（dX → dW）は、同じラベルが続くためラベルでは確かめられない**（推定のまま。`dispatch_sync` は呼び出し元ごとのラベルを持たない）。
- **conv の cb（順伝播 3 個・逆伝播 3 個）**: 全て `im2col_resident`（cb を最初に開く encode）だった。位置 5・7・9（順伝播）と位置 0〜2（逆伝播）が conv であることは確定。逆伝播 3 個の k=7→5→3 の順序は同じラベルが続くためラベルでは確かめられず、GPU 時間の単調減少（既存ログ）による推定のまま。
- **融合 relu＋add＋max（add の位置 6・8・10）**: 全て `dispatch_sync`。位置 6・8 は前後が conv（`im2col_resident`）で、位置の割り当てはラベルで確定。位置 10 は直後の位置 11（dropout）から位置 13 まで同ラベルが続くため、ラベル単独では判別不能（確定とは書かない）。fill の relu・masked_fill・amax の 3 個ずつは同ラベルで、3 個の内部の順序は確かめられない。
- **埋め込みの順伝播・逆伝播**: `dispatch_sync`。位置 3（逆伝播）と位置 4（順伝播）は同ラベルが続くが、step の区切り規則で位置が決まっており、割り当ては GPU 時間と合う（確定とは書かない）。
- **gemm の経路（classic・split-K）と conv 逆伝播の cb が 1 個であること**: 各 cb に encoder は 1 個（`n_enc`＝1）だった。cb 内のカーネル数はラベルでは見えず、確かめられていない（推定のまま）。
- ラベルの有無の A/B（ABBA・各 arm 6 run・`label-trace-4989/ab_judgement.txt`）: 周期の差 D（B−A）は add +36.5 µs（+0.11%）・fill +42.0 µs、GPU 稼働は add −2.8 µs・fill −7.6 µs。事前の判定規則（|D| ≤ round 間のばらつき S）では 4 指標とも「収まる」（S は 19.9〜200.8 µs）。add の周期は 3 round で符号が同じ（参考）だが S 内。

## 6. 学習 1 step を encode-only でつなぐ経路を C3 が使わない理由

- 設計: `docs/backend-metal-command-batching-design.md` §7.6（#2113）・§7.7（#3251）。チェーンは 1 step の同期を loss を読む 1 回に集約する（2 層 MLP の机上導出で encode 10・wait 1。同 §7.7.2・§7.7.3）。
- 入口の違い（コードで確定）: チェーンの実体は `DeviceParamStore::train_step_device_chain`（`crates/autodiff/src/optim/device_store/train_chain.rs`）で、公開入口は `Sequential::train_step_resident`（`crates/facade/src/compat/sequential.rs:4804`）だけである。同ファイルの doc は、生の `autodiff::Tape` を取るため facade 利用者からは到達できないと書いている。C3 の例は `fandhe_ai::Tape`・`Var` を直接呼ぶので、この入口を通らない。
- 対応範囲の違い（コードで確定）:
  - チェーンのノードは `Linear`・`LayerNorm`・`MultiheadAttention`・`Embedding`・`Conv2d`・`MaxPool2d`（`train_chain.rs:298-352` の `ResidentChainNode`。Flatten・Residual は別に記述）。**列（直列）**であり、C3 の 3 本の並列分岐と `cat` は表せない。
  - C3 の 1 step が使う `conv1d`・時間軸のマスク付き max（`relu → add → max`・`masked_fill → amax`）・`cat`・`dropout(p>0)` に対応するノードはない。`fit_on` の事前検査も `Conv1d` を「GPU の学習ループでは未対応」と拒否し（`fit_on_precheck.rs:1599`・`:1658`）、p > 0 の Dropout も拒否する（`:1482-1492`）。
  - 損失と更新は、公開入口が MSE（mean）と SGD、内部入口が CrossEntropy（mean）と一部の Adam／AdamW に限られる（`train_chain.rs` 冒頭 doc）。C3 は CrossEntropy と AdamW を `Tape` の API で直接使う。
- 推定: C3 の演算列をチェーンへ載せるには、新ノード（conv1d・時間軸 masked max・cat・dropout）と並列分岐の表現が要る。実装の可否・効果の見積りは範囲外（本 issue はコードを変えない）。

## 7. 確かめられなかったこと

- 実機の再計測はしていない。cb と呼び出しの 1 対 1 対応は、コードの追跡・数の一致（16・22）・既存ログ（`cb.tsv.gz`・層 d の `vjp_by_label`）との突き合わせによる。ラベルなしの trace では位置に呼び出しを直接結べない（§5）。
- 順伝播側の `device_wait` の回数を直接数えた既存ログはない（層 d は逆伝播の窓だけ）。順伝播 10（add）・16（fill）個は、コードの追跡と合計の一致による。
- §23.3 の位置 11〜15 の説明（cat・dropout・linear・loss・更新）はコードと合わない。§23 本文の訂正は #4992 でまとめて行う（本 issue は `train-c3-step-breakdown.md` を変えない）。
- #4989 の実測後も確かめられていないこと: 先頭 3 個の小さい cb（dropout・順伝播 gemm・バイアス加算）の間の順序、dX と dW の順序、conv 逆伝播 3 個の k の順序、fill の relu・masked_fill・amax の 3 個の順序（いずれも同じラベルが続く）。`dispatch_sync` に呼び出し元ごとのラベルを渡す改修は #4995 の範囲外で、本 issue でも行っていない。
