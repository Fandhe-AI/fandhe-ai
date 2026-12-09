# Metal の conv の逆伝播（tape 経路）を GPU 常駐にする設計記録

イシュー #4850（親 #4844）。根拠は `docs/perf/train-c3-step-breakdown.md` §10.3 と PR #4843。

## 0. 状態・スコープ

- 設計記録のみ。コード・tolerance・REQ-2 判定・公開面は変更しない。
- 対象は内部クレート間の設計判断で、元に戻せる。依存追加・新規 `unsafe`・新規シェーダーは前提にしない。
- 実機（Metal）は未検証。Linux で確認できたのは静的な読解までで、実測値は書かない。第 1 段の待ちの実測だけは §8（#4871・Mac mini）に記録する。

## 1. 現状の事実

### 1.1 tape 経路（`Op::Conv2d` の VJP）

出典は `crates/autodiff/src/grad.rs` の `Op::Conv2d` 腕（1344 行付近）、`conv2d_dw_from_col`（4236 行付近）、`crates/backend-metal/src/ops.rs` の `im2col`（6586）・`gemm_batched`（4451）・`col2im`（6624）。

| 段 | 処理 | GPU 完了待ち | upload |
|---|---|---|---|
| 1 | `im2col`（input を再計算） | 1 | input |
| 2 | `gemm_batched_fp32_strict(g4, colᵀ)`（dw_full） | 1（`download`） | g4・col |
| 3 | dw の N 軸縮約（ホスト `reduce_axes_to_target_f64`） | なし | なし |
| 4 | `gemm_batched_fp32_strict(w_matᵀ, g4)`（d_col） | 1（`download`） | w・g4 |
| 5 | `col2im`（d_col から dX） | 1 | d_col |
| 6 | db（ホスト `bias_grad_rows_f64`） | なし | なし |

- 1 つの Conv2d ノードにつき完了待ち 4 回、upload 約 8 回。
- `gemm_batched` はバッチごとに `encode_strided_bias_act_prepared_with_c_offset` を積み、最後に 1 回 `download` する。
- 段 2・4 の `batch_shape` は `[N, G]`（rank 4 の g4 が入る）で、`N == 1` でも空にならない。rank 2 の `self.gemm` へは委譲されず、split-K（`dispatch_auto`）にも落ちない。

### 1.2 常駐側（`train_chain` が使う部品）

出典は `crates/backend-metal/src/conv_backward_model.rs` 冒頭と `ops.rs` の `conv2d_backward_weight_device_impl`（2828）・`conv2d_backward_input_device_impl`（2939）。

- 積むだけで待たない。同期は呼び出し元の最終 `download` に集約し、失敗は `DispatchFailureCell` の token で検知する。
- dW・db は 1 つの `grad` バッファの `offsets = (dw_offset, Option<db_offset>)` へ書く。dX は新規確保して返す。
- 入力と `g` は offset と範囲を検査済みの view で受ける。`N == 0`・`Cout == 0`・`K_g == 0` の dW・db は encode 前に `Unsupported`。dX は入力が空なら確保だけ返す。
- 検査はすべて最初の encode より前（A03）。`grad` を書く縮約は最後の 1 回の encode だけ。
- 既存の呼び出し元は `crates/autodiff/src/optim/device_store/train_chain/conv_train.rs`（755・773 行）だけ。tape 経路は使っていない。
- `conv2d_backward_*_device_tracked` は CPU・CUDA・Metal が override している。このため「`memory_ops()` が `Some` か」では Metal だけを選べない。CUDA は GB10 実機が未検証（#4509）。

## 2. bit 一致の突合

| 項目 | tape（現状） | 常駐 | 突合の結果 |
|---|---|---|---|
| dw の GEMM | `gemm_batched`（NT の view）が `encode_strided_bias_act_prepared_with_c_offset` を `(n, g)` ごとに積む | 同じ入口を `(n, g)` ごとに積む（NT） | 同一カーネル・同一 layout。静的に一致 |
| d_col の GEMM | 転置した w を N へ broadcast（TN）。同じ入口 | `(n, g)` ごとの TN。同じ入口 | 同上 |
| dw の N 軸縮約 | `reduce_axes_to_target_f64`: 要素を `f64` へ昇格し、N 軸を index 順に逐次加算、最後に 1 回 `f32` | `gemm_bias_grad_reduce_f32`: soft-f64、`acc = +0.0` から行昇順、最後に 1 回 `f32`。`m == 1` は直接コピー | 加算順は同じ。soft-f64 の bit 一致契約は `coding-rust.md` の勾配縮約契約と `soft_f64.rs` の逐語モデルに依る。`N == 1` は tape が縮約を省くため直接コピーと一致 |
| db | `permute([0,2,3,1])` 後の `bias_grad_rows_f64`（行 `(n, oh, ow)` を昇順、`f64`） | `g` を `im2col_f32` で転置して `[N·P, Cout]` を作り、同じ縮約カーネルで 1 回 | 行順は同じ。n ごとの部分和を丸めない（`audit` §14.3 の 3） |
| col2im | `run_col2im_f32`（`col2im_f32`、gather 型） | `encode_col2im_resident_tracked`（同じ `col2im_f32`） | 同一カーネル。`(kh, kw)` の二重ループ順（`im2col.metal` 325・331 行）も同じ |

- 加算順の根拠: tape のホスト縮約核は `crates/tensor-core/src/grad_reduce_ref.rs`（`reduce_axes_to_target_f64`・`bias_grad_rows_f64`）。数値部分は CPU 常駐部品と共有している。
- 既存の静的根拠は `docs/backend-metal-resident-stage23-unsafe-audit.md` §14.3 と `conv_backward_model.rs` 冒頭。
- **結論**: 静的には一致する見込み。実機の bit 比較は未検証で、第 1 段の `#[ignore]` テストで確かめる。一致しない構成が出ても tolerance は緩めない。その構成を常駐から外すか経路を無効化し、所有者へ戻す。
- 案 2 も同じ内部実装を使うため、数値契約は案 1 と同じになる。

## 3. 案の比較

| 案 | 要点 | 変更範囲 | bit 一致 | 見込みの効果 | リスク |
|---|---|---|---|---|---|
| 案 1 | `grad.rs` の VJP から、Metal のときだけ既存の常駐 backward を呼ぶ。upload は input・weight・upstream、download は `grad`（dw・db）と dx をまとめて `download_many` | autodiff に小モジュール 1 つと `grad.rs` の分岐、tensor-core に能力判定の既定メソッド 1 つ | §2 のとおり | 完了待ち 4 → 1 回、upload 約 8 → 3 回。col・dw_full・d_col の往復と g4 の再 upload が消える | 下記 |
| 案 2 | `BackendOps` に conv backward の一括メソッドを足し、Metal が内部で upload・encode・download まで持つ | tensor-core の trait と結果型、各バックエンドの既定、autodiff の分岐 | 同じ（内部実装は同一） | 案 1 と同等。常駐の encode が待たないため「1 コマンドバッファ」の利得は案 1 でも得られる。dx 不要時の省略や転置の共有はしやすい | trait の拡張面が広い。CPU・CUDA・ROCm の既定は未対応扱いで、autodiff 側に合成へ落とす分岐が結局要る |
| 案 3（却下） | `Tensor` が device 常駐の遅延値を持つ | 全 op に波及 | 該当なし | 大 | 規模が段違い。本件の対象外 |

案 1 のリスクと扱い。

- 能力判定: `BackendOps` に既定 `false` のメソッド（例 `conv2d_backward_prefers_resident`）を足し、Metal だけが `true` を返す。CPU・ROCm は `false` のまま。CUDA は #4509 の実機検証まで有効にしない。
- 失敗時: encode 前の `Unsupported`（`N == 0` 等）は従来合成へ落とす。`grad` はこの経路専用の一時バッファなので汚れない。encode 後に token が立った場合は落とさずエラーで返す（fail-closed）。
- メモリ: col・dw_full・d_col・db 用の行はプールされたデバイスバッファで、ホスト Tensor で持っていた量と同じオーダー。
- 追加の GPU 作業: db は `g` の転置 im2col を 1 回余分に積み、ホストの `f64` 和を GPU の soft-f64 縮約へ置き換える。
- 効果の仮説: `gemm_batched` の `download` 待ち（C3 で約 38 ms、`train-c3-step-breakdown.md` §10.3）は消えるが、upload と GPU 時間は残る。正味の効果は実測するまで断定しない。実測は別 issue（owner:human）で Mac mini の C3 を測り直す。
- 対象外の確認: `create_graph.rs` の `Op::Conv2d`（815・2788 行付近）は別ノード列で、1 階 VJP の変更では影響を受けない。実装時に確かめる。dx の要否（第 1 層は不要）を tape が知っているかは未確認で、第 1 段では最適化しない。

## 4. 推奨案と第 1 段の範囲

推奨は案 1。既存の常駐実装が encode のみで、すでに 1 回の完了待ちにまとまっている。案 2 の追加価値（dx の省略・転置の共有）は、案 1 を実測してから必要なら昇格できる。

第 1 段（約 2 時間・別 issue）で変更するもの。

- `crates/tensor-core/src/backend_ops.rs`: 能力判定の既定メソッド（既定 `false`）と doc。
- `crates/backend-metal/src/ops.rs`: 上記を `true` にする override。
- `crates/autodiff/src/` に小モジュール（例 `conv_backward_resident.rs`）。関数は `conv2d_backward_resident_begin(ops, input, weight, upstream, params, want_bias)`（積む段）と `conv2d_backward_resident_finish`（読み戻す段。`Result<ConvGrads, AutodiffError>`）に分かれる。begin は `Result<Option<ConvBackwardPending>, AutodiffError>` を返し、`Ok(None)` が未対応を表す。`Ok(None)` は未対応（能力なし・encode 前の `Unsupported`）を表し、呼び出し元が従来合成へ落とす。処理は次の順。
  1. `memory_ops()` で input・weight・upstream を upload する。
  2. `grad`（`w_numel + Cout`）を確保する。
  3. weight backward を offsets `(0, Some(w_numel))` で積む。
  4. input backward を積む。
  5. `download_many` でまとめて待ち、token を確認する。
  6. dw・db・dx を Tensor にする。
- `crates/autodiff/src/grad.rs`: `Op::Conv2d` 腕の先頭で上記を試す。`Some` ならその結果を返し、`None` なら現行コードをそのまま実行する（現行コードは変更しない）。
- この変更で `gemm_batched` の `download` が 2 本（段 2・4）消える。

テスト。

- Linux: CPU は device-tracked を override 済みなので、能力ゲートを迂回するテスト入口から helper を呼び、従来合成と bit 一致を確認する。groups・stride・padding・dilation・bias の有無を含める。既存の `crates/backend-cpu/tests/conv2d_backward_device_parity.rs` を流用する。
- ゲートとフォールバックの単体テスト: 能力なしなら `None`、`N == 0` なら `None` で、従来合成が動くこと。
- Metal 実機（`#[ignore]`）: C3 形（conv1d の k=3/5/7）と groups > 1 で tape との bit 一致。置き場は `crates/backend-metal/tests/conv2d_backward_device_real_device.rs` の流儀に合わせる。

実装状況: 第 1 段を実装済み（`crates/autodiff/src/conv_backward_resident.rs`・Linux 検証 `crates/backend-cpu/tests/conv2d_backward_resident_parity.rs`・実機 `crates/backend-metal/tests/conv2d_backward_resident_real_device.rs`。Mac 実機は未検証）。
第 1 段は 2 段構成（積む段 `conv2d_backward_resident_begin*`・読み戻す段 `conv2d_backward_resident_finish`）。保留ハンドル `ConvBackwardPending` は autodiff 内の device 側の型で、`Tape` は保持しない（`Tape: Send` 維持）。

第 2 段以降（記録のみ。第 1 段の待ちの分解は §8）: Mac mini での C3 実測、効果次第の案 2 への昇格、dx 不要時の省略、GB10 実測後の CUDA 有効化。

## 5. リスク・申し送り

- 実機の bit 一致は未検証。Linux では Metal の実機検証ができない。
- tolerance・REQ-2 判定は不変。緩和が必要になったら所有者の承認を取る。
- A03・A08: 検査は encode 前に済ませ、GPU 失敗は token で検知してエラーのまま返す。黙ってホストへ落とすのは encode 前の `Unsupported` に限る。

## 6. 出典

- `docs/perf/train-c3-step-breakdown.md` §10.3
- `docs/conv-ops-design.md` §6
- `docs/backend-metal-resident-stage23-unsafe-audit.md` §14
- `crates/tensor-core/src/grad_reduce_ref.rs`
- `.claude/rules/coding-rust.md`（勾配の長軸縮約・bit 一致契約）
- 待ちの分解（§8）: `docs/perf/logs/conv-bwd-wait-split-4871/`

## 7. 入力・重みの upload を順伝播の device buffer で省けるか（#4873 の調査）

結論: 再利用できる device buffer は無く、upload 3 本（入力・重み・上流）は残す（再利用 0 本・残す 3 本）。

| operand | 再利用できない理由 |
|---|---|
| 入力 x | Metal は `BackendOps::conv2d` を持たず、`Var::conv2d` は（§9 の能力ゲートが `false` の間）`conv2d_with_fallback`（`crates/autodiff/src/grad.rs`）で host の `im2col` → `gemm_batched` へ落ちる。`MetalIm2col::run_im2col_f32`（`crates/backend-metal/src/im2col.rs`）の `input_buf` は関数内ローカルで、host `Vec` を返して破棄される |
| 重み w | `gemm_batched` の重み行列も host API の内部で都合 upload され、返却時に破棄される。`DeviceParamStore` の常駐重みは `Op::ResidentLeaf`／`Op::LinearResident` 専用で、`Op::Conv2d` の weight は host の通常葉 |
| 上流 g | 下流の VJP が host で作る値で、順伝播に対応物が無い |

持ち越しを阻む制約:

- tape の値は host `Tensor` で、`Tape` は `Send` を保つ（`DeviceBuffer` は持てない。`ResidentResolver` と同じ理由）。
- 値の同一性は不変 `Arc<Storage>` で成り立つが、キーに生存性（`Weak` か一意 id。生アドレスは禁止）が要り、`Storage` が非公開のため tensor-core への hook 追加になる。

将来やるなら: 順伝播の im2col・gemm を device 経路にして buffer を backend 側 stash が所有し、identity キーで引く。miss は現行と同じ upload にし、encode 後の失敗は fail-closed のままにする。効果は §14.3 の upload 2.9% のうち入力・重みの 2 本分に限られる（実測は #4874。測り直しの結果は `docs/perf/train-c3-step-breakdown.md` §15）。

固定テスト: `crates/backend-cpu/tests/conv2d_backward_resident_parity.rs::resident_uploads_every_operand_each_call_and_tracks_replaced_values`（毎回 3 回 upload・値の差し替えに出力が追従）。

## 8. 読み戻し待ちの分解（#4871・実測）

`docs/perf/train-c3-step-breakdown.md` §14.3 で、常駐 conv 逆伝播の `download_many` の待ち 1 回がメインスレッドの 38.4%（約 51 ms）を占めた。この待ちを GPU 計算・固定費・転送・段別に分けた。記録のみで、本番経路・tolerance・REQ-2 判定は変えていない。

### 8.1 手順

- 規則: `docs/perf/logs/conv-bwd-wait-split-4871/RULE.txt`（計測前にコミットして固定）。生データ・集計出力も同ディレクトリ。
- 機体: Mac mini（Apple M4。`machdep.cpu.brand_string` が `Apple M4`）。2026-12-06。計測ツリーのリビジョンは `env_info` の `rev_stamp_head`（診断・ランナー・規則を含むコミット）。M4 Max では測っていない。収録値の計測ツリーは診断の勾配分割が `to_vec`（確保・コピー）だった版のため、`host_post`・wall に本番にないコストを含む参考値であり、zero-copy 修正後の再計測は未実施（Mac mini 実機が要る）。
- 形状: C3 の N=64・Cin=64・Cout=128・L=256 の conv1d を conv2d の H=1 で表す。stride 1・pad k/2・bias あり・k=3/5/7。warmup 10・計測 60。5 round（別プロセス。偶数 round は腕の順序を反転）の中央値の中央値。各 round の前後に ps ゲートを通し、すべて通過した。
- 診断: `crates/backend-metal/src/conv_backward_wait_diag_tests_4871.rs`（`#[cfg(test)]`・`#[ignore]`）。腕は W0（本番 `conv2d_backward_resident_unchecked`）・W1（同じ部品列＋待ちの前に GPU タイムスタンプ）・W2（6 段に分けて段ごとに同期）・F0／F1（小 dispatch の固定費の床）。

### 8.2 hard 条件

すべて成立した。W0 の `wait_until_completed` の差分は全反復で 1。全バッチの GPU タイムスタンプが取得できた。W1・W2 の dX・dW・db は W0 と bit 一致で、すべて有限。W1 のバッチ数は 1（dispatch 132 件）で自動 flush なし。

### 8.3 結果（us。5 round の中央値の中央値。min-max は `summary-4871-macmini.md`）

W1（待ちの内訳）。

| 項目 | k=3 | k=5 | k=7 |
| --- | --- | --- | --- |
| W0 wall（本番） | 17816 | 21280 | 24576 |
| W1 wall | 17811 | 21297 | 24684 |
| upload（x・w・g） | 713 | 714 | 722 |
| encode（dW + dX） | 73 | 74 | 75 |
| commit_wait | 16916 | 20395 | 23773 |
| ├ gpu_busy（End−Start の和） | 16502 | 19982 | 23364 |
| └ host_fixed（commit_wait − gpu_busy） | 413 | 414 | 411 |
| readout（`download_many`） | 92 | 95 | 100 |
| host_post（Tensor 化） | 2 | 3 | 5 |

W2（段別の gpu_busy。括弧内は dispatch 数）。

| 段 | k=3 | k=5 | k=7 |
| --- | --- | --- | --- |
| im2col(x) (1) | 561 | 924 | 1287 |
| dW GEMM (64) | 2568 | 3912 | 5130 |
| 転置 im2col(g) (1) | 377 | 374 | 371 |
| 縮約（dW の N 軸＋db。soft-f64）(1) | 10046 | 10181 | 10321 |
| dX GEMM (64) | 2347 | 3634 | 4937 |
| col2im (1) | 619 | 968 | 1319 |
| 6 段の和 | 16518 | 19993 | 23365 |

床: F0（dispatch 1 個）の commit_wait は 157〜171、F1（同数の 132 個）は 498〜506。W1 の host_fixed（約 413）は F1 の commit_wait と同程度で、dispatch 数に比例して増える分と定数分の区別は、この床の形（小 dispatch）では 1 点しか取れていない。

### 8.4 解釈

- 待ちの 97.6〜98.3% は GPU の計算時間（gpu_busy / commit_wait = 0.98）。固定費（host_fixed）は約 0.4 ms で 2% 台、転送（upload＋readout＋host_post）は wall の 3〜5%。
- W2 の 6 段の gpu_busy の和は W1 の gpu_busy と 0.1% 以内で一致した（段ごとの同期でも総量は変わらない）。
- 縮約段（`gemm_bias_grad_reduce_f32`。dW の N 軸と db の行方向を 1 回の encode で積む）が k に依らず約 10.0〜10.3 ms で、gpu_busy の 61%（k=3）・51%（k=5）・44%（k=7）を占める。ほかの段は k に比例して増える。dW 側と db 側の内訳は §9（db 側が 94〜97%）。
- W0 wall の和は 63.7 ms（k=3/5/7）。§14.2 の 58.1 ms・§14.3 の約 51 ms と同じオーダーで、孤立実行の待ちが実 step の待ちを下回らないため、規則 5 の「他の仕事の混入」は示されない。ただし孤立実行と実 step の差の分離は本件の範囲外。

### 8.5 第 2 段以降の候補の優先順（RULE の規則を機械的に適用）

1. **カーネル改善（縮約段 `bias_dw_reduce`）を最優先**（3 つの k すべてで規則 2 に該当。最大段の割合は 61%・51%・44% で、閾値 40% を超える）。
2. dX／dW の GEMM 群（各 64 dispatch・gpu_busy の合計は約 4.9〜10.1 ms で k に比例）が次点。
3. 規則 1（dispatch の一括化・削減）は host_fixed が 2% 台のため該当しない。規則 3（案 2 の一括 API・転送削減）は転送が 3〜5% のため該当しない。

この順位は孤立実行の測定による。測定結果を受けた実装変更（縮約カーネルの改善等）は本件の対象外で、別 issue の起票は所有者判断に回す。

### 8.6 限界

- 1 機体（Mac mini M4）・孤立実行。実 step の同居ジョブは再現していない。
- W2 は段ごとに同期するため、キャッシュやオーバーラップが実運用と異なる（和は一致したが、一括実行との差は記録していない）。
- F1 は `linear_forward_device` の小形状で、dispatch の中身が conv 逆伝播と異なる。
- 縮約段の内訳は §9 で取得した。M4 Max は測定していない。

## 9. 縮約段の dW 側・db 側の分離（#4889・実測）

### 9.1 手順

- 規則: `docs/perf/logs/conv-bwd-reduce-split-4889/RULE.txt`（計測前に固定。#4871 の規則は変えていない）。診断は `conv_backward_wait_diag_tests_4871.rs` の `conv_bwd_reduce_split_4889_k{3,5,7}`（`#[ignore]`）、ランナーは `run_conv_bwd_reduce_split_metal_4889.sh`。
- 機体: Mac mini（Apple M4）・C3 形（N=64・Cin=64・Cout=128・L=256・k=3/5/7）・warmup 10・計測 60・5 round（別プロセス・偶数 round は逆順）。各 round の前後に ps ゲートを通過し、skipped は空。
- 腕: R_DW（dW 側の縮約のみ）・R_DB（db 側のみ）・R_BOTH（本番と同じ 2 要素）・R_DB_M2／R_DB_M4（db の行数を 1/2・1/4）・転置 im2col(g)・H_DB（host の f64 逐次縮約。単一・Cout 分割の並列）。各縮約腕は 1 同期・バッチ 1・dispatch 1。

### 9.2 hard 条件

- 全 round で成立: 機体・`.rev-stamp`・各腕のバッチ数 1／ラベル 1 件／タイムスタンプ取得・R_DW／R_DB／R_BOTH の出力と H_DB（単一・並列）が本番と bit 一致・有限・ps ゲート通過（診断が assert。失敗なら panic で行が出ない）。

### 9.3 結果（us。gpu_busy の 5 round の中央値の中央値。min-max は `summary-4889-macmini.md`）

| k | R_DW | R_DB | R_BOTH | R_DB_M2 | R_DB_M4 | 転置 im2col(g) | H_DB 単一 | H_DB 並列（10 スレッド） |
|---|---|---|---|---|---|---|---|---|
| 3 | 313 | 9764 | 10008 | 4723 | 2215 | 377 | 1064 | 319 |
| 5 | 452 | 9992 | 10201 | 4759 | 2209 | 371 | 1067 | 321 |
| 7 | 589 | 9976 | 10323 | 4804 | 2218 | 371 | 1067 | 319 |

- 形: dW は m=64 行を n_cols=24576／40960／57344 スレッドで縮約。db は m=16384 行を 128 スレッドで縮約。
- share_db = 0.97／0.96／0.94（k=3/5/7）で規則 1 により「db 側が支配」。R_BOTH は R_DW+R_DB と 10% 以内で一致し加法的（規則 2）。R_DW+R_DB は 10.1／10.4／10.6 ms で §8.3 の縮約段 約 10.0〜10.3 ms を再現した。
- R_DB は行数にほぼ比例する（M4 で 2.2 ms・M2 で 4.7 ms・全行で 9.8〜10.0 ms）。行あたり約 0.61〜0.63 us（128 スレッドが各行を soft-f64 で直列加算）。R_DW は k に比例して増える（スレッド数が k に比例）が 0.3〜0.6 ms にとどまる。

### 9.4 解釈と 2 案の見込み

- 縮約段の 10 ms のほぼ全部（94〜97%）は db 側の直列鎖（16384 行 × 128 スレッド）で、dW 側ではない。k に依らず一定に見えた理由もこれで説明できる。
- 案「db をホストの f64 縮約へ移す」（#4890）: H_DB は単一スレッド 1.06 ms・Cout 分割の並列 0.32 ms で本番 db と bit 一致した。GPU 側は R_DB と転置 im2col(g) の和（約 10.1 ms）が不要になるため、差し引きで単一 約 +9.1〜9.3 ms・並列 約 +9.8〜10.0 ms の短縮見込み（規則 3。メインスレッドの wall には H_DB の wall がそのまま乗る）。ただし g の読み戻しが別に要る点は本測定に含まない（未取得）。
- 案「soft-f64 加算を速くする」（#4891）: 直列鎖由来は約 10 ms で、加算 1 回あたりのコストを 1/2 にできれば約 5.0〜5.2 ms の短縮見込み。bit 一致契約により行方向の並列化（結合順の変更）はできず、1 加算あたりの削減に限る。
- 見込みの大きさはホスト移設の方が上。ただし優先順の判断は兄弟 issue（#4890・#4891）で行う。

### 9.5 限界

- 1 機体（Mac mini M4）・孤立実行。縮約を単独で同期するため前段との重なりは再現していない。
- 行あたりのコストは R_DB と R_DB_M4 の 2 点の差分の推定で、m 以外の依存（キャッシュなど）を含む。
- ホスト移設の見込みには g の読み戻し・host での Tensor 化の費用を含めていない（未取得）。M4 Max は測定していない。
- 収録値は計測ツリー `1745e563`（`env_info` の `rev_stamp_head`）の旧方式による測定で、現行の診断コードと異なる。転置 im2col(g) は 1 回の単発計測で、「5 round の中央値の中央値」は round 単位の 1 値の中央であり、反復計測の中央ではない。H_DB は常に単一→並列の順で測っており、並列側はキャッシュが温まった状態になりうる（並列の見込みは楽観側に偏りうる）。現行コードは転置の反復計測と H_DB の順序入れ替えを含むが、それによる再計測は未実施（Mac mini 実機が要る）。R_DW・R_DB・R_BOTH・R_DB_M2・R_DB_M4 の結論（db 側が支配）には影響しない。

## 10. 順伝播の tape 結線（#4894）とバッチ GEMM（#4892）

### 10.1 順伝播の tape 結線（#4894）

- 経路: `Var::conv2d` は先に `conv_forward_resident::conv2d_forward_resident`（`crates/autodiff/src/conv_forward_resident.rs`）を試す。能力ゲート `BackendOps::conv2d_forward_prefers_resident` が `true` のとき、`conv2d_forward_device_tracked`（`Activation::None`）と `download` 1 回で値を得る。`false`・encode 前の未対応（`Unsupported` を含む）は従来の `conv2d_with_fallback` へ戻る。encode 後の失敗はエラーで返し、ホストへ落とさない。
- 既定は全バックエンド `false`。**Metal もこの段では `false` のまま**（下記の理由。#4918 の A/B で Metal は ON へ変わった: §10.3）。
- 検証: CPU で `conv2d_forward_resident_unchecked` を Tape と bit 比較（`crates/backend-cpu/tests/conv2d_forward_resident_parity.rs`。特殊値・非 contiguous・conv1d 形を含む）。ゲート `true` のモックで forward 1 回・読み戻し 1 回・合成へ落ちないことを確認。
- Metal を有効にしない理由（未検証・要 A/B）: bias あり経路は `(n, co)` ごとに `n = 1` の GEMM を積み、C3 形（N=64・Cout=128）で 1 層 8,192 dispatch（`conv_forward_model.rs` の `call_count`）。合成の `gemm_batched` は N·G = 64 回。auto flush は commit のみで待たないためホストの同期点は 1 回だが、固定費は §8.3 の床から外挿すると現行順伝播と同オーダーになりうる（推定）。常駐のほうが遅い可能性がある。
- 有効化の規則（計測前に確定）: Mac mini で C3 形（N=64・Cin=64・Cout=128・L=256・k=3/5/7・bias あり）の conv1d 順伝播を、C0（現行合成）と A（常駐・bias 融合）で warmup 10・計測 60・5 round の中央値の中央値で比べ、A が 3 つの k すべてで速く bit 一致のときだけ `MetalBackendOps::conv2d_forward_prefers_resident` を `true` にする。A が遅く、bias を別加算する案（B）だけ速い場合は所有者へ戻す。
- 本 PR では Mac mini の実測・Metal 実機テストは未実施（未検証）。受け入れ条件のうち Metal の完了待ち 1 回・時間の記録は未達で、後続で上記規則に従って測る。

### 10.2 dX・dW の GEMM をバッチ軸 1 dispatch にまとめる（#4892）

- 背景: §8 の段別実測で dW GEMM・dX GEMM は `(n, g)` ごとの 64 dispatch（C3: N=64・G=1）で、gpu_busy の 2 番目に大きい段だった。1 dispatch あたりの仕事が小さい。
- 実装: 新カーネル `gemm_tiled_strided_batched`（`shaders/gemm.metal`）が `z = n * groups + g` を grid の z に載せ、A・B・C の offset を `n * *_sn + g * *_sg` で進める。K 方向の `fma` 順・手動境界チェック・転置分岐は `gemm_tiled_bias_act` と同一で、GEMM ごとの dispatch と bit 一致する（bias・act なし）。split-K の `tgid.z` とは別カーネル・別構造体（`GemmBatch`）で混ぜない。
- ホスト: 検査・分割は `gemm_batch_model.rs`（Linux で単体テスト）。`MetalGemm::encode_strided_batched_prepared_tracked` が先頭と末尾のバッチの両方で範囲検査し、C の領域の重なり・`u32` 超過は encode 前に拒否する。プラン（`ConvBackwardWeightPlan::dw_batch`・`ConvBackwardInputPlan::batch`）が `None`（検査不可）のときは従来の `(n, g)` ごとの経路へ落ちる。
- 数値契約: tolerance・baseline・判定式・soft-f64 縮約は不変。
- 未検証: Mac 実機での bit 一致（`gemm_strided_batched_real_device_tests_4892`・既存の `conv2d_backward_resident_real_device`）と、dW・dX GEMM の GPU 時間の変化の実測は未実施。実測は事前登録規則を先にコミットしてから行う。
- 申し送り: #4893（`gemm_tiled_bias_act` のレジスタブロッキング）の変更は、本カーネルには自動では波及しない。同じ変更が要る。（解消: §11 でバッチ版に別カーネルとして適用済み）

### 10.3 有効化規則に従う A/B と既定の決定（#4918）

- 規則: §10.1 の有効化規則を `docs/perf/logs/conv-fwd-resident-ab-4918/RULE.txt` へ書き下し、計測前に単独コミット（`5d33d9beb`）で固定した。内容は変えず、マージンも足していない。腕は C0（スイッチ OFF の合成）・A（ON・bias 融合のバッチ 1 dispatch）・B（ON・bias なし + tape 上の別加算。常に測る）。
- 手順: C3 形（N=64・Cin=64・Cout=128・L=256・k=3/5/7・bias あり）の `Var::conv1d` 1 回（読み戻しを含む wall）。warmup 10・計測 60・5 round（別プロセス・偶数 round は逆順）の round 中央値の中央値。機体は Mac mini（Apple M4）のみ。ランナーは `scripts/bench/framework-compare/run_conv_fwd_resident_ab_metal_4918.sh`。計測ツリーは `env_info` の `rev_stamp_head`（`f13fafc9f`）。生ログと集計は `docs/perf/logs/conv-fwd-resident-ab-4918/`。
- hard 条件: 機体同定・`.rev-stamp`（dirty=0）・`rule_sha256` 一致・k ごとに 5 round × 3 腕 × 60 行・ps ゲート全 round 通過・経路の証拠（`conv2d_forward_resident_unchecked` が `Some`・`bias_batch()` が `Some`）・全出力が有限、すべて成立した。

| k | C0 (µs) | A (µs) | B (µs) | A/C0 | B/C0 | bit 一致（A・B） |
|---|---|---|---|---|---|---|
| 3 | 8175（8159–8276） | 2586（2338–2601） | 6399（6371–6813） | 0.316 | 0.783 | 全反復 |
| 5 | 10776（10749–10832） | 3442（3430–3450） | 8586（8550–8648） | 0.319 | 0.797 | 全反復 |
| 7 | 12942（12913–13078） | 4025（4019–4300） | 9992（9931–10376） | 0.311 | 0.772 | 全反復 |

- 判定: 3 つの k すべてで A < C0 かつ A が全反復で bit 一致のため **ADOPT**。`CONV_FORWARD_RESIDENT_DEFAULT_ENABLED` を `true` にした（ドリフト検出テストは `default_is_on`）。tolerance・baseline・判定式は変えていない。
- 実機テスト（Mac mini・既定 ON のリビジョン `89742218e`）: `conv2d_forward_resident_tape_real_device`・`conv2d_forward_device_real_device`・`conv2d_backward_resident_real_device`・`conv2d_backward_device_real_device`・`gemm_strided_batched_real_device_tests_4892`・`gemm_regblock_real_device_tests_4893`・`im2col_col2im_parity`（`--ignored`・release）と、`fandhe-ai-backend-metal`・`fandhe-ai` の通常テスト（release）がすべて通過した。
- C3 学習 1 step（記録のみ・判定に使わない。手順は `train-step/PROCEDURE.txt` を計測前に固定。T=256・Metal・5 round・warmup 10・計測 60 step）: 層 0 の step は切り替え前 `f13fafc9f` が 92.4 ms（92.0–92.6）、後 `89742218e` が 69.7 ms（69.1–69.8）。層 A の順伝播 conv1d（k=3/5/7 の合計）は 36.4 ms → 13.0 ms、backward（全体）は 40.4 ms → 40.5 ms で、`saved_col` が `None` になる影響は backward に出ていない。最初の step の loss は両リビジョンで 2.2082286 と一致。step が遅くなった事実はない。
- 限界: 1 機体（M4 Max は測らない）・孤立実行。C0 は同期点が複数あるため GPU 時間を比較に使わず wall で比べた。診断は tape の葉作成を計時の外に置くため、実 step での初回 upload の差は 1 step の記録側で見る。
- 自己点検（既定になった経路。§15 のシェーダー新設と bias の結線。実装担当による静的なコード読み）。正式な監査は下の「security-auditor の正式監査」を参照。
  - 対象: `gemm.metal` の `gemm_rb_body<R, ROW_BIAS>`・`gemm_tiled_strided_batched_bias{,_rb2,_rb4}`、`gemm.rs` の bias 結線（`bias_wiring`）、`conv_forward_model.rs` の `bias_batch()`。
  - 所見（欠陥なし）: (1) A/B のタイル読み込みは `grow < m && gk < k`／`gbk < k && gcol < n` の手動境界検査つきで、範囲外は 0 埋め。(2) C への書き込みは `row < m && col < n` の内側のみ。(3) bias の添字 `gi * bias_sg + row` は `size_t` で計算し `bias_len` 以上なら書かない（REQ-8）。(4) ホストは最初の encode より前に `span = (groups - 1) * sg + m` を `checked_mul`／`checked_add` で求め、u32 収容と `check_buffer_args`（MT-3 の検査済み結線）を通す。従来の `(n, co)` ループへ落ちるのは `bias_batch()` が `None` のときだけで、`encode_strided_batched_bias_prepared_tracked` が `Err` を返した場合は落ちず、`launch` エラーで返る。(5) `threadgroup_barrier` はタイル読み込みループの内側で全スレッド一様に到達し、epilogue の `continue` は barrier より後。(6) 新規 `unsafe` は 0。
  - 残留リスク: 実機の Metal 検証レイヤ・GPU サニタイザでの実行は未実施。A/B の速度と bit 一致は境界検査・バッファ結線の安全性確認の代替ではない。
- security-auditor の正式監査（2026-12-06、対象コミット `de5f13862`）:
  - 静的監査を行った。`gemm.metal` の `gemm_rb_body<R, ROW_BIAS>` と bias 版 3 カーネル（`gemm_tiled_strided_batched_bias{,_rb2,_rb4}`）、`gemm.rs` の bias 結線、`conv_forward_model.rs`・`autodiff/src/conv_forward_resident.rs` を読んだ。P0〜P2 の指摘はない。
  - 確認した点: タイル読み込みと C 書き込みの手動境界検査（REQ-8）、添字の `size_t` 計算、bias の `bias_len` 検査、ホストの checked 演算（u32 収容・C 領域の非重複・先頭と末尾のバッチ検査）、barrier の一様到達。
  - 新規 `unsafe` は 0 件。依存・許容誤差の変更もない。上の自己点検 (1)〜(6) は実コードで独立に確認して一致した。
  - Metal 実機・API validation layer・GPU sanitizer では実行していない（Linux 上の静的監査）。
- 残留リスクと所有者判断（2026-12-06、所有者がチャットで受容を明示）。所有者は次の 5 点を受容し、既定 ON のままマージすると判断した。
  1. Metal API validation layer と GPU sanitizer での実機実行は未実施。
  2. 実測は Mac mini（Apple M4）1 機体・C3 形だけ。
  3. stride≠1・dilation≠1 の形と、rb2/rb4 かつ `groups>1` の形は実機で未検証。#4930 で追跡する。
  4. 失敗モードが変わる。encode 前のエラーのうち `Unsupported` 以外（plan の invalid・`DimProductOverflow`・確保失敗など）と、`encode_strided_batched_bias_prepared_tracked` の `Err` は、従来経路へ戻らずエラーを返す。
  5. `__set_conv_forward_resident_enabled` は `#[doc(hidden)]` の `pub` 関数で、プロセスワイドのスイッチを書き換えられる。facade の公開面には出ていない。
- ロールバックは `CONV_FORWARD_RESIDENT_DEFAULT_ENABLED` の定数 1 行を `false` に戻すだけで済む。
- security-auditor の正式監査（2026-12-07。静的読解のみ。Metal 実機での実行・MSL のコンパイル・`cargo test` は行っていない）:
  - 対象: `gemm.metal` の `gemm_tiled_strided_batched_bias{,_rb2,_rb4}`、`gemm.rs` の `encode_strided_batched_bias_prepared_tracked`・`BatchedBias`・`validate_strided_dims_impl`、`gemm_batch_model.rs`、`conv_forward_model.rs`、`ops.rs` の `conv2d_forward_device_impl`、`conv_forward_resident_runtime.rs`、`encoder_args.rs`、`crates/autodiff/src/conv_forward_resident.rs`。
  - 判定: 条件付き承認可。HIGH なし。
  - 問題なし: シェーダーの境界検査（A/B ロード・ストアのガード、レジスタブロッキングの添字範囲、`bi < bias_len` 検査、batch 軸の一様な早期 return）。ホストの範囲検査（`BatchStrides::check`・checked 演算・u32 切り詰め防止）。新規 `unsafe` 0 件。本番経路の `unwrap`／`expect` なし。FMA 契約（K 方向は `fma` を昇順・bias 加算は乗算を含まない）。外部入力で既定が変わらないこと。
  - MEDIUM（受容）:
    - M-1: 本番で通らない経路（ReLU 融合のバッチ版・bias offset≠0・65535 超の複数チャンク・rb2 の bias 版）に実機テストがない。
    - M-2: 前提違反時は書き込みを飛ばし、出力がゼロのまま残る。現呼び出し元は zeroed 確保のため無害。将来 uninit を渡すと未初期化が残りうる。
    - M-3: 実機ビット一致の証跡は Mac mini（M4）1 台・限られた形状のみ。
  - LOW:
    - 実行時のキルスイッチがなく、戻すにはコード修正と再リリースが要る。
    - encode 後の失敗は従来合成へ戻らずエラーを返す（安全側）。
    - `ROW_BIAS` が通常の `if` であり、生成コードが不変であるという主張はソースだけでは検証できていない。
    - col スクラッチは `alloc_uninit_pooled` を使うため、im2col が全要素を被覆することに依存する。
- 所有者承認（2026-12-07。チャットでの明示指示「承認・MEDIUM は受容記録」）: 既定 ON を承認する。上の MEDIUM 3 件（M-1〜M-3）は受容として記録し、テスト追加・前提の明記は #4942 で後追いする。
- 本節の「承認待ち」相当の状態は、上の 2026-12-07 の承認で解消した。§10.3 の 2026-12-06 の所有者判断（残留リスク 5 点の受容）は変更しない。
- 監査 MEDIUM の後追い（#4942。実機は Mac mini〈Apple M4〉・release・`--ignored --test-threads=1`・ps ゲート前後とも他ジョブなし）:
  - M-2: `encode_strided_batched_bias_prepared_tracked` の doc に「C はゼロ初期化済みが前提」を明記した（`bi >= bias_len` の要素は書き込みを飛ばすため。ホスト検査は入れず、挙動は不変）。
  - M-1・M-3: `gemm_strided_batched_bias_real_device_tests_4942` の 5 件が通過した（5 passed / 0 failed）。参照はホスト FMA（kk 昇順の `f32::mul_add` → `+ bias` → ReLU）で、Tiled16・rb2・rb4 の明示指定と既定入口を `to_bits` で比べ、ReLU なし・ありの両方を見る。tolerance は導入していない。
    - `relu_bias_offset_and_layouts_match_host_fma`: `act == 1`・`bias_offset` 0/5/11・bias の進み幅に隙間（`sg = m + 3`）・A/B の転置 4 通り（n=3・groups=2・m=19・n=21・k=37）と 1×1×1。
    - `multi_chunk_batches_match_host_fma`: バッチ総数 65541（1 群）・65542（2 群、k=16）・65541（3 群、k=32）で複数チャンク（`batch_base != 0`）。
    - `many_groups_and_k_multiple_of_16_match_host_fma`: groups=3・4・5 と k=16・32・48・64（m×n は 64×64・33×70・130×70・65×17・40×50）。rb2 の groups も含む。
    - `n_beyond_65535_matches_host_fma`: n=65540（groups=2・m=3・k=16）と n=65537（m=70・k=5）。
    - `conv_like_rb4_shape_matches_host_fma`: n=8・groups=2・m=80・n=100・k=72（既定で rb4）。
  - 限界: 入力は有限値と ±0 だけ。inf・NaN・subnormal は MSL の既定（fast-math）とホスト IEEE 参照で結果が分かれる（inf を含む入力でホスト参照が inf・GPU が NaN になる形を実測した）ため、このテストには入れていない。特殊値の検証は #4939 の tape 比較（GPU 同士）が担う。`sg < m`（bias 窓が重なる）形は実機未検証で、`BatchedBias` の doc に注記した。Metal API validation layer・GPU sanitizer は未実施のまま。

## 11. バッチ GEMM のレジスタブロッキング（#4893）

§10.2 の `gemm_tiled_strided_batched`（16×16 タイル・1 スレッド 1 出力）は共有メモリ値の再利用が 1 回きりでメモリ律速だった。1 スレッドが `R×R` 出力を持つ版（`gemm_tiled_strided_batched_rb2`＝32×32 タイル、`_rb4`＝64×64 タイル）を追加した。

### 数値契約
- 出力ごとに独立の累積子（0 初期化）へ、K を TILE=16 幅で `fma(a, b, acc)` を kk 昇順に積む。旧カーネルと各出力の FMA 列が同一で bit 一致する。変えたのは出力の割り当て（`row0 + lid + 16*i` のストライド配置）と協調ロードの担当だけ。
- パディング・範囲外は A・B の両方を 0 埋めし、ストアは `row < m && col < n` だけ（REQ-8）。split-K・simdgroup MMA・fast-math は使わない。tolerance・baseline・判定式は不変。
- タイル原点・offset は `size_t`。`m`・`n` が `u32::MAX - (タイル辺 - 1)` を超える形状は旧カーネルへ戻す（`guard_kernel_for_shape`）。
- `gemm_tiled_bias_act`（linear 系など他経路）と旧バッチカーネルは変更していない（A/B と戻し先のため）。

### 実測（Mac mini・Apple M4 のみ。規則は `docs/perf/logs/conv-bwd-gemm-regblock-4893/RULE.txt` を計測前に固定）
GPU 時間（`GPUEndTime - GPUStartTime`）の 5 round の中央値。C3 形（N=64）。出力は全反復で T と bit 一致。

| GEMM | k | T (µs) | R2 (µs) | R4 (µs) | R2/T | R4/T |
|---|---|---|---|---|---|---|
| dW | 3 | 2736 | 1130 | 809 | 0.413 | 0.296 |
| dW | 5 | 3408 | 1868 | 1326 | 0.548 | 0.389 |
| dW | 7 | 4749 | 2630 | 1852 | 0.554 | 0.390 |
| dX | 3 | 2091 | 1149 | 763 | 0.549 | 0.365 |
| dX | 5 | 3478 | 1919 | 1296 | 0.552 | 0.373 |
| dX | 7 | 4849 | 2672 | 1760 | 0.551 | 0.363 |

### 採否と戻す条件
- RULE（5% 以上の短縮・k=3/5/7 全形状）を R4 が dW・dX とも満たしたため、既定を `RegBlock4x4` にした（`select_strided_batched_kernel`）。
- 未計測の小さい形状では旧カーネルへ戻す: `m < 64` または `n < 64` は `Tiled16`。別の形状で R4 が劣化したら、選択関数の条件へ追加して戻す（旧カーネルは残してある）。

### 限界
- 1 機体（Mac mini）の孤立実行。M4 Max は測らない。C3 全体の step 時間への寄与は別途（#4900）。
- `gemm_tiled_bias_act` 本体のレジスタブロッキング化は未着手（本変更の対象外）。

## 12. db のホスト移設（#4890）

- 変更: 常駐経路は weight 部品を `(0, None)` で呼び、db を GPU に積まない（転置 im2col(g) と縮約カーネルの db 側が消える）。db は token 確認後に上流勾配から `bias_grad_channels_f64`（`(n, p)` 昇順の f64 逐次和・最後に 1 回 `f32`）で作る。
- 数値契約: tolerance・baseline・soft-f64 の bit 一致契約は不変。合成経路と同じ核なので CPU tape と bit 一致し、従来の GPU 縮約とも bit 一致する（NaN はクラス一致）。
- テスト: `crates/backend-cpu/tests/conv2d_backward_resident_parity.rs`（offsets が `(0, None)` であること・従来 db 経路との bit 一致・`-0.0`・非 contiguous 上流）。
- 実測: Mac mini の W0 wall 比較と Metal 実機テストは**未計測・未検証**（本ブランチは Linux でのみ検証）。後続の #4921 で GPU 内訳を実測した（§14）。§9 の見込みは単一スレッドで約 9 ms/conv の短縮。
- 見送り: ホスト db の並列化、明示 flush による GPU との重ね合わせ、`train_chain` の db、dW 縮約の高速化（#4891。判断は §13）。
- なお §2・§4 の db 行は、常駐経路ではホスト縮約に読み替える（`train_chain` は GPU の db を使い続ける）。

## 13. dW 側の soft-f64 縮約の高速化を見送る（#4891）

### 判断
- 実装しない。`gemm_bias_grad_reduce_f32`・`soft_f64.rs`・テスト・tolerance・baseline は変えない。本節の新しい計測はない（既存の記録値だけで判断した）。

### 根拠
- db は §12（#4890）で常駐経路の GPU から外れ、tape の常駐経路で GPU に残る縮約は dW 側（m=N=64）だけになった。dW 側は §9.3 で縮約段の 3〜6%（share_db = 0.97／0.96／0.94 の残り）だった。
- 変更後の conv 逆伝播 gpu_busy の推定（µs。異なる計測ツリーの値の合成で、**推定・未計測**）:

| k | im2col(x)（§8.3） | dW GEMM R4（§11） | R_DW（§9.3） | dX GEMM R4（§11） | col2im（§8.3） | 和 | R_DW の割合 |
|---|---|---|---|---|---|---|---|
| 3 | 561 | 809 | 313 | 763 | 619 | 3065 | 約 10% |
| 5 | 924 | 1326 | 452 | 1296 | 968 | 4966 | 約 9% |
| 7 | 1287 | 1852 | 589 | 1760 | 1319 | 6807 | 約 9% |

- 上界: R_DW をゼロにできても 1 step あたり 313+452+589 = 1354 µs 短縮で、Metal step 132.7 ms（`docs/perf/train-c3-step-breakdown.md` §15.1。本ツリーの変更前の値）の約 1.0%。加算コストを 1/2 にできる場合は約 0.68 ms（約 0.5%）で、ロード帯域の下限ぶんは削れない。
- 参照した規則: `docs/perf/logs/conv-bwd-wait-split-4871/RULE.txt` の規則 2（1 段が gpu_busy の 40% 以上ならその段のカーネル改善を最優先）。R_DW は約 9〜10% で大きく下回る。§8.5 でこの段を最優先としたのは db 側を含む 10 ms の段だったためで、新しい閾値は設けない。
- 数値契約: REQ-2・soft-f64 の bit 一致（`docs/metal-grad-reduction-parity-judgment-decision.md`）・FMA 順は不変。行分割による部分和は結合順を変えるため候補にしない。

### 再検討の条件
- (a) 実測（#4900 など）で dW 側の縮約が conv 逆伝播 gpu_busy の 40% 以上、または step の顕著な割合になった場合。
- (b) `train_chain` の conv の db（m=N·P の直列鎖が残る）や linear の bias 勾配縮約（m＝バッチ行数）が、計測対象の学習のホットパスになった場合。候補は演算列を変えない命令数の削減（同符号・指数差が小さい場合の高速パス、ロードの先読み）で、bit 一致を Mac mini で確かめる。

### 限界
- 1 機体（Mac mini M4）の孤立実行の値で、§9.5 の注意（旧方式の計測ツリー・転置の単発計測）を引き継ぐ。M4 Max は測らない。
- 変更後の内訳は §8.3・§9.3・§11 の合成で、実測していない。

## 14. 常駐経路の GPU 内訳を現行の経路で測り直す（#4921）

### 14.1 手順
- 診断 `conv_backward_wait_diag_tests_4871.rs` の W1／W2 を現行の常駐経路（grad 長 `w_numel`・offsets `(0, None)`・db はホストの `bias_grad_channels_f64`・dW／dX の GEMM は `dw_batch()`／`batch()` が Some なら 1 encode）へ合わせ、5 段（im2col_x／dw_gemm／dw_reduce／dx_gemm／col2im）と host_db に分けた。本番コードは変えていない。
- 規則は計測前に `docs/perf/logs/conv-bwd-wait-split-4921/RULE.txt` として固定した（RULE-4871 は不変）。5 round・別プロセス・偶数 round は逆順・各 round の前後に ps ゲート。機体は Mac mini（Apple M4）のみ。
- 計測ツリーは `env_info` の `rev_stamp_head`（`6ee17159d`）。生ログと集計は `docs/perf/logs/conv-bwd-wait-split-4921/`。

### 14.2 hard 条件
- 機体同定・`.rev-stamp`・W0 の wait 差分 1・タイムスタンプ取得・dX／dW／db の bit 一致と有限・ps ゲート 5 round・全 150 行の充足は成立した。
- 構造検査（診断が実行時に assert）: W2 のラベル列の連結が W1 と一致・W0 の encode 数（5）が W1 の dispatch 数と一致・コマンドバッファ差分 1・バッチ数 1・C3 形でバッチ GEMM 経路。以後、本番の段の構成が変わると診断が落ちる（db を GPU へ戻す・per-call へ戻す・段を足す等）。

### 14.3 結果（µs。5 round の中央値の中央値）

| k | W0 wall | W1 commit_wait | W1 gpu_busy | W1 host_fixed | host_db | W1 wall |
|---|---|---|---|---|---|---|
| 3 | 5008 | 3600 | 3014 | 551 | 553 | 4938 |
| 5 | 6811 | 5446 | 4882 | 561 | 547 | 6800 |
| 7 | 8612 | 7218 | 6656 | 559 | 547 | 8586 |

W2 の段別 gpu_busy（括弧は Σ に占める割合）:

| k | im2col_x | dw_gemm | dw_reduce | dx_gemm | col2im |
|---|---|---|---|---|---|
| 3 | 573（19%） | 813（27%） | 236（8%） | 767（26%） | 613（20%） |
| 5 | 934（19%） | 1333（27%） | 373（8%） | 1268（26%） | 964（20%） |
| 7 | 1301（20%） | 1794（27%） | 514（8%） | 1732（26%） | 1314（20%） |

- dispatch は 5・バッチ 1・autoflush なし。F0／F1 の commit_wait は約 145〜165 µs で、W1 の host_fixed（約 550 µs）の方が大きい（段ごとの同期の床は W2 の host_fixed 250〜560 µs）。
- 転送（upload＋readout＋host_post）の W1 wall に対する比は 0.15／0.11／0.09、host_db は 0.11／0.08／0.06。

### 14.4 解釈
- Σ W2 gpu_busy（3003／4873／6655）は W1 gpu_busy と 1% 以内で一致し、§13 の推定（3065／4966／6807）とも 2〜3% 内。§13 の合成推定は実測と整合した。
- dw_reduce は 8% で、§13 の再検討条件 (a)（40% 以上）に当たらない。§13 の判断（dW 側の soft-f64 縮約の高速化を見送る）を覆す材料はない。
- W0 wall は §8.3（17816／21280／24576）の約 28〜35%、`train-c3-step-breakdown.md` §18.2 の層 B（4.8／6.9／8.3 ms）と同水準（k=3 は +4%、k=5 は −1%、k=7 は +4%）。
- W0 wall の和 20.4 ms は実 step の待ち約 51 ms の 50% 未満のため、RULE の規則 5 により孤立実行は下限・優先順は参考扱い。この閾値は #4871 の経路に対するもので、経路が速くなった今は常に該当する。

### 14.5 次に詰める段の候補（RULE の規則を機械的に適用。起票はしない）
- 規則 1〜3 はどれにも当たらず、規則 4 により k=3／5／7 とも「単独の支配項なし」。比の大きい順は gpu_busy/commit_wait（0.84／0.90／0.92）が他（0.06〜0.15）を大きく上回り、GPU 計算が待ちの大半を占める。
- GPU 側の候補は dw_gemm（27%）と dx_gemm（26%）の合計 53%、続いて im2col_x と col2im の各 19〜20%。いずれも 40% 未満で単独段の改善で支配的になる見込みはない。dW・dX の GEMM を 2 割縮めても W1 wall の約 6〜7%（k=3 で約 0.3 ms）。
- ホスト側は host_db（約 0.55 ms・W1 wall の 6〜11%）と upload（約 0.65 ms・k=3 で 13%）。ホスト db の並列化は §12 で見送り済みで、k=3 で最大 0.5 ms 前後（10%）の見込み。
- どれを実施するかは所有者判断（本件は記録のみ）。

### 14.6 限界
- 1 機体（Mac mini M4）・孤立実行・W2 は段ごとに同期するためキャッシュ・オーバーラップが実運用と異なる（W2 の gpu_busy 和は W1 と一致したが commit_wait の和は一括より大きい）。M4 Max は測らない。
- バッチ GEMM のカーネル（rb4／tiled16）はラベルに出ない。診断は本番と同じ自動選択関数を呼び、bit 一致で担保する。
- host_db は連続入力。非連続の上流の稠密化コストは含まない。

## 15. 順伝播の常駐経路の切り替え口と bias 融合バッチ（#4917）

### 変更
- 切り替え口: `crates/backend-metal/src/conv_forward_resident_runtime.rs`。プロセスワイドの `AtomicBool`（`SeqCst`）で、`MetalBackendOps::conv2d_forward_prefers_resident` が呼び出しごとに読む。**既定は OFF**（`CONV_FORWARD_RESIDENT_DEFAULT_ENABLED = false`。ドリフト検出テストあり）。テスト・A/B 用に `__set_conv_forward_resident_enabled`／`__conv_forward_resident_enabled`（`#[doc(hidden)]`）を置く。環境変数・facade の公開面はない。（当時の記述。現在の既定は ON で、結論は §10.3。）
- bias あり経路のバッチ化: 従来は `(n, co)` ごとの `n = 1` の TN GEMM（C3 形で 1 層 8,192 dispatch）。`(n, g)` の NN をバッチ軸 1 dispatch にし、行方向の bias `bias[g * Cout_g + row]` と任意の ReLU を epilogue へ融合する。新カーネルは `gemm_tiled_strided_batched_bias{,_rb2,_rb4}`。`gemm_rb_body` に `ROW_BIAS` のテンプレート引数を足したが、`ROW_BIAS = false` の既存カーネルの生成コード・引数・数値は不変。
- 計画は `ConvForwardPlan::bias_batch()`（純関数。stride の u32 収容・C の非重複を検査し、通らなければ `None` で従来の `(n, co)` ループへ落とす）。

### dispatch 数（C3 形・1 層）

| 経路 | im2col | GEMM | その他 |
|------|--------|------|--------|
| 変更前の常駐（bias あり） | 1 | 8,192 | なし |
| 変更後の常駐 | 1 | 1（バッチ 64。`MAX_BATCH_PER_DISPATCH` 以下で分割なし） | なし |
| 参考: tape の従来経路 | 1 | 64 | broadcast add 1（op ごとに完了待ち） |

### 数値契約と安全性
- 累積部は既存のバッチ版と同一（TILE 幅・kk 昇順の `fma`・A/B の 0 埋め）。`acc + bias` は tape の broadcast `add` と同じ f32 加算 1 回。tolerance・baseline・REQ-2 判定は不変。
- REQ-8: bias の添字にも手動境界検査（`gi * bias_sg + row < bias_len`。範囲外は書かない）。ホスト側は最初の encode より前に bias 範囲を `check_buffer_args` で検査する。
- 新規 `unsafe` は 0。bias の結線は MT-3（`set_buffer_arg_at`）・MT-2（`set_u32_args`）の監査済みヘルパーだけを使い、既存 `unsafe` ブロックは変更していない。シェーダーの新設と結線の変更は security-auditor の監査対象で、結果は §10.3 の監査記録を参照。

### 検証
- Linux: `conv_forward_model` の単体テスト（全 z 展開と tape 合成のホスト模型 bit 一致・C3 形 k=3/5/7 の dispatch 数・`None` 条件）、`shader_source_evidence`（FMA 順・境界検査・bias 添字検査）。
- Mac mini（M4・単独実行。ps ゲート前後とも通過）: `conv2d_forward_resident_tape_real_device` の 3 件（C3 形 k=3/5/7、特殊値、groups>1）が、スイッチ ON/OFF の tape 出力と `to_bits` で一致し、`conv2d_forward_resident_unchecked` が `Some` を返すことを確認した。既存の `conv2d_forward_device`・`conv2d_backward_resident`・`conv2d_backward_device` の実機テストも通過。
- 未計測: 学習 step の wall・GPU 時間（#4918 が A/B で測る）。完了待ち回数の診断カウンタは取っていない。

### 限界
- 常駐経路では `saved_col` が `None` になり、逆伝播は col を作り直す（#4894 からの仕様）。NoBias 経路のバッチ化と `gemm_tiled_bias_act` 本体のレジスタブロッキングは対象外。
