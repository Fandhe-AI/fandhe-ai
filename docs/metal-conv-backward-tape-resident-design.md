# Metal の conv の逆伝播（tape 経路）を GPU 常駐にする設計記録

イシュー #4850（親 #4844）。根拠は `docs/perf/train-c3-step-breakdown.md` §10.3 と PR #4843。

## 0. 状態・スコープ

- 設計記録のみ。コード・tolerance・REQ-2 判定・公開面は変更しない。
- 対象は内部クレート間の設計判断で、元に戻せる。依存追加・新規 `unsafe`・新規シェーダーは前提にしない。
- 実機（Metal）は未検証。Linux で確認できたのは静的な読解までで、実測値は書かない。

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
- `crates/autodiff/src/` に小モジュール（例 `conv_backward_resident.rs`）。関数は `conv2d_backward_resident(ops, input, weight, upstream, params, want_bias) -> Result<Option<ConvGrads>, AutodiffError>`。`Ok(None)` は未対応（能力なし・encode 前の `Unsupported`）を表し、呼び出し元が従来合成へ落とす。処理は次の順。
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

第 2 段以降（記録のみ）: Mac mini での C3 実測、効果次第の案 2 への昇格、dx 不要時の省略、GB10 実測後の CUDA 有効化。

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

## 7. 入力・重みの upload を順伝播の device buffer で省けるか（#4873 の調査）

結論: 再利用できる device buffer は無く、upload 3 本（入力・重み・上流）は残す（再利用 0 本・残す 3 本）。

| operand | 再利用できない理由 |
|---|---|
| 入力 x | Metal は `BackendOps::conv2d` を持たず、`Var::conv2d` は `conv2d_with_fallback`（`crates/autodiff/src/grad.rs`）で host の `im2col` → `gemm_batched` へ落ちる。`MetalIm2col::run_im2col_f32`（`crates/backend-metal/src/im2col.rs`）の `input_buf` は関数内ローカルで、host `Vec` を返して破棄される |
| 重み w | `gemm_batched` の重み行列も host API の内部で都合 upload され、返却時に破棄される。`DeviceParamStore` の常駐重みは `Op::ResidentLeaf`／`Op::LinearResident` 専用で、`Op::Conv2d` の weight は host の通常葉 |
| 上流 g | 下流の VJP が host で作る値で、順伝播に対応物が無い |

持ち越しを阻む制約:

- tape の値は host `Tensor` で、`Tape` は `Send` を保つ（`DeviceBuffer` は持てない。`ResidentResolver` と同じ理由）。
- 値の同一性は不変 `Arc<Storage>` で成り立つが、キーに生存性（`Weak` か一意 id。生アドレスは禁止）が要り、`Storage` が非公開のため tensor-core への hook 追加になる。

将来やるなら: 順伝播の im2col・gemm を device 経路にして buffer を backend 側 stash が所有し、identity キーで引く。miss は現行と同じ upload にし、encode 後の失敗は fail-closed のままにする。効果は §14.3 の upload 2.9% のうち入力・重みの 2 本分に限られる（実測は #4874）。

固定テスト: `crates/backend-cpu/tests/conv2d_backward_resident_parity.rs::resident_uploads_every_operand_each_call_and_tracks_replaced_values`（毎回 3 回 upload・値の差し替えに出力が追従）。
