# 学習ステップ常駐化の内部部品の設計決定記録

イシュー #3217（親 #3216）。学習 1 step を 1 同期のチェーン（#3248）へ近づけるために必要な内部部品のうち、内部 trait `BackendOps`（`crates/tensor-core/src/backend_ops.rs`）へのデフォルトメソッド追加だけで済むものを、実装の前に固める。本記録はコード変更を伴わない（古いコメントの訂正を除く）。後続の実装 issue（#3218〜#3223）は本記録のシグネチャに従う。

## 1. 目的・範囲・非範囲

- 背景: 学習 1 step の同期は Mac mini の Metal で wait 7 回、GB10 の CUDA で 8 回（実測。`docs/perf/train-step-phase-breakdown.md` §18.4・§19.6）。比較相手（candle・burn・PyTorch）は 1 回。現行の backward はホスト Tensor 専用（`crates/autodiff/src/backward.rs`）で、層ごとに同期が入る。
- 範囲: `BackendOps` への次の 4 種の追加だけ。
  - デバイス入出力の MSE（forward・backward）
  - ReLU マスク適用の常駐版
  - dW の GEMM がデバイス入力を受ける入口
  - L2 の d_input をデバイス入出力で計算する版
- 非範囲:
  - `linear_backward_device` のような一括の backward 入口、`backward_impl` でデバイスに勾配を運ぶ機構は作らない（公開形を伴うため #3249・#3251・#3252）。`backward_impl` はホスト専用のまま。
  - CPU の override は #3253 の判断に委ねる。→ #3253 で実装した（`_into` 版を含む。記録は決定記録 `compat-resident-train-step-decision.md` §13）。
- 出典: `docs/backend-metal-command-batching-design.md` §7.3.3 (b)（本記録はその部品分割にあたる）、`docs/inference-chain-single-sync-design.md`（推論チェーンでの `_tracked` 契約の前例）。

## 2. 公開 API に触れない根拠

- `tensor-core` は crates.io 公開済みだが、サポートされる公開面ではない内部クレート（`docs/compat-api-scope.md` §0）。
- facade は `BackendOps` を再エクスポートしない（`crates/facade/src/lib.rs` の REQ-12 節）。デフォルト付きメソッドと `#[non_exhaustive]` enum の追加は SemVer 上も非破壊。
- facade の公開面の検査（`crates/facade/tests/api_surface.rs`）に影響しない。tolerance・FMA 契約・parity baseline も変えない。

## 3. 追加シグネチャ一覧（推奨形・未実装）

以下の名前は推奨形である。実装 issue で変える場合は、その PR で本記録を同時に更新する。

共通方針:

- 非 tracked 版の既定は `BackendError::Unsupported` を返す fail-safe とする（`linear_forward_device`・`binary_elementwise_device` と同じ）。ホストへ黙ってフォールバックすることを禁止する（A08）。
- `_tracked` 版の既定は `token` を無視して非 tracked 版へ委譲する（`linear_forward_device_tracked` と同型）。
- ROCm と未 override のバックエンドは既定（Unsupported）を継承する。
- 入力検証: `out_offset + m*n`・`bias_offset + n`・ビューの `offset + numel` は `checked_mul`／`checked_add` で、driver／encode 呼び出しより前に検査する。shape・rank・device の不一致は型付きエラーにする。カーネル側の手動境界チェックは省略しない（REQ-8。`coding-rust.md`）。

新設する型（`tensor-core`・`backend_ops.rs`）:

```rust
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceMatrixLayout { RowMajor, Transposed }
```

意味: ビューの `shape()` は格納形（行優先）を表す。`Transposed` は「論理オペランドが格納行列の転置」であることを示す。Metal の `MatrixLayout { transposed }` と CUDA の NT／TN 判定に 1 対 1 で写る。

| # | 部品 | シグネチャ（`_tracked` 版は末尾に `token: &DispatchFailureCell` を足した同名 `_tracked`） | 契約 |
|---|---|---|---|
| 1 | MSE forward | `fn mse_loss_device(&self, pred: &DeviceBuffer<f32>, target: &DeviceBuffer<f32>, reduction: MseReduction) -> Result<DeviceBuffer<f32>, BackendError>` | shape `[]`（numel 1）のデバイス常駐スカラーを返す。`numel == 0` は 0.0（既存 `mse_loss` 契約と同じ） |
| 2 | MSE backward | `fn mse_loss_backward_device(&self, pred: &DeviceBuffer<f32>, target: &DeviceBuffer<f32>, scale: f32) -> Result<DeviceBuffer<f32>, BackendError>` | `scale` はホストの `f32` 引数。チェーンでは loss の seed が 1.0 なので `mse_loss_scale(1.0, n, reduction)` をホストで計算でき D2H は要らない（現行 `grad.rs` の `Op::MseLoss` と同じ式で bit も同一）。戻り値は `dPred` のみ。`dTarget` は作らない。**実装での精密化（#3219、1・2 行目共通）**: Metal は `MetalMse::encode_mse_*_tracked`（待たず読み戻さない encode 本体）をホスト入出力版と共有し、同じカーネル・`num_tg`・factor・dispatch 形状で動くため bit 一致する。非 tracked 版はローカル cell で encode → `synchronize` → token 検査、`_tracked` 版は encode のみ（wait 0）。出力は `alloc_zeroed` で確保し pool 再利用では同期しない（OOM フォールバックのみ例外）。u32 上限超過・shape／device 不一致は型付きエラー、`numel == 0` は dispatch せず forward が 0.0・backward が空 shape。**実装での精密化（#3222・CUDA、1・2 行目共通）**: ホスト入出力版と同じ起動ヘルパ（`mse.rs` の `launch_partial_finalize`／`launch_backward`）を共有するため、カーネル・起動構成・縮約順序が同一で bit 一致する。forward の `partial` は `CudaMse` の永続ワークスペース（`MSE_MAX_BLOCKS` 要素。ロックは partial・finalize の 2 起動をまたぎ、プールへ返さない。readback の同期が無いとプール返却が finalize の読み出しと race するため）。出力は `alloc_zeroed`。非 tracked・tracked とも同期しない（ストリーム順序契約。`_tracked` は `token` を使わない明示 override）。**新規 `unsafe` なし**（`mse.rs` の `unsafe {` 数は変更前後で 3 のまま。ホスト版の 3 か所をヘルパへ移設）。`i32::MAX` 超過・shape／device 不一致は driver 前に型付きエラー、`numel == 0` は poison・世代検査のあと forward が 0.0・backward が空 shape |
| 3 | ReLU マスク適用 | `fn relu_backward_mask_device(&self, g: DeviceBufferView<'_>, g_layout: DeviceMatrixLayout, mask_src: DeviceBufferView<'_>) -> Result<DeviceBuffer<f32>, BackendError>` | **乗算ではなく選択**: `out[i] = if mask_src[i] > 0.0 { g[i] } else { +0.0 }`。参照は `grad.rs::elementwise_mul_mask(.., \|v\| v > 0.0)`。mask が NaN なら偽で +0.0。g の NaN／inf は mask が真なら保存する。`g * (m > 0)` 形の乗算は NaN×0 や −x×0（−0.0）で bit がずれるので禁止。出力は論理形の行優先、`mask_src` は行優先。**実装での精密化（#3218）**: `g.shape()` は rank 2 限定（`RankMismatch`）、`mask_src.shape()` は論理形と完全一致（`ShapeMismatch`）。Metal はカーネル `ew_relu_mask_select_f32`（`g`／`out` を `uint` としてビットコピーし NaN payload・−0.0 を保存）で、view 起点は `setBuffer` のバイトオフセットではなく `constant uint&` 引数で渡す（新規 `unsafe` なし）。**#3218 reopen**: Metal は float 比較で正の非正規化数を 0 へ flush する（FTZ）ため、mask を `uint` で読み `bits != 0 && bits <= 0x7F800000` で `> 0.0` と同値に判定する。そのため `offset + numel <= u32::MAX` を要求し、超過は `InvalidArgument`（fail-closed）。非 tracked 版はローカル cell で encode → `synchronize` → token 検査、`_tracked` 版は encode-only。**実装での精密化（#3221・CUDA）**: カーネル `ew_relu_mask_select_f32`（`__float_as_uint`／`__uint_as_float` でビットコピーし NaN payload・−0.0 を保存。`idx < numel` と `gi < numel` の手動境界検査を維持）。view の起点は `CudaStorage::view` のスライスで渡すため offset 引数と u32 上限は無く、`rows`・`cols`・`numel` が `i32` に収まることだけを要求する（超過は `InvalidArgument`）。範囲外で panic する `view` の前に `checked_add` で検査する。`launch_binary_resident` の `unsafe` ブロックを非公開の汎用プリミティブ `launch_binary_resident_with`（末尾に `int` 引数を足せる）へ移して再利用し、**新規 `unsafe` はない**（`elementwise.rs` の `unsafe {` 数は変更前後で同数）。非 tracked・tracked とも同期しない（ストリーム順序契約。`_tracked` は `token` を使わない明示 override。起動エラーは次の同期点で poison／世代検査から観測される）。ftz は NVRTC 既定で無効のため、正の非正規化数の mask は CPU と同じく真になる（実機の確認は #3224。GB10 で C1〈`1e-40` の正の非正規化数マスクを含む〉が 5 run 全 pass し、真になることを確認済み〈`45347ae0a`・2026-10-23〉。記録先は `docs/perf/logs/train-step-resident-parts-parity-3224/README.md`） |
| 4 | dW（bias 縮約つき） | `fn gemm_fp32_strict_into_device(&self, a: DeviceBufferView<'_>, a_layout: DeviceMatrixLayout, b: DeviceBufferView<'_>, b_layout: DeviceMatrixLayout, out: &mut DeviceBuffer<f32>, out_offset: usize, bias: Option<(usize, usize)>) -> Result<bool, BackendError>` | dW = xᵀ @ g では `a` = x の格納（Transposed）、`b` = g（RowMajor）。上書き契約、`out_offset`・`bias` の範囲検査、戻り値 `bias_filled` の意味は既存の `gemm_fp32_strict_into_with_bias_reduce_tracked` と同じ（`Err` のときは weight・bias のどちらも書かれていない）。**実装での精密化（#3220、4・5 行目共通）**: Metal はホスト版と同じ encode 本体（dW は `encode_weight_and_bias_grad_with_offsets`、d_input は `encode_strided_bias_act_prepared_with_c_offset`）と同じ `MatrixLayout`（`layout::matrix_layout_from_device_view`。格納 `[r, c]` の `RowMajor` は `{r, c, ld: c}`、`Transposed` は `{c, r, ld: c, transposed}` で、ホスト版の `classify_2d` と一致）を使うため bit 一致する。view の offset は `setBuffer` のバイトオフセットで渡るので u32 上限は無い。dW は NN/TT（`a_layout == b_layout`）を `Unsupported` で拒否する（ホスト版は `gemm_fp32_strict`〈split-K を含む〉へ落ち、classic strided カーネルとの bit 一致を保証できない。ホスト版が `Unsupported` を返さない理由〈`resident_grad_capability` の汚染防止〉は、呼び出し元が #3251 のチェーンだけで dW が常に TN になる本入口には当てはまらない）。dW の 0 次元も、wait なしで正しく書く方法が無い（ホスト版は `upload_into` で同期する）ため `Unsupported`。検査（device・rank・内側次元・`validate_gemm_bias_write_ranges`）はすべて encode より前。bias 縮約の soft-f64 bit 一致契約は不変。非 tracked 版はローカル cell で encode → `synchronize` → token 検査、`_tracked` 版は encode のみ（wait 0）。**実装での精密化（#3223・CUDA、4・5 行目共通）**: ホスト版 `launch_tiled_f32_tn_into`／`_nt_into` と同じ手順（転置で実体化 → `select_tiled_f32_kernel(0, ..)` → bias 縮約〈TN は `b` を `outer=1, axis=k, inner=n`、NT は `b` の格納を `outer=n, axis=k, inner=1`〉）を、H2D・明示 `synchronize`・プール由来の転置バッファなしで積む（`gemm.rs` の `launch_gemm_dw_device`／`launch_gemm_dinput_device`）。TN は `a_layout = Transposed`・`b_layout = RowMajor`、NT は `a_layout = RowMajor`・`b_layout = Transposed`。NN/TT・0 次元・転置カーネル不可・転置の grid.y 上限超過は `Unsupported`（ホストへ黙示フォールバックしない = A08。0 次元は CUDA なら `zero_fill` で書けるが Metal 版と trait doc の一致を優先し、ホスト版の `k == 0` 時の同期は新入口から到達しない）。**直接 GEMM へ渡すオペランドの cp.async 整列**: `tiled_f32_kernel_kind` の整列ゲートは A の offset しか見ず、既存の呼び出し元は B を常に offset 0（新規 upload か転置で実体化したバッファ）で渡してきた。新入口は任意 offset の view を直接渡す（TN dW の `b`、NT dW の `a`、d_input の RowMajor `b`）ため、offset が 4 要素（16 バイト）の倍数でなければワークスペースの staging スロットへ `copy_from_dtod`（ストリーム順序・bit 不変）してから渡す。4 の倍数なら直接渡し、カーネル選択はホスト版の offset 0 と同一になる（基底確保は 256 バイト整列の前提）。`tiled_f32_kernel_kind` に B の offset を足して classic へ落とす案は、bit 一致の根拠が「ホスト版と同一カーネル」から「classic と pipeline の実測 bit 同一」へ変わり §4 の構造的条件を外れるため採らない。d_input の `w` はホスト版も実 offset を `a_offset` に渡すので staging しない。bias 縮約の元は元の device view をそのまま読む（縮約カーネルはスカラーロードで整列制約がない）。非 tracked・tracked とも同期しない（ストリーム順序契約。`_tracked` は `token` を使わない明示 override。起動エラーは次の同期点で poison／世代検査から観測される）。検査（device・rank・内側次元・`validate_gemm_bias_write_ranges`・各 view の `offset + numel`）はすべて driver 前で、`gemm_device_model.rs` の純関数と `ops.rs` の単体テストで GPU なしでも確認する |
| 5 | d_input | `fn gemm_resident_lhs_device(&self, w: DeviceBufferView<'_>, b: DeviceBufferView<'_>, b_layout: DeviceMatrixLayout) -> Result<DeviceBuffer<f32>, BackendError>` | d_inputᵀ = W @ gᵀ を `[k, m]` で返す（既存 `gemm_resident_lhs` と同じ式・同じ出力形。ただし入出力ともデバイス）。次の部品（前層のマスク）は `g_layout = Transposed` でこの出力を読む。**実装での精密化（#3220）**: `w` は常に `RowMajor`、`b_layout` は `RowMajor`／`Transposed` のどちらも可（ホスト版も全レイアウトで classic strided カーネル）。`p == 0 || r == 0` は空、`q == 0` は全 0 の `[p, r]` を dispatch・wait なしで返す。出力は `alloc_zeroed`（`static_metal_memory`）で確保する。同期・token の扱いは行 4 と同じ。**実装での精密化（#3223・CUDA）**: `b_layout = Transposed`（チェーンの標準。格納 `[r, q]`）はホスト版 NT 分岐と同じく `b` をワークスペースへ転置して `launch_tiled_f32_resident(w, w.offset(), b_std, ..)`、`RowMajor` はホスト版フォールバックと同じカーネルへ `b` を直接渡す（offset が 4 の倍数でなければ行 4 と同じ staging）。`p == 0 \|\| r == 0` は空・`q == 0` は全 0 の `[p, r]` で、dispatch せず `begin_driver_call` で poison・世代を検査したうえで返す |

**#3252 追記（`_into_tracked`。出力先を受け取る版。実装済み）**: 学習チェーンの確保をゼロにするため、表の 1〜3・5 の `_tracked` 版に
出力先 `out: &mut DeviceBuffer<f32>` を取る版を足した（#3205 の `linear_forward_device_into_tracked` と同型。非破壊拡張。内部 trait で公開 API ではない）。

| 名前 | シグネチャ（末尾 `token: &DispatchFailureCell`） | `out` の契約 |
|---|---|---|
| `mse_loss_device_into_tracked` | `(pred, target, reduction, out) -> Result<(), BackendError>` | shape `[]`・numel 1 |
| `mse_loss_backward_device_into_tracked` | `(pred, target, scale, out)` | pred と同 shape |
| `relu_backward_mask_device_into_tracked` | `(g, g_layout, mask_src, out)` | 論理形（行優先） |
| `gemm_resident_lhs_device_into_tracked` | `(w, b, b_layout, out)` | `[k, m]`（既存版の出力形） |

- 既定は `Unsupported`。空形状・退化形状も `Unsupported`（呼び出し元の確保経路へ回す合図。ホストへ黙示フォールバックしない = A08）。
  トークンなしの encode-only 入口は作らない（#3217 記録 §5）。
- `out` のデバイス不一致は `DeviceMismatch`、shape 不一致は `ShapeMismatch`、世代切れは `StaleDeviceGeneration`。いずれも driver 呼び出しより前に検出する。
  `out` の既存内容は読まれず全要素が上書きされる（カーネルが無条件に代入するため。根拠は `docs/compat-resident-train-step-decision.md` §12）。
- **CrossEntropy（mean）の部品（#4363）**: `cross_entropy_loss_device_tracked`（logits `[m, C]`・targets `[m]`〈f32 に符号化したクラス添字〉→ `[]`）・`cross_entropy_loss_backward_device_tracked`（`scale` つき → `[m, C]`）と、それぞれの `_into_tracked`（MSE の `_into` 版と共通なのは、出力バッファの条件〈同一デバイス・現行世代・形状一致・全要素の上書き〉と、既定の `Unsupported` を「確保版を使う」合図とする扱いだけ。空形状〈確保版へ委ねず `Unsupported`〉・backward の `scale` の検証・不正 target の通知は CE 固有で、`tensor-core::backend_ops` の契約と下の「契約変更」の項が正）。既定は `Unsupported`（CPU は #4363、CUDA は #4364、Metal は #4365 で実装〈Metal は確保版 `_tracked` の 2 フックのみ。`_into_tracked` は全部品で未実装のため既定のまま残し、チェーンは部品単位で確保版へ落ちる。CE だけ先行させない〉。ROCm は #4366）。CUDA は専用カーネル（`kernels_cross_entropy.rs`。演算順を CPU 参照へ揃え、forward は 1 ブロックの行順逐次加算）で、`DispatchFailureCell` を使わない（§5 のストリーム順序契約。不正 target はカーネルが NaN を書き、正規経路は `upload_class_targets` のホスト検証とチェーンの事前検証が先に止める）。数値の実測は `compat-gpu-fit-entry-decision.md` §10。forward は `(Σ_s (lse_s − logits[s,t_s])) / m`（max シフト・f32 逐次加算）、backward は `(softmax − onehot)·scale`（scale は `grad::cross_entropy_loss_scale(1.0, m, Mean)` = `1/m`）。部品は添字の復号前に targets が有限・整数・`0 ≤ t < C` であることを検査し（REQ-8。GPU はカーネル内の手動境界チェックを省略しない）、チェーンは CE のとき capture（MSE 専用）を使わない。
- **CrossEntropy 部品の契約変更（所有者承認 2026-11-24。#4364・#4365。実装 PR #4444・#4445 より先に入れる）**: 緩めた条項は 2 つ。(1) 「GPU 実装は失敗をトークンへ登録する」を Metal に限る。CUDA は `DispatchFailureCell` を使わず（§5 のストリーム順序契約）、通常経路の不正ラベルはホスト検証（`upload_class_targets`）とチェーンの事前検証（C = 最終層の幅）が止める。カーネル内の手動境界チェックは省略せず（REQ-8）、違反時は範囲外アクセスをせず forward は loss、backward は該当行の全要素を NaN にする。内部フックを直接呼んだ場合の不正ラベルは型付きエラーでは通知されない（承認: <https://github.com/Fandhe-AI/fandhe-ai/issues/4364#issuecomment-7125569017>）。(2) backward の `scale` は有限であること。非有限（NaN・±inf）は、backward を実装する CPU・CUDA・Metal とも書き込み・encode の前に `InvalidArgument` で拒否する（旧契約は非有限も受け付けた。未実装のバックエンド〈ROCm〉は `scale` を見ずに既定の `Unsupported`）。CPU の検証順序は「デバイス・rank・target 形状・空形状（`Unsupported`）・要素数・target 値・`_into` の出力形状」のあとで書き込みの前（既存の `Err` の優先順位を変えないため最後に置く）。CUDA・Metal は target 値をカーネル内で検査するため、ホストでできる検査（デバイス・形状・空形状・出力形状）のあと、起動・encode の前に拒否する（不正ラベルと同居する呼び出しでは `scale` の拒否が先）。チェーンが渡す `scale` は `1/m`（m >= 1。空バッチは事前に `Unsupported`）で常に有限、通常経路は不変。有限の `scale` の REQ-2 統一複合判定・tolerance・baseline は不変（承認: <https://github.com/Fandhe-AI/fandhe-ai/issues/4365#issuecomment-7125569393>）。
- **CrossEntropy 部品の ROCm（#4366）**: ROCm は 4 フックとも既定の `Unsupported` を継承する（`memory_ops()` が `None` で常駐経路へ到達せず、他の部品も既定のため）。記録は `docs/compat-gpu-fit-entry-decision.md` §10。
- **活性化部品（#4371・#4372。中間層の Sigmoid・Tanh・GELU。末尾の層は #4373 で `g` = dPred〈`RowMajor`〉・`src` = 最終層の forward 出力（GELU は最終層の前活性値 `pre[last]`）として同じ部品を 1 回呼ぶ。ただし `_into_tracked` 対応のバックエンドでは、未確定の部品は初回だけ確保版の成功後に能力プローブとして `_into_tracked` をもう 1 回呼ぶ（同じ結果の再計算。確定後は再利用バッファへの `_into_tracked` 1 回）。ReLU の末尾は同じ要領でマスク部品を `RowMajor` で呼ぶ）**: `activation_forward_device_tracked(act, src, token)`（`out = act(pre)`）・`activation_backward_device_tracked(act, g, g_layout, src, token)`（`out = g * factor(v)`。`src` は種別ごとに異なる。Sigmoid・Tanh は **forward の出力値** `v`（Sigmoid は `v * (1 - v)`、Tanh は `1 - v * v`）、GELU（誤差関数版。#4372）は **前活性値** `x`（`factor = gelu_erf_grad(x)`。出力値から係数を作れないため、チェーンは `pre` を渡す）。`factor` を f32 で確定してから 1 回だけ掛け、FMA 縮約しない）と、それぞれの `_into_tracked`（契約は MSE の `_into` 版と同じ）。`act` は `Activation::{Sigmoid, Tanh, Gelu}` のみで（tanh 近似版は種別選択子を持たず表現できない。決定記録 §9 の #4372 の決定）、`None`・`Relu`・未知の variant は `Unsupported`（`Activation` の epilogue 融合〈`gemm_bias_act`・`linear_forward_device*`〉は Sigmoid／Tanh／Gelu を従来どおり GEMM 前に `Unsupported` で拒否する）。`g` のレイアウトと形状の契約は ReLU マスクと同じ。部品（CPU・CUDA の backward フック）が受け付ける `g` は `RowMajor` と `Transposed` の両方で、常駐学習チェーンが層位置ごとに渡す形は異なる: 中間層は `Transposed`（d_input の出力 `[k, m]` を転置のまま読む。最初の dW の書き込み後に走る）、末尾の層（#4373）は `RowMajor`（dPred `[m, n_last]` を読む。最初の dW の書き込み前に走る）。出力は行優先 `[m, k]`。**forward を実装するバックエンドは backward も実装すること**（中間層の backward の `Unsupported` は最初の dW の後に出て store を poison するため。末尾の層は書き込み前なので poison しない）。部品番号は種別・方向ごとに分け（能力ラッチの汚染防止）、前活性値は専用バッファで保持する（GELU 等で pre を使う拡張に備える）。Graph capture の対象外。既定は `Unsupported`。実装は CPU（`backend-cpu::ops_train_chain_parts`）と CUDA（`backend-cuda` の `ops.rs` と `kernels_elementwise.rs` の `ew_activation_fwd_f32`／`ew_activation_bwd_f32`。既存の二項 elementwise 起動経路を使い、`DispatchFailureCell` は使わない）で、Metal は未実装（`docs/compat-gpu-fit-entry-decision.md` §10 の #4371 記録）。`unsafe` の数は変えていない。
- **LayerNorm 部品（#4387。常駐チェーンのノード列〈`ResidentChainNode`〉の LayerNorm ノード）**: `layer_norm_forward_device_tracked(src, weight, bias, eps, token)`（`src` は行優先 `[rows, hidden]`・統計は行方向。意味論は `BackendOps::layer_norm` と同じ）・`layer_norm_backward_device_tracked(x, weight, g, g_layout, eps, grad, dw_offset, db_offset, token)`（dx を返し、dγ・dβ を `grad` の offset へ**上書き**する。`g` は `RowMajor`・`Transposed` の両方を受け、チェーンは末尾・直後が LayerNorm なら `RowMajor`、直後が Linear なら `Transposed`〈d_input の転置格納〉で渡す。`weight` が無ければ `dw_offset`、β が不要なら `db_offset` は `None`）と、それぞれの `_into_tracked`。数値は `.claude/rules/coding-rust.md` の長軸縮約契約に従う（dγ は要素積を f32 で確定してから f64 蓄積・dβ は要素を直接 f64・行内総和は butterfly 順の f64・最終書き出しは 1 回だけ f32）。検査はすべて書き込み前で、`Err` のとき `out`・`grad` は不変。部品番号は forward・backward で分ける。既定は `Unsupported`。**実装は CPU だけ**（`backend-cpu::ops_train_chain_parts`。Tape と同じ核 `tensor-core::row_norm_ref` を呼び bit 一致。新しい `unsafe` はない）。CUDA・Metal・ROCm は未実装・未実測（`docs/compat-gpu-fit-entry-decision.md` §17 の #4387）。
- **Embedding 部品（#4388。常駐チェーンのノード列の先頭 Embedding ノード）**: `embedding_forward_device_tracked(ids, weight, token)`（`ids` は `[m]` の f32 符号化した行番号、`weight` は行優先 `[V, D]`。戻りは `[m, D]` の行コピーで `Var::embedding` の gather と bit 一致）と `_into_tracked`、`embedding_backward_device_tracked(ids, g, g_layout, target, grad, token)`（`target` は `EmbeddingGradTarget { offset, num_embeddings, padding_idx }`。重み勾配を `grad` の範囲へ**上書き**する。ids の行優先順に `f64` で蓄積して 1 回だけ `f32` へ丸め、`padding_idx` 行は 0。`g` は `RowMajor`・`Transposed` の両方。dx は作らない）。検査（ids の有限・整数・範囲、offset の範囲と overflow、`padding_idx < V`、形状）はすべて書き込み前で、`Err` のとき `out`・`grad` は不変（REQ-8）。ids は `upload_embedding_ids` が範囲と 2^24 上限を検証して置いたハンドルだけを受ける。部品番号は forward だけ（backward は出力バッファを持たない）。既定は `Unsupported`。**実装は CPU だけ**（`backend-cpu::ops_train_chain_parts`。新しい `unsafe` はない）。CUDA・Metal・ROCm は未実装・未実測（`docs/compat-gpu-fit-entry-decision.md` §17 の #4388）。
- **残差加算部品（#4496。常駐チェーンのノード列の `ResidentChainNode::Residual`）**: `residual_add_device_tracked(a, a_layout, b, b_layout, token)`（`a`・`b` は論理形が同じ `[m, n]` の rank 2・`Transposed` は格納 `[n, m]` を転置して読む。戻りは行優先 `[m, n]` で要素ごとに `a + b` を 1 回だけ。FMA 縮約なし）と `_into_tracked`（`out` は行優先 `[m, n]`）。forward の `skip + block` と、skip 元での勾配の合流（`g_R + g_prev`。`g_prev` は直後が Linear なら転置格納）の両方で呼ぶ。CPU は `CpuBackendOps::add`（Tape の `Var::add`・`accumulate` と同じ関数）を呼ぶので bit 一致する。形状・rank・device は書き込み前に検査し、`Err` のとき `out` は不変（REQ-8）。既定は `Unsupported` で CPU だけが実装する。呼び出し側は forward 用と合流用で部品番号（`PART_RES`・`PART_RES_MERGE`）を分けて能力をラッチするため、**forward を実装するバックエンドは合流にも同じ部品が要る**。詳細と実測は `docs/compat-gpu-fit-entry-decision.md` §17 の #4496。
- **系列入力の扱い（#4491。部品は変えない）**: 先頭 Embedding の ids `[B, L]`・先頭 LayerNorm の rank 3 の x `[B, L, d]` は、行優先で `[B*L, d]` と同じメモリ配置であることを使い、チェーンが行空間 `[B*L, d]` へ平坦化して通す（先頭ノードの view の shape だけを平坦化して渡す）。shape 完全一致を要求する MSE 部品へは、所有している `pred`（と再利用する dPred）を `DeviceBuffer::reshape_in_place`（要素数を変えずに shape のメタデータだけ付け替える。tensor-core。`unsafe` なし）で `y` の shape へ付け替えて渡し、dPred は直後に行空間へ戻す。`BackendOps` の部品の契約・シグネチャは変えない。詳細と実測は `docs/compat-gpu-fit-entry-decision.md` §17 の #4491。
- **Conv2d backward 部品（#4381。常駐チェーンのノード列〈`ResidentChainNode`〉の Conv2d ノード）**: `conv2d_backward_weight_device_tracked(input, g, params, grad, (dw_offset, db_offset), token)`（`g` は前活性値についての勾配 `[N, Cout, Hout, Wout]`・行優先。dW と db を `grad` の offset へ**上書き**し、weight の shape は `g`・`input`・`params` から導く）・`conv2d_backward_input_device_tracked(weight, g, input_shape, params, token)`（dX を確保して返す。第 1 層では呼ばない）。ReLU マスクは既存の `relu_backward_mask_device_*` を `[N, C·H·W]` の行優先ビューで流用する。検査はすべて書き込み前で、`Err` のとき `grad` は不変。縮約は `.claude/rules/coding-rust.md` の長軸縮約契約（要素を直接 f64 へ昇格し index 順に加算・最後に 1 回だけ f32）。既定は `Unsupported`。**実装は CPU だけ**（`backend-cpu::ops_train_chain_parts`。Tape と同じ関数と `tensor-core::grad_reduce_ref` の核を呼び bit 一致。新しい `unsafe` はない）。CUDA・Metal・ROCm は未実装・未実測（`docs/compat-gpu-fit-entry-decision.md` §17 の #4381）。
- 呼び出し元 `DeviceParamStore::train_step_device_chain` は `Unsupported` を部品単位で消費し、確保版 `_tracked` へ進む。名前を変えるときは同じ PR で §12 と本節を更新する。

### 3.x 系列平均の部品（#4499）

`BackendOps` に次の 2 つを足した（既定は `Unsupported`・CPU だけ実装・`unsafe` なし。`ResidentChainNode::Mean { dim: 1, keepdim: false }` が MHA 系列チェーン〈`mha_train`〉で呼ぶ）。

| 部品 | シグネチャ | bit 契約（Tape と一致） |
|---|---|---|
| `mean_seq_forward_device_tracked` | `(x: DeviceBufferView /*[B, L, D] 行優先*/, token) -> DeviceBuffer<f32> /*[B, D]*/` | `reduction::sum(x, Some(1))`（`f64` アキュムレータ）の `f32` 結果を `/ L as f32` で 1 回だけ割る（`Var::mean_dims(&[1], false)`） |
| `mean_seq_backward_device_tracked` | `(g: DeviceBufferView /*[B, D] 行優先*/, seq_len: usize, token) -> DeviceBuffer<f32> /*[B, L, D]*/` | `g / L as f32` を L 方向へ複製（`mean_vjp`） |

境界検査（rank・デバイス・ハンドル型・`checked_mul`・0 長・view の範囲）は書き込み前で、違反は型付きエラー。`g` が行優先だけなのは、チェーンの Linear の dX・LayerNorm の dx・dPred がいずれも行優先のため（layout 引数は持たない）。

## 4. bit 一致の基準

| 部品 | bit 一致の比較先 | CPU 参照との関係 |
|---|---|---|
| ReLU マスク | `grad.rs::elementwise_mul_mask`（純粋な選択） | 全バックエンドで bit 一致（NaN はクラス一致） |
| MSE fwd／bwd | 同じバックエンドの既存 `mse_loss`／`mse_loss_backward`（同一カーネル・同一縮約方式） | 既存どおり REQ-2 統一複合判定（縮約順序がバックエンドで違うため） |
| dW | 同じバックエンドの `gemm_fp32_strict_into_with_bias_reduce_tracked`（ホスト入力版） | GEMM は既存契約のまま。bias 縮約は既存の bit 一致契約（CUDA は `double`、Metal は soft-f64）のまま |
| d_input | 同じバックエンドの `gemm_resident_lhs` | 既存契約のまま |
| 活性化 fwd／bwd（Sigmoid・Tanh。#4371。GELU は次行） | 同じデバイスの Tape 参照（`Var::sigmoid`〈ホストの `eval::sigmoid`〉・`Var::tanh`・`grad.rs` の `sigmoid_grad_factor`／`tanh_grad_factor` ＋ `eval::mul`） | CPU は同じ式を写して bit 一致（実測済み）。GPU の Sigmoid は Tape がホスト計算のため bit 一致しない見込みで、成否は実測し、不成立なら REQ-2 統一複合判定（判定は緩めず、外れたら止めて所有者へ） |
| 活性化 GELU（誤差関数版。#4372）の Tape 参照経路 | 順伝播は同じデバイスの `Var::gelu` が呼ぶ `scalar_unary(ScalarUnaryOp::Gelu)`（CUDA は NVRTC カーネル）。逆伝播はホストの `gelu_erf_grad` ＋ `eval::mul`（前活性値 `x` を `src` に渡す） | 順伝播（同一デバイス比較）: CPU の常駐 GELU は同一 CPU の Tape 順伝播と同じ `ScalarUnaryOp::Gelu.apply` を使うため bit 一致。CUDA は同一デバイスの `scalar_unary` と bit 一致（通常値と境界値〈±0・非正規化数・±inf・NaN はクラス一致〉を `activation_device_parity.rs` で検査）。順伝播（CPU–CUDA 間比較）: CUDA の `erff` 実装と CPU 部品は式が異なるため REQ-2 統一複合判定。逆伝播: ホスト参照との bit 一致を先に見て、不一致なら REQ-2 統一複合判定（判定は緩めない）。**CUDA の合否の運用（所有者判断 2026-11-26）**: 判定の切り替えは**構成ごと**に行う。どれかの実機（RTX 3060）で bit 不一致を記録した構成は、機材を問わず REQ-2 統一複合判定で判定する。不一致を記録していない構成は bit 一致を既定にする（backend-cuda の GELU backward 部品テストは RTX 3060 で 0/33000 の bit 一致だったため bit 一致のまま。GB10 は未実測）。#4369・#4371 と同じ方針（未実測の構成は bit 一致を既定とし、実機で不一致を記録した構成だけ REQ-2 判定へ切り替える）。tolerance は変えない |
| Conv2d forward（#4380。`conv2d_forward_device_tracked`） | 同じデバイスの Tape 経路 `grad.rs::conv2d_with_fallback` の合成（im2col → `gemm_batched` → `[1, Cout, 1, 1]` へ reshape した bias の `add` →（Relu）`relu`） | CPU は同じ関数（`CpuBackendOps::im2col`／`gemm_batched`／`add`／`relu`）を同じ順で呼ぶため bit 一致（`backend-cpu/tests/conv2d_device_parity.rs`・facade の `resident_conv_forward_tests_4380` で実測）。CUDA・Metal・ROCm は未実装（既定の `Unsupported`。所有者判断待ち。`compat-gpu-fit-entry-decision.md` §17） |
| Conv2d backward（#4381。`conv2d_backward_weight_device_tracked`〈dW・db を勾配連結バッファの offset へ上書き〉・`conv2d_backward_input_device_tracked`〈dX〉） | 同じデバイスの Tape の `Op::Conv2d` VJP（`grad.rs`。`im2col`／`col2im`／`gemm_batched_fp32_strict` と N 軸・bias の f64 縮約） | CPU は同じ関数を同じ順で呼び、縮約の核は `tensor-core::grad_reduce_ref`（Tape と共有）のため bit 一致（`backend-cpu/tests/conv2d_backward_device_parity.rs`・facade の `train_step_chain_conv_tests_4381` で実測）。CUDA・Metal・ROCm は未実装（既定の `Unsupported`。所有者判断待ち。`compat-gpu-fit-entry-decision.md` §17） |
| MaxPool2d forward／backward（#4384。`max_pool2d_forward_device_tracked`〈値だけを返し索引は持たない〉・`max_pool2d_backward_device_tracked`〈入力と g から dX を確保。索引は入力から再計算〉） | 同じデバイスの Tape 経路（forward は `ops.max_pool2d`、backward は `grad.rs` の `Op::MaxPool2d` VJP の `scatter(.., Add)`） | CPU は同じ関数（`CpuBackendOps::max_pool2d`・`scatter`）を同じ順で呼び bit 一致（`backend-cpu/tests/max_pool2d_device_parity.rs`・facade の `train_step_chain_maxpool_tests_4384` で実測）。CUDA・Metal・ROCm は未実装（既定の `Unsupported`。U3・M3。`compat-gpu-fit-entry-decision.md` §17 の #4384） |
| Flatten と Flatten 境界の Linear（#4385。専用部品なし。Flatten は `DeviceBuffer::reshape_in_place` による shape だけの付け替えで、直後の Linear の入力 shape `[N, F]` に吸収する。d_input は `gemm_resident_lhs_device_tracked(g [m, n], W [k, n], Transposed)` の行優先 `[m, k]`） | 同じデバイスの Tape 経路（`Var::flatten`〈metadata だけの reshape〉→ `matmul` → `add` → `relu`。d_input は `matmul_vjp` の `da` が呼ぶ NT 核） | CPU は同じ NT 核を同じ形で呼び bit 一致（facade の `train_step_chain_flatten_tests_4385` で実測）。GPU（U・M 系）は metadata-only の reshape と行優先 d_input の 2 点に従う。CUDA・Metal・ROCm の Conv2d 部品が未実装のため GPU の同一デバイス比較は未成立（`compat-gpu-fit-entry-decision.md` §17 の #4385） |
| MultiheadAttention forward（#4389。`multihead_attention_forward_device_tracked`） | 同じデバイスの Tape 経路 `MultiheadAttentionVars::forward` の合成（q・k・v 射影の `gemm` → bias の `add` → head 分割 → q へ `1/sqrt(Dh)` の `mul` → `gemm_batched`〈`k^T`〉→ 最終軸 `softmax` → `gemm_batched`〈`v`〉→ head 結合 → out 射影） | CPU は同じ関数（`CpuBackendOps::gemm`／`add`／`mul`／`gemm_batched`／`softmax`）を同じ順で呼ぶため bit 一致（`backend-cpu/tests/mha_device_parity.rs` で実測）。CUDA・Metal・ROCm は未実装（既定の `Unsupported`。所有者判断待ち。`compat-gpu-fit-entry-decision.md` §17） |
| MultiheadAttention backward（#4390。`multihead_attention_backward_device_tracked`） | 同じデバイスの Tape 経路の逆伝播（`MultiheadAttentionVars::forward` を `mse_loss` まで繋ぎ `DeviceParamStore::backward` で逆伝播したもの。out 射影 → head 結合の逆 → `gemm_batched_fp32_strict`〈`weights`・`v`〉→ `softmax` の VJP → `gemm_batched_fp32_strict`〈`q`・`k^T`〉→ scale の `mul` → q・k・v 射影の VJP〈`gemm_fp32_strict`・bias の f64 行縮約〉。`dx` は `((dv + dk) + dq)`） | CPU は Tape が呼ぶ関数と数値核（`tensor-core::attention_grad_ref`）を同じ順で呼ぶため bit 一致（`backend-cpu/tests/mha_backward_device_parity.rs` で実測。部品単体・チェーン単位とも）。中間値は forward と同じ関数で再計算する。CUDA・Metal・ROCm は未実装（既定の `Unsupported`。所有者判断待ち。`compat-gpu-fit-entry-decision.md` §17） |

- bit 同一を構造的に保つ条件:
  - ホスト版と同じカーネル・同じカーネル選択入力を使う。Metal は `dispatch_strided_bias_act_prepared` 系に同じ `MatrixLayout` を渡す。CUDA は NT／TN 判定、`transpose_smem_f32` による実体化、`select_tiled_f32_kernel` の選択入力（転置実体化先は offset 0）をホスト版と揃える。
  - 転置の実体化はコピーなので bit は変わらない。
  - stride 読みの別カーネルへ差し替えると REQ-2 判定にしか落ちない（`docs/matmul-vjp-zero-copy-decision.md` §4.4）ため採らない。
- 検証方法:
  - CI で実行できる単体テスト: 既定メソッドの `Unsupported`・`_tracked` の委譲を `backend_ops.rs` の既存テスト（`linear_forward_device_default_is_unsupported` 等）と同型で書く。
  - 実機テスト（`#[ignore]`）は `to_bits()` 一致で判定し、NaN は両者 `is_nan()` のクラス一致とする。形状は m=64 の MLP 形状と端数形状、入力は NaN／inf を含める。#3224 で Mac mini と GB10 について RULE.txt・5 run・`.rev-stamp` つきで記録する。記録先は `docs/perf/logs/train-step-resident-parts-parity-3224/`（規則と手順は固定済み。Mac mini は 2026-10-23 に `e62cce21b` で実測済みで Metal M1〜M5 x 5 run 全 pass〈開発機試走で出た正の非正規化数マスクの不一致〈FTZ〉は #3218 でビット判定へ修正済み〉。GB10 は 2026-10-23 に `45347ae0a` で実測し、C1〜C4 x 5 run は全 pass、C5 は対照 assert〈ホスト版が D2H を数える前提〉が readback 先読み既定 ON〈#3227〉と食い違い 5 run とも 2/4 fail。新版の判定 assert は通過。その後 PR #3557 で D2H の計数を `readback_with` へ集約し、`b6579c3f5` で再計測した結果は C1〜C5 x 5 run 全 pass（`gb10-r2/`。C5 は 4/4 pass）。詳細は記録先 README「不一致」）。
  - tolerance・baseline は変えない。

## 5. 失敗トークン（`_tracked`）

- Metal:
  - encode-only の dispatch は `MetalContext::encode` と同じロック区間で `token` を登録する（`sgd_step_device_tracked`・`linear_forward_device_tracked` と同じ）。
  - 新設部品の非 tracked 版は、ローカルの `DispatchFailureCell` で encode → `synchronize` → `token.is_set()` 検査を行う同期する安全版とする（`docs/backend-metal-command-batching-design.md` §7.5.1）。encode-only は `_tracked` 版だけにし、トークンなし encode-only の入口（fail-open）を新たに作らない。
- CUDA:
  - ストリーム順序契約により `token` は使わない。トレイト doc の更新漏れを防ぐため、機能的に同一な明示 override を置く（`gemm_fp32_strict_into_tracked` と同じ判断）。
  - 内部同期をなくすと launch エラーは次の同期点で既存の poison／世代検査（`context_cache`）から観測される。これは `linear_forward_device` と同じ契約。
- Metal の CE（#4365。backward の非有限 `scale` は同期的に `InvalidArgument` で先に拒否され、不正 target と同居しても encode・token 通知は起きない。§3 の契約変更・`backend-metal-command-batching-design.md` §7.8）: 不正 target（有限・整数・`0 <= t < C` を外れるもの）は `encode` のコマンドバッファ失敗では検出できないため、カーネルが `status` バッファへ 1 を書き（出力は NaN）、同期完了時に `MetalContext::encode_with_status` が読んで**当該トークンだけ**へ `InvalidArgument` を登録する（`docs/backend-metal-command-batching-design.md` §7.8）。`_tracked` 自体は `Ok` を返す（encode のみ）。正規経路は `upload_class_targets` とチェーンの事前検証が先に止め、カーネル検査は多層防御。
- CrossEntropy 部品（#4363〜）の失敗通知は上記を Metal に限る。CUDA はトークンを使わない前提で、不正ラベルはホスト検証・チェーン事前検証が止め、カーネル内は NaN 化の多層防御（§3 の CrossEntropy 契約変更。承認 <https://github.com/Fandhe-AI/fandhe-ai/issues/4364#issuecomment-7125569017>）。
- 呼び出し元: チェーン（#3251・#3252）は常に `_tracked` 版を呼び、`DeviceParamStore` の `failure_token` を渡す。`step()` 冒頭の検査と `check_not_poisoned` による遅延検出がそのまま効く。

## 6. CUDA の dW 内の明示同期（設計判断 A）

- 現状: `CudaGemm` の `launch_tiled_f32_nt_into`／`launch_tiled_f32_tn_into`（`crates/backend-cuda/src/gemm.rs`）は、`transpose_to_pooled` の戻り値 `PooledCudaHandle` を関数末尾で drop する。drop で即座に（ストリーム順序なしで）プールへ返すため、GEMM がまだ読んでいる間に再利用される race を避ける目的で、関数内で `stream.synchronize()` している。
- 比較した案:
  - (i) 現状維持: 1 同期の目標に反する。
  - (ii) `launch_tiled_f32_resident_nt` と同じくハンドルを呼び出し元へ返し次の同期点まで保持する: `BackendOps` のシグネチャで CUDA 固有の型を運べないため不採用。
  - (iii) **永続ワークスペース（推奨）**: ordinal 単位のオブジェクトに grow-only の転置用ワークスペースを持たせ、同じストリーム上で再利用する。次の呼び出しの転置書き込みは前の GEMM の読み出しよりストリーム順で後になるので、ホスト同期なしで race しない。
  - (iv) stride 読みの NT／TN カーネルを新設して転置を不要にする: bit 一致を保証できないため不採用。
- (iii) の成立条件（#3223 で確認する）:
  - そのオブジェクトの launch が単一ストリームに限られる。
  - スレッド間共有では既存のロックの下で使う。
  - ワークスペースをプール（`PooledCudaHandle`）へ返さない。拡張時の旧領域はストリーム順序つきの解放（cudarc の `CudaSlice` の drop）に任せる。
  - 確保は safe API（例: `alloc_zeros`）で済み、新規 `unsafe` が要らない。
- 条件のどれかが成り立たなければ明示同期を残し、理由を記録する（#3223 の受け入れ条件どおり）。
- **#3223 の採用結果: 案 (iii) が成立した**（`CudaGemm::device_workspace`。`CudaMse::partial_workspace` と同型）。条件の確認:
  1. 単一ストリーム: `CudaGemm` の起動は `self.stream` に限られる。`cached_gemm` は `ContextKey` ごとに 1 インスタンス（`device.stream()`）で、`cached_gemm_auto`／MMA 系は別インスタンスでワークスペースを共有しない。bias 縮約は `validate_bias_target` の `Arc::ptr_eq` で同一ストリームを担保済み。
  2. スレッド間共有: ワークスペースの `Mutex` を、staging コピー・転置・GEMM・bias 縮約の起動をすべて積み終えるまで保持する（poison は型付きエラー）。
  3. プールへ返さない: 確保は safe API の `stream.alloc_zeros`（プール非経由）で、grow-only。
  4. 新規 `unsafe` なし（§8 項目 1 参照）。
- 旧領域の解放: cudarc 0.19.8 の `CudaSlice::Drop` は `has_async_alloc` が真ならストリーム順序つきの `free_async`（GB10 は真）、偽なら `stream.synchronize()` のあと `free_sync` を行う。したがって**同期が出うるのは非 async-alloc 環境でワークスペースを拡張したときだけ**で、定常状態のチェーンでは確保ゼロ・同期ゼロ（受け入れ条件「残す同期の理由を記録」への回答）。graph capture 中に拡張が要る場合は確保がグラフに記録されてしまうため `Unsupported` で fail-closed にする（拡張が不要なら capture 中でも積める）。
- ホスト版 `launch_tiled_f32_{nt,tn}_into` の明示 `synchronize()` は**変更しない**（プール由来の転置バッファと H2D バッファを関数内で drop するため必要。ワークスペース化でこれを外す最適化は #3223 の範囲外）。ホスト版の同期・H2D は診断カウンタ（`diag_count_stream_sync`／`diag_count_h2d`）で計数し、新入口が 0 であることとの対比を `gemm_device_input_diag_tests_3223.rs` で実機確認する。
- `k == 0` 分岐の `zero_fill` 後の `synchronize()` もストリーム順序の memset なので同じ理由で外せる。d_input の device 版の転置実体化にも同じワークスペースを使う。

## 7. 古い記述の訂正記録

「CUDA／Metal は `gemm_fp32_strict_into` 未対応」という記述は #1212・#1479 時点のもので、現在は実態と合わない。実装の所在:

| バックエンド | 実装 |
|---|---|
| CPU | `backend-cpu::ops` の `gemm_fp32_strict_into` |
| CUDA | `backend-cuda::ops` の `gemm_fp32_strict_into`（#1559） |
| Metal | `backend-metal::ops` の `gemm_fp32_strict_into_impl`（#1555） |

- facade テスト `crates/facade/tests/device_param_store_backend_parity.rs::assert_grad_readout_contract` の期待も CUDA・Metal で `Some` になっている。
- 訂正した箇所（いずれもコメント・文書のみでロジック不変）:
  - `crates/autodiff/src/optim/device_store.rs` の `step()` ② 更新フェーズ・graph capture 分岐・`fill_resident_weight_grad` の probe 理由・テスト `resident_grads_to_host_is_unsupported_on_backend_without_gemm_into` の doc。`any_resident` はバックエンド種別ではなく、今回の backward で resident 書き込みが 1 件でも成功したかで決まる。`false` になるのは `Op::LinearResident` を経由しないモデルや、AMP・distributed の合成 `Gradients`（`resident_fingerprint = None`）など。
  - `docs/backend-cuda-graph-step-capture-design.md` の F2 行・スコープ外整理。F2 の結論（capture は update 区間に限る）は不変。§5.1 は 2026-09-09 の実測履歴のため書き換えず、時点注記を追加した。

## 8. 所有者確認が要る項目

1. CUDA の新規 `unsafe` ブロック（#3221・#3223）。**#3221（ReLU マスク）は新規 `unsafe` なしで成立した**（上記 §3 行 3）。**#3222（MSE）も新規 `unsafe` なしで成立した**（上記 §3 行 1・2）。**#3223（dW／d_input の GEMM）も新規 `unsafe` なしで成立した**（`crates/backend-cuda/src/{gemm,ops,memory,reduce}.rs` の `unsafe {` 数は変更前後で 28／0／5／12 のまま。`transpose_to_pooled` の起動ブロックを `CudaArg`／`CudaArgMut` を受ける `launch_transpose_f32_into` へ移設して再利用し、`launch_bias_reduce` の `src` を `CudaArg` へ一般化した。移設した `unsafe` 周辺は security-auditor の監査対象）。推奨形は、既存の launch ヘルパ（unary／binary resident 系・`transpose_smem_f32`・tiled GEMM の launch）の引数をホストスライスからデバイスビューへ一般化して再利用し、`unsafe` ブロックを増やさないこと。マスク選択用の新カーネルも既存の汎用 launch ヘルパへ op を足す形を第一候補にする。新しい `unsafe` が避けられないと分かった時点で実装を止め、security-auditor の監査記録をつけて所有者へ戻す。
2. `dTarget` をデバイスで出す必要が生じた場合は、公開形の問題として #3249 で扱う。
3. 範囲外の追跡: `device_store.rs` の `step_adam_impl` 内コメントは `adam_step_device` を「CUDA／Metal の既定実装（未実装のまま維持）」と書くが、実際は両バックエンドとも実装済み。主題が別のため本 issue では直さない。起票はユーザー承認後（`out-of-scope-tracking.md`）。

## 9. 補足

- 新規 `unsafe`・依存追加・公開 API の追加は本 issue にない。
- ROCm は既定の Unsupported を継承するので影響なし。
