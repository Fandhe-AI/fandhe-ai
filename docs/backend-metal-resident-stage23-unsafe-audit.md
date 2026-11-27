# Metal 段階 2・3 の常駐起動の実装前 `unsafe` 監査記録（イシュー #4511）

親 #4488（Metal で段階 2・3 の常駐部品を作る）の先頭の子 issue（M0）。後続の M1 以降（#4513 Conv2d forward・#4514 Conv2d backward・#4515 MaxPool2d・#4516 LayerNorm・#4517 Embedding・#4518／#4519 MHA forward／backward・#4522 Sigmoid／Tanh／GELU）は、本記録が挙げる `unsafe` の範囲内で実装する。範囲の承認は #4512（owner:human）で行う。形式は `docs/gpu-linalg-kernel-launch-unsafe-audit.md`（#3134）に倣う。

## 1. 状態

| 項目 | 内容 |
|------|------|
| 承認状態 | **所有者が条件 7 項付きで承認済み（2026-11-27。§12）**。MT-3 の新設、§4.4 の推奨 (a)、§5 の推奨 案 2、MT-4〜MT-18 の流用・置換・新設シェーダーが対象 |
| 監査の種類 | **実装前の監査記録**。対象 SHA は `origin/main` `0328d8d5d`。以降の行番号は同 SHA の `crates/backend-metal/src`・`crates/tensor-core/src` を読んで確認した |
| 変更範囲 | docs のみ。コード・`Cargo.toml`／`Cargo.lock`・tolerance・baseline・閾値・`docs/spec/` は変更しない。依存追加なし |
| security-auditor の監査 | **実施済み（2026-11-27。指摘と対応は §11.1）**。総評は条件付き承認で、静的突合のみ。MT-16・MT-17 の `gemm.rs` と im2col の MSL 本体は未読（「未検証」）。これは承認ではなく、承認は #4512 で所有者が行う。§11.3 の自己点検は監査の代替ではない |
| 未検証 | aarch64-apple-darwin のクロスビルド、Mac mini 実機での実行。後続の M 系 issue と #4520 で検証する。Linux 上では MSL をコンパイルできない |
| 後続 PR の義務 | 各 `// SAFETY:` コメントに本記録の行 ID（`MT-n`）を引用する。PR ごとに security-auditor の再監査を受け、結果で本記録を更新する |

## 2. 行 ID の名前空間

- `MT-1`（`set_buffer_arg`）・`MT-2`（`set_u32_args`／`set_u32_arg`）は `docs/gpu-linalg-kernel-launch-unsafe-audit.md` §3 の既存定義で、`encoder_args.rs:18-35` も ID だけで引用している。本記録は**参照するだけで再定義しない**
- 本記録の行は **`MT-3` から連番**にする。`docs/` で `MT-3` 以降を使う記述は本記録が初めて（`grep -n "MT-[0-9]" docs/*.md` で確認）。CUDA 側の兄弟 #4500 の記録が採番する場合は接頭辞を変えて衝突を避ける

## 3. 対象範囲

### 3.1 フックからの導出

`crates/tensor-core/src/backend_ops.rs` の段階 2・3 フック（既定は `Unsupported`）から、Metal が実装する起動を 1 起動 1 行に分解した。

| フック（行） | 担当 | 備考 |
|--------------|------|------|
| `conv2d_forward_device_tracked`（4478） | #4513 | weight・bias は `DeviceBufferView` |
| `conv2d_backward_weight_device_tracked`（4512）・`conv2d_backward_input_device_tracked`（4531） | #4514 | dW・db は勾配連結バッファ `grad` の offset へ上書き |
| `max_pool2d_forward_device_tracked`（4561）・`max_pool2d_backward_device_tracked`（4581） | #4515 | backward は `input`・`g` が view |
| `layer_norm_forward_*`（4897・4913）・`layer_norm_backward_*`（4944・4965） | #4516 | γ・β・dγ・dβ が view／offset |
| `embedding_forward_*`（4998・5011）・`embedding_backward_device_tracked`（5086） | #4517 | weight が view、勾配は `grad` の offset |
| `multihead_attention_forward/backward_device_tracked`（4613・4641） | #4518・#4519 | softmax・softmax VJP・head 分割・GEMM の合成 |
| `activation_forward/backward_*`（4817〜4869） | #4522 | Sigmoid・Tanh・GELU |

範囲外: `residual_add_device_tracked`／`_into_tracked`（5041・5057）は #4488 の分解に無い。Metal 実装の追跡先は main へ申し送る（本記録では起票しない）。ROCm も範囲外。

### 3.2 既存の `unsafe`（変更前の数）

`grep -c "unsafe {" crates/backend-metal/src/<file>` を `0328d8d5d` で実行した値。

| ファイル | 件数 | 備考 |
|----------|------|------|
| `encoder_args.rs` | 2 | MT-1・MT-2 の実体 |
| `cross_entropy.rs` | 0 | 段階 1 の CE。`encoder_args` だけで結線。新規 `unsafe` 0（`cross_entropy.rs:12-13`・`scale.to_bits()` を u32 で渡し MSL 側で `as_type<float>`〈`:201`〉） |
| `im2col.rs` | 4 | `encode_im2col_dispatch`（`:229`）・`encode_col2im_dispatch`（`:263`）。バッファ 2＋`Im2colDims` 構造体の `setBytes` |
| `pooling.rs` | 6 | max／avg／adaptive の 3 関数（`:258`・`:294`・`:320`）。`PoolDims` 構造体の `setBytes` |
| `layer_norm.rs` | 2 | `encode_layer_norm_dispatch`（`:212`）。f32 の `eps`・`inv_n` と i32 の `has_weight`・`has_bias` を個別 index へ `setBytes` |
| `softmax.rs` | 2 | `encode_softmax_dispatch`（`:219`） |
| `norm_backward.rs` | 8 | `layer_norm_bwd_dx_f32`・`layer_norm_bwd_dwdb_f32` を含む |
| `gather_scatter.rs` | 6 | `gather_f32`・`scatter_add_f32` ほか |
| `gemm.rs` | 20 | byte offset 付き経路（`:5675-5678`・`:5783-5784`・`:5941-5942` ほか） |
| `elementwise.rs` | 12 | 二項・単項。`ew_relu_mask_select_f32` は `encoder_args` のみ（`:630-640`） |

## 4. 起動ごとの監査表

### 4.1 結線の区分

- (i) 既存 MT-1／MT-2 だけで結線する（新規・変更 0）
- (ii) 既存のインライン `unsafe`（またはその呼び出し関数）を**コードを変えずに**流用する。ただし生存前提が変わる（4.3）
- (iii) 既存ブロックを変更する、または共有ヘルパーへ移設・一般化する
- (iv) 新設

### 4.2 表

「ブロック増減」は `unsafe {` の数。スカラー型の列に MT-2（4 バイト `constant uint&`）の範囲外かどうかを書く。

| ID | 起動（担当） | カーネル | 区分 | ブロック増減 | スカラー・特記 |
|----|--------------|----------|------|-------------|-----------------|
| MT-3 | offset 付きバッファ結線（#4516・#4517・#4515・#4514 ほか。§5） | （共通ヘルパー `encoder_args::set_buffer_arg_at`） | (iv) 新設 | **+1**（`setBuffer_offset_atIndex` の offset ≠ 0 版） | `set_buffer_arg`（MT-1）は変更しない |
| MT-4 | Conv2d forward・dW の im2col（#4513・#4514） | `im2col_f32`（`im2col.rs:229`） | (ii) | 0 | `Im2colDims`（19×u32）の構造体 `setBytes`＝MT-2 の範囲外。既存ブロックを流用 |
| MT-5 | Conv2d d_input の col2im（#4514） | `col2im_f32`（`im2col.rs:263`） | (ii) | 0 | MT-4 と同じ |
| MT-6 | MaxPool2d forward（#4515） | `max_pool2d_f32`（`pooling.rs:258`） | (ii) | 0 | `PoolDims`（18×u32）の構造体 `setBytes`。argmax 用 `MetalIndexBuffer` も `resources` へ |
| MT-7 | MaxPool2d backward（#4515） | 新設シェーダー（`pooling.metal` に backward は無い。forward 系 3 カーネルのみ）。argmax を再計算する方式 | (i)（シェーダー新設。`unsafe` なし） | 0 | スカラーは全て u32。`PoolDims` の代わりに MT-2 で個別に渡す。`input`・`g` は view で MT-3 を使う |
| MT-8 | LayerNorm forward（#4516） | `layer_norm_f32`（`layer_norm.rs:212`） | (iii)（結線の offset 引数化。5 節）＋MT-3 | 0（既存ブロックの変更 1。`layer_norm.rs:235-238` の offset 0 リテラルを引数へ） | f32（`eps`・`inv_n`）・i32（`has_weight`・`has_bias`）は MT-2 の範囲外。`x`・`w`・`b` は view（offset ≠ 0 になりうる）。既存の結線は offset 0 固定のため、MT-3 の新設だけでは足りない |
| MT-9 | LayerNorm backward の dx（#4516） | `layer_norm_bwd_dx_f32`（`norm_backward.rs`） | (iii)（結線の offset 引数化。5 節）＋MT-3 | 0（既存ブロックの変更 1） | γ が view。dx は新規確保。`norm_backward.rs` の結線も offset 0 固定かを実装時に読んで確認し、固定なら同じ扱い |
| MT-10 | LayerNorm backward の dγ・dβ（#4516） | `layer_norm_bwd_dwdb_f32` | (iii)（結線の offset 引数化。5 節）＋MT-3 | 0（既存ブロックの変更 1） | 書き込み先が `grad` の offset（MT-3 の書き込み側）。MT-9 と同じ確認が要る |
| MT-11 | MHA の softmax forward（#4518） | `softmax_f32_*`（`softmax.rs:219`） | (ii) | 0 | u32 のみだが既存インラインを流用 |
| MT-12 | MHA の softmax VJP（#4519） | 新設シェーダー | (i)（`unsafe` なし） | 0 | スカラーは u32 のみ |
| MT-13 | Embedding forward（#4517） | `gather_f32`（`gather_scatter.rs`） | (iii)（結線の offset 引数化。5 節）＋MT-3 | 0（既存ブロックの変更 1。`gather_scatter.rs:334-337` の offset 0 リテラルを引数へ） | `shapes` は `setBytes` ではなく `shapes_buf: &MetalIndexBuffer`（`gather_scatter.rs:321`）を `setBuffer_offset_atIndex` で結線する（`:337`）。即時複製されるスカラーと違い GPU 完了まで保持が必要なため、`shapes_buf` は `index_buf` と並べて `resources` へ渡す（L1 の対象）。**監査の条件**: `shapes_buf` は `constant uint*`（`gather_scatter.metal:331`）で O5 の対象。**不正 id の扱いが未解決**: `gather_f32` は不正 id（負値や範囲外）で黙って `return` し、出力を初期値のままにして status を書かない（`gather_scatter.metal:350-353`）。id がデバイス上にあるとホストは書き込み前に検査できず、§10 A04 の「検査は書き込みより前」は成立しない。実装 PR（#4517）で次のいずれかを確定する: 出力をゼロ確保し不正 id をゼロ行として許容する（CPU 契約が `Err` なら契約違反）／status 付きの新カーネルにする（このとき MT-13 は (iii) ではなく (iv)）／ホスト検査可能な経路に限定する。`gather_f32` の `thread ulong coords[GS_MAX_RANK]` は `rank > GS_MAX_RANK` や `dim >= rank` でスタックを超えて書くため、ホストが検査済みかを実装時に確認する（推測）。スカラー 3 つ（`rank`・`dim`・`numel`）は `setBytes` の u32。weight が view |
| MT-14 | Embedding backward（#4517） | 決定的な順序の f64 蓄積カーネル（新設）。既存 `scatter_add_f32` の加算順が CPU 契約に合うかは**未確認**で、実装時にカーネルを読んで判断する | (i)（合わなければ新設シェーダー。`unsafe` なし）＋MT-3 | 0 | 書き込み先が `grad` の offset。**監査の条件**: 重複 id の行で競合しない担当割り（行・列所有）にする。不正 id の扱いは MT-13 と同じ（§11.1 の最重要の見落とし） |
| MT-15 | Sigmoid／Tanh／GELU の fwd・bwd（#4522） | 新設シェーダー（`ew_relu_mask_select_f32` と同型） | (i) | 0 | u32 引数。view 起点は offset 引数で渡す前例あり（`elementwise.rs:624`） |
| MT-16 | Conv・MHA の GEMM（dW・d_input・projection・QKᵀ・AV） | `gemm.rs` の byte offset 付き経路（`:5675`・`:5941` ほか）・strided 経路 | (ii) | 0 | 既に a／b／bias／c の byte offset を持つ。追加の変更なし |
| MT-17 | Conv の bias 勾配縮約（#4514） | `gemm_bias_grad_reduce_f32`（`gemm.rs:5783` 付近） | (ii) | 0 | `bias_offset` を持つ |
| MT-18 | MHA の head 分割・結合（#4518） | strided GEMM（ld・offset）で表せるかを実装時に確かめる。表せなければ copy／permute の新設シェーダー | (ii) または (i) | 0 | 未確認。表せない場合のみ新設行 |

増減の合計: **新設 `unsafe` は MT-3 の 1 ブロックのみ（推奨案の場合）**。ただし MT-8〜MT-10・MT-13 は既存の `setBuffer_offset_atIndex(…, 0, i)` が offset 0 固定のため、MT-3 の新設だけでは非ゼロ offset に対応できない。**既存ブロックの変更は 4 件（`layer_norm.rs`・`norm_backward.rs` の `run_layer_norm_backward_f32` の 2 つの `dispatch_sync` クロージャ・`gather_scatter.rs` の `encode_*_dispatch`。ブロック数は不変で offset 引数の追加のみ。ホスト経路の呼び出し元は offset 0 を渡す）**。この変更は区分 (iii) として承認対象で、変更後の SAFETY コメントと既存の `layer_norm`・`gather` 系テストの再確認が要る。共有ヘルパーの一般化は 0（4.4 の (c) を採らない場合）。

### 4.3 生存前提の変更（MT-4〜MT-13 共通。監査対象）

im2col・pooling・layer_norm・softmax・norm_backward・gather_scatter のインライン `// SAFETY:` は、いずれも「バッファは呼び出し元 `ctx.dispatch_sync` が完了するまで生存する」を前提に書かれている（例: `im2col.rs:238-241`・`layer_norm.rs:230-233`）。常駐経路は `MetalContext::encode`／`encode_with_status`（`context.rs:489`・`:511`）で積み、`resources` で retain する方式で、関数スコープの完了が保証されない。つまり**ブロック数が増えなくても SAFETY の前提が変わる**。

不変条件:

- (L1) 結線する全 `MtlBuffer`（入力・出力・view の元バッファ・`status`・プールの一時バッファ・`MetalIndexBuffer`）を、漏れなく `resources` へ渡す。1 つでも漏れると、解放済みバッファへの GPU アクセスになる
- (L2) 流用するインラインの `// SAFETY:` コメントの前提文言を「`dispatch_sync` 完了まで」から「`resources` による retain」へ更新し、行 ID（MT-4〜MT-13）を引用する
- (L3) カーネルが検出する失敗（不正 ids 等）は `encode_with_status` の `status` から `token` へ登録する（段階 1 の CE と同じ。`cross_entropy.rs:158-169`）
- (L4)（監査で追加）常駐経路で scratch を関数ローカルのプールバッファで確保する場合、返却の GPU 完了までの繰り延べ（`pool.rs:345-363`）が encode 経路でも成立していることを実装時に確認する。Metal 既定の `commandBuffer()`（`context.rs:558`）は束縛リソースを保持するので L1 は二重防御になっていると思われる（推測）が、L1 を緩める理由にはならない
- 監査の補足: `encode_with_status` は `status` 本体をバッチへ移し、クロージャへは retain 済みの `raw` を渡す（`context.rs:511-535`）ため、`status` を `resources` へ渡す必要はない。逆に `shapes_buf`・`index_buf`・`idx_buf` は `MetalIndexBuffer` で `MetalBuffer` と型が違い、`resources: &[&MtlBuffer]` へ `.raw()` で変換して渡し忘れやすい。`encoder_args.rs:10-12` のモジュール doc は `dispatch_sync` 前提と書き、同 `:23-25` の SAFETY は `encode` も含むため、MT-3 追加時にモジュール doc を直す

この要点が、記録間の「新規 `unsafe` が要る」と「数を変えない」の食い違いを解く（§7）。

### 4.4 スカラー結線の選択肢（MT-4〜MT-6・MT-8 の構造体・非 u32 スカラー）

| 案 | 内容 | 評価 |
|----|------|------|
| (a) 推奨 | インラインブロックを残し、`encode_*_dispatch` を常駐経路からも呼ぶ | 変更ゼロ。MSL 契約・既存の `*_dims_size_matches_msl_struct` テスト（`im2col_model.rs`・`pooling_model.rs`）を維持。ブロック数は不変 |
| (b) | CE の前例のように、f32 を `to_bits()` の u32 で渡し MSL を `as_type<float>` に変える | ホスト経路と共有する MSL を変えるため bit 同一性・既存テストへの影響が大きい。見送り |
| (c) | `repr(C)` の全 u32 構造体だけを受ける共有ヘルパー（非公開 trait で型を限定）へ移設する | ブロックは純減するが、新しい行として承認対象になる。型限定の仕組みと `size_of` の一致検査を不変条件に含める必要があり、本ツリーの目的に対して過大。見送り |

推奨は (a)。**承認済み（2026-11-27。§12）**。

## 5. offset 結線の要否

`set_buffer_arg`（MT-1）は offset 0 固定（`encoder_args.rs:34`）。連結パラメータの view や `grad` の offset を扱うフックのうち、offset 0 固定のカーネルに当たるものを列挙する。LayerNorm・Embedding の既存 `encode_*_dispatch` も offset 0 を直接書いて結線している（`layer_norm.rs:235-238`・`gather_scatter.rs:334-337`）ため、MT-3 を新設しても既存関数がそれを使わない限り view・`grad` の offset は渡せない。採用方法は次のとおり: **常駐経路から呼ぶ既存 `encode_*_dispatch` へ offset 引数を足して offset 0 リテラルを置換する（区分 (iii)。ブロック数は不変）か、常駐専用の `encode_*_resident` を別に設けて MT-3 で結線する（新設ブロックが増える）かを #4516・#4517 で選ぶ。前者を推奨**。

**監査による差し替え（2026-11-27）**: (iii) の 4 件は、既存インライン `setBuffer_offset_atIndex` を MT-3 の呼び出しに置換する（検査と unsafe が 1 か所に集約され、正味のブロック数は純減）。インラインのまま生の `usize` offset を引数化することは、SAFETY の前提（「offset 0 は常に有効」）が呼び出し元全員の検査へ移るため採らない。(iii) の 4 件は `norm_backward.rs` では `run_layer_norm_backward_f32` の 2 つの `dispatch_sync` クロージャ内のインライン結線で、`encode_*` 関数ではない。常駐化には `encode_*` への切り出しリファクタが要り「引数追加のみ」より差分が大きい。rmsnorm（`:205`・`:214`）と共有ヘルパー（`:445`・`:452`）は範囲外で、共有ヘルパーを変えるなら再承認が要る。MT-3 は案 2 を支持するが、シグネチャは `&MtlBuffer` ではなく `&MetalBuffer`（論理長 `len` を持つ型）と `MetalIndexBuffer`、要素オフセット・必要要素数・要素サイズ（4 または 8）を受け、検査をヘルパー内に持って `Result` を返す形にする。`Pooled` バッファは capacity ≥ 論理長（`buffer.rs:30-47`）のため、検査の基準は `MTLBuffer.length` ではなく論理長でなければならない。案 1 は、既存の `layer_norm_f32`・`gather_f32` がホスト経路と共有で bit 同一性に影響し、`uint` 演算が混じると wraparound で境界検査を迂回され得る（`elementwise.metal:154-155` の注記）ため勧めない。新設シェーダーで u32 offset と end を使うのは許容するが添字は `ulong` にし、MT-3 と案 1 の混在は審査面が増えるため、案 1 にする行は PR で理由を書く。

| 対象 | 既に offset を扱う経路 | offset 0 固定のカーネルに当たる箇所 |
|------|------------------------|--------------------------------------|
| Conv の weight・bias・dW・db | `gemm.rs` の byte offset 経路（MT-16・MT-17） | なし |
| MHA の projection 重み | 同上 | なし |
| LayerNorm の γ・β（forward・backward 読み出し）と dγ・dβ（書き込み） | なし | MT-8・MT-9・MT-10 |
| Embedding の weight 読み出しと勾配書き込み | なし | MT-13・MT-14 |
| MaxPool2d backward の `input`・`g` の view | なし | MT-7（新設シェーダー） |
| 活性化の `g`・`mask_src` の view | `ew_relu_mask_select_f32` は offset 引数 | MT-15（同型で足りる） |

3 案の比較:

1. **カーネルに u32 の offset と end 境界の引数を足す**（前例は `ew_relu_mask_select_f32`）。`unsafe` の変更は 0。ただしホスト経路と共有する既存 MSL（`layer_norm_f32`・`gather_f32` ほか）の引数を変えるため、既存のソース検査テストと bit 同一性への影響があり、`offset + numel <= u32::MAX` の制約が加わる
2. **byte offset を受ける兄弟ヘルパー `set_buffer_arg_at`（MT-3）を `encoder_args` に足す**。MT-1 は変更しない。新しい行として承認対象になる。前例は `adam.rs:277`・`gemm.rs:5675`（byte offset 付き `setBuffer`）
3. **`set_buffer_arg` 自体を変える**。既存の呼び出し元（linalg・rnn_cell・sort・CE・relu mask など）が全て再監査の対象になる。見送り

**推奨は案 2（MT-3）。承認済み（2026-11-27。§12）**。新規 `unsafe` は 1 ブロックで、新しい承認単位はここだけ。新設シェーダー（MT-7・MT-12・MT-14・MT-15）は新規に引数を設計できるので、view 起点を u32 の offset 引数で渡す案 1 を使い、MT-3 を使わなくてもよい（実装担当が行ごとに選び、PR で記録する）。

MT-3 の不変条件:

- (O1) byte 換算は `offset_elems.checked_mul(size_of::<f32>())` で行い、桁あふれは型付きエラー
- (O2) `offset_elems + 必要要素数 <= buffer の要素数` を `checked_add` で encode より前に検査する
- (O3) offset は 4 バイト（f32／u32 の型整列）の倍数。ベクトルロード（`float4` 等）を使うカーネルは 16 バイト整列が要るため、対象カーネルが `device const float*` を `float4` で読んでいないかを実装時にカーネルを読んで確かめる（本記録では未確認。`layer_norm_f32` の引数は `device const float*`〈`layer_norm.metal:906-908`〉）
- (O3')（監査で追加）offset は対象カーネルのポインタ型の整列の倍数とする（f32・u32・int は 4 バイト、`ulong` は 8 バイト、`float4` は 16 バイト）。`layer_norm_bwd_dx_f32` の `mean_out`／`rstd_out` は `device ulong*`（`norm_backward.metal:731-732`）、`layer_norm_bwd_dwdb_f32` の `mean_in`／`rstd_in` も `device ulong*`（`:819-820`）で 8 バイト整列が要る。MT-3 は要素サイズを引数に取り、不一致を `Err` にする。監査で grep した範囲（layer_norm・norm_backward・gather_scatter・softmax・pooling・im2col の各 `.metal`）にベクトルロードは無かった（`layer_norm.metal:159` はコメントのみ）が、実装時の再確認は残す
- (O4) 新設シェーダーは手動境界検査（`gid < numel`・view の `offset + idx < end`、添字は `ulong`）を維持する。既存カーネル（`layer_norm_f32`・`layer_norm_bwd_*`・`gather_f32`）は view 終端を受け取らず（例: `layer_norm_bwd_dx_f32` は `w[idx]`・`dy[row_base+idx]` を `rows`／`hidden` だけで境界検査する。`norm_backward.metal:726-805`）、O2 のホスト検査が view 範囲の唯一の防御となる。これを MT-8〜MT-10・MT-13 の承認条件とする（監査で差し替え。旧: 「ホスト側の検査があることを理由に外さない」）
- (O5) `constant` アドレス空間のバッファには使わない（offset 整列の要件が `device` と異なるため。対象はいずれも `device` 宣言）。`shapes`（`constant uint*`）には offset ≠ 0 を使わないことを MT-3 で型として強制する。macOS の constant の整列要件が 256 バイトという記憶は**推測（要確認）**
- (O6)（監査で追加）出力範囲同士、および出力範囲と入力 view の範囲が重なる場合は `Err` とする（dγ・dβ が同じ `grad` を指す場合を含む）。`device` ポインタが別名になる読み書きの競合を防ぐ
- (O7)（監査で追加）検査は `Result` エラーとし、`debug_assert` に依存しない。MT-3 は `&MetalBuffer`／`MetalIndexBuffer` を受け、論理長 `len` を基準に O1・O2 をヘルパー内で検査する

## 6. 個別承認の対象（#4512 へ）

| 項目 | 内容 | 新設しない場合の代替 |
|------|------|----------------------|
| MT-3 の新設（+1 ブロック） | offset 付き結線の兄弟ヘルパー | 案 1（既存カーネルの引数を足す）。ホスト経路と共有する MSL の変更と bit 同一性の再確認が要る |
| 生存前提の変更（4.3。MT-4〜MT-13） | ブロック数は不変だが `dispatch_sync` から `resources` retain へ前提が変わる | `dispatch_sync` を使う（常駐チェーンの同期回数が増え、GPU fit の目的に反する） |
| 新設シェーダー（MT-7・MT-12・MT-14・MT-15。MT-18 は条件付き） | `unsafe` は増やさず MT-1／MT-2（と MT-3）で結線する | 既存カーネルの流用（MaxPool backward・softmax VJP・活性化には該当カーネルが無い） |

## 7. 記録間の不整合の整理

- `docs/compat-gpu-fit-entry-decision.md` の LayerNorm・Embedding の記述（761 行・776 行付近。#4380・#4387・#4388）は「デバイス入出力で起動するには新しい `unsafe` の起動ブロックが要る」と書く。これは CUDA のホスト専用 launch 経路（`unsafe` の `launch`）を前提にした記述で、同 §14 の「新規 `unsafe` は security-auditor の監査と所有者確認へ戻す」に従って実装を見送った記録である
- `docs/train-step-resident-parts-design.md` §8 項目 1 は、CUDA の一般化で `unsafe` 数が変わらず成立した前例（#3221〜#3223。155〜156 行付近）を挙げる
- **Metal での確定**: 本記録の 4.2 のとおり、新規 `unsafe` が要るのは MT-3（+1）だけで、それ以外は既存ブロックの流用・MT-8〜MT-10・MT-13 の既存ブロックの offset 引数化（変更 4 件・ブロック数は不変）か新設シェーダー（`unsafe` なし）。ただし流用でも生存前提が変わる（4.3）ため「数を変えない」ことは「監査が不要」を意味しない。Metal の LayerNorm・Embedding の「新規 `unsafe` が要る」は、MT-3（offset 結線）の分だけが該当する
- 元の 2 つの doc は書き換えない

## 8. REQ-8 とバリア・早期 return

確認できた範囲だけを書く（断定しない）。

- `im2col_f32`・`col2im_f32` は `gid >= dims.numel` で早期 return（`im2col.metal:271-272`・`:309-310`）。`pooling.metal:52` は同方式を明記
- `gather_f32`・`scatter_add_f32` ほかは `gid >= numel(_out)` の早期 return（`gather_scatter.metal:338`・`:375`・`:438`・`:494`）
- `layer_norm_bwd_dx_f32`／`layer_norm_bwd_dwdb_f32` は `norm_backward.metal:708`・`:827` に `return;` があり、dx は `row >= rows` の persistent ループ（同 `:52`）。早期 return の位置がバリアや `simd` 集計より前で一様かは、監査で確認した（下記「監査による更新」）
- `grep` では `layer_norm.metal`・`norm_backward.metal`・`gather_scatter.metal` に `threadgroup_barrier`／`simdgroup_barrier` の呼び出しは見つからなかった。`softmax.metal` は 2 行ヒットしたが、コメントか呼び出しかは未確認（バリアがあるなら早期 return が全スレッドで一様であることを実装時に確認する）
- **監査による更新（2026-11-27。main `1d46c7d33` で確認）**: `layer_norm_bwd_dx_f32` は早期 return を持たず、永続ループ（`for (row = tg_id; row < rows; row += grid_size)`。`norm_backward.metal:738`）は threadgroup で一様で、`simd_shuffle_xor` はループ内で全レーンが通り、バリアは無い（tg 幅 32 が前提。ホスト検査 `norm_backward.rs:118-130`・起動 `:241`）。`layer_norm_bwd_dwdb_f32`・`rmsnorm_bwd_dw_f32` の `return`（`:708`・`:827`）は `col >= hidden` でループや縮約より前にあり、shuffle・バリアを含まない。`layer_norm_f32`（`layer_norm.metal:905`〜）は早期 return なしの同型の永続ループ。softmax（`softmax.metal:138`・`:240`）の `simdgroup_barrier` は実際の呼び出しで、直前に早期 return は無く範囲外レーンは `valid` フラグでゲートされる（`:131-136`）。`gather_f32`（`gather_scatter.metal:338`）は `gid >= numel` の早期 return で、縮約・バリアが無いため問題なし。
- 新設シェーダー（MT-7・MT-12・MT-14・MT-15）は、設計時の要件として次を満たす: `gid >= numel` 型の手動境界検査を維持し、view の読み出しは `offset + idx < end` を検査する（`ew_relu_mask_select_f32` の `g_end`／`mask_end` と同型。`elementwise.metal:161-175`）

## 9. 申し送り（残リスク）

| 項目 | 状態 | 追跡 |
|------|------|------|
| aarch64-apple-darwin クロスビルド・Mac mini 実機での実行 | 未検証 | 各 M 系 issue・#4520 |
| view の offset と整列（O3）・ベクトルロードの有無 | 未確認 | MT-3 を使う各 issue（#4514〜#4517） |
| `u32`／`isize::MAX` の上限（形状・要素数・offset） | 実装時にホストで検査 | 各 M 系 issue |
| `scatter_add_f32` の加算順が CPU 契約に合うか | 未確認 | #4517 |
| MHA の head 分割・結合が strided GEMM で表せるか | 未確認 | #4518 |
| 範囲外の `residual_add_device_tracked` の Metal 実装 | 追跡先なし | main の判断 |
| MT-3・生存前提の変更の承認 | 承認済み（2026-11-27。§12） | #4512 |
| 不正 id（デバイス上）の扱い（MT-13・MT-14。§11.1） | 未確定 | #4517・#4515 の実装 PR |

## 10. OWASP 対応

- A03（インジェクション）: 外部由来の次元・ids・offset は FFI の前にホストで検証する（`checked_add`／`checked_mul`・u32 上限・`isize::MAX`）。MSL のソースは定数文字列（`include_str!`）で、利用者の入力を連結しない
- A04（安全でない設計）: 検査は書き込みより前に置き、`Err` のとき出力と `grad` を変えない（fail-closed）。grid 0 は起動しない
- A06（脆弱なコンポーネント）: 依存の追加・更新なし
- A08（データ整合性）: カーネルが検出した失敗は `status` から `token` へ登録する。新設・変更する `unsafe` は security-auditor の監査と #4512 の承認を通す。本記録は承認状態を事実以上に書かない

## 11. 監査結果

### 11.1 security-auditor（2026-11-27）

実施済み。対象は main `1d46c7d33`（本記録の基準は `0328d8d5d`。以降の行番号は監査側が main 上で確認した値）。総評は**条件付き承認**で、静的突合のみ（実機・MSL コンパイルは未確認）。MT-3 の新設自体は妥当だが、不変条件 O1〜O5 は不足しており、最も重い穴は (1) (iii) の 4 件は offset 引数の追加ではなく MT-3 への置換にすべきこと、(2) デバイス上の id を使う経路（Embedding・MaxPool）ではホスト検査が効かないこと、の 2 つ。これは承認ではなく、承認は #4512 で所有者が行う。MT-16・MT-17 の `gemm.rs` と im2col の MSL 本体は読んでおらず「未検証」。

#### 行 ID ごとの判定

| ID | 判定 | 条件・理由 |
|---|---|---|
| MT-3 | 条件付き OK | O1〜O7 を満たす形に限る。シグネチャは `&MetalBuffer` を受けて検査をヘルパー内に持つ（§5 の差し替え） |
| MT-4／MT-5 | 条件付き OK | L1。`input`・`out` に加え一時 col バッファも `resources` へ。`Im2colDims` の `setBytes`（`im2col.rs:253`・`:279`）は即時複製で生存前提の対象外 |
| MT-6 | 条件付き OK | L1。`idx_buf`（`MetalIndexBuffer`）と `out`・`x` を漏れなく渡す。`pooling.rs:272` 付近の SAFETY 文言を更新 |
| MT-7 | 条件付き OK | 下記 新設シェーダーの条件 (a)(b)。入力要素ごとに窓を逆引きする gather 型にして競合を避ける |
| MT-8 | 条件付き OK | (iii) は MT-3 への置換（§5）。`w`・`b` は `has_weight = 0` のダミーでも結線するなら `resources` へ |
| MT-9 | 条件付き OK | mean・rstd の scratch が 2 起動で共有されるため、両方の `resources` に入れる |
| MT-10 | 条件付き OK | `dw`・`db` が同一 `grad` 内の別 offset になる場合、範囲の非重複（O6）を要する |
| MT-11 | 条件付き OK | MHA では hidden＝系列長。onepass の `SOFTMAX_ONEPASS_MAX_HIDDEN = 4096`（`softmax.metal:57`）超過時に twopass へ振り分ける既存経路と、tg 幅 32 の検査（`softmax.rs:85-90`）を維持する |
| MT-12 | 条件付き OK | 下記 (c)。行方向の集計を持つなら、早期 return は行単位（threadgroup 一様）に限る |
| MT-13 | 条件付き OK | 不正 id の扱いが未解決（下記「見落とし」1）。`shapes_buf` は `constant uint*` で O5 の対象。`shapes_buf`・`index_buf` は L1 |
| MT-14 | 条件付き OK | 重複 id の行で競合しない担当割り（行・列所有）にする。id 検査は MT-13 と同じ |
| MT-15 | OK | `elementwise.metal:161-175` と同型で `idx < numel` と view 終端の両方を維持する。添字は `ulong` |
| MT-16／MT-17 | 未検証 | `gemm.rs` を読んでいない。記録どおり既存の byte offset 経路の流用なら変更なし |
| MT-18 | 条件付き OK | strided GEMM で表せなければ新設。そのときは MT-12 と同じ条件 |

#### MT-3・offset 結線方針への意見

案 2（MT-3 新設）を支持する（形は §5 の「監査による差し替え」）。不変条件は O1・O2（方向は妥当。基準を `MetalBuffer::len()` の論理長と明記し、必要要素数は書き込み側にも適用）、O3→O3'（要素サイズ・ポインタ型の整列）、O4（差し替え）、O5（妥当）、O6・O7（追加）に更新した（§5）。

#### 新設シェーダーの条件

- (a) MT-7: 競合しない構成にする。backward を「出力窓から入力へ書き戻す scatter」にすると重なる窓（stride < kernel）で競合する。入力要素ごとに窓を逆引きする gather 型にする。
- (b) MT-7: 入力 view と `g` の view で、`offset + idx < end` を `ulong` 添字で検査する。
- (c) MT-12・MT-18: 行縮約に `simd_shuffle` や barrier を使うなら、早期 return は行単位（threadgroup 一様）に限る。要素単位の `gid >= numel` return を縮約より前に置くと shuffle のレーンが欠ける。範囲外レーンは softmax の `valid` と同じく中立値で参加させる。
- (d) 永続ループの `grid_size` は 1 以上をホストが保証する。0 だと無限ループ（GPU ハング）になる。`rows == 0` は §10 の「grid 0 は起動しない」で閉じるが、`grid_size` 自体の下限は書かれていなかった。
- (e) `gather_f32` の `thread ulong coords[GS_MAX_RANK]` は `rank > GS_MAX_RANK` や `dim >= rank` でスタックを超えて書く。ホストが検査済みかは未確認（推測）で、MT-13 の実装時に確認する。

#### 記録が見落としていた点

1. **デバイス上の id が不正なときの扱い（最重要）**: MT-13 の行（§4.2）に反映。MT-14 の backward でも同じ。id がホスト上にあるフックなら問題は小さい。#4517 実装時に確定する。
2. **保持の依存先**: 常駐経路の scratch（`mean_buf`・`rstd_buf`・`dw_buf`・`db_buf`）は関数ローカルのプールバッファで、返却は GPU 完了まで繰り延べられる（`pool.rs:345-363`）。encode 経路がこの繰り延べの前提を満たしているかは未確認（L4 として §4.3 に反映）。
3. **ドキュメントのずれ**: `encoder_args.rs:10-12` のモジュール doc（§4.3 に反映）。
4. **retain 漏れが起きやすい場所**: `status` は不要、`shapes_buf`・`index_buf`・`idx_buf` は型違いで渡し忘れやすい（§4.3 に反映）。
5. **事実の訂正**: 「`norm_backward.rs` の 2 関数」は、実際は `run_layer_norm_backward_f32`（`:274`）の dx 用と dwdb 用の 2 つの `dispatch_sync` クロージャ内のインライン結線（§4.2 の合計行に反映）。
6. **§3.2 の件数**: im2col 4・pooling 6・layer_norm 2・softmax 2・norm_backward 8・gather_scatter 6 は main 上で一致した。

#### 要確認（書き換えず残す）

- 監査報告の `norm_backward.rs` の行番号に内部の食い違いがある（`run_layer_norm_backward_f32` の dx 用 `:334`・`:343`、dwdb 用 `:389`・`:398` と、`dispatch_sync` クロージャの `:330`・`:385`）。クロージャ自体は関数名で特定し、行番号は実装 PR で確認する。
- macOS の `constant` アドレス空間の offset 整列が 256 バイトという点（監査の記憶によるもので、推測）。
- encode 経路が scratch の返却繰り延べ（`pool.rs:345-363`）の前提を満たすか（L4）。
- Metal 既定の `commandBuffer()`（`context.rs:558`）が束縛リソースを保持するか（推測）。
- 本記録の行番号は `0328d8d5d` 基準、監査側の行番号は main `1d46c7d33` 基準。数行のずれがありうるため実装 PR で再確認する。
- `scatter_add_f32` の加算順が CPU 契約に合うか・MHA の head 分割が strided GEMM で表せるか（監査の範囲外。§9 のまま）。

#### 承認時の条件の候補（所有者判断）

**以下は監査が提案する候補であり、所有者が承認した、という記録ではない**。承認と条件の確定は #4512 で所有者が行う。

1. MT-3 は `&MetalBuffer`／`MetalIndexBuffer` を受け、検査（O1・O2・O3'・O6・O7）をヘルパー内に持つ。生の `&MtlBuffer` と byte offset を受ける版は作らない。
2. (iii) の 4 件はインライン offset 引数化ではなく MT-3 への置換とする。結果として unsafe ブロックの純増は 0 以下になる。
3. 生存前提の変更を承認する条件は、L1〜L4 と、SAFETY コメントに行 ID を引用することの 2 点。
4. 不正 id の扱いは、#4517・#4515 の実装 PR で次のいずれかを事前に確定する: 出力をゼロ確保する／status 付きの新カーネルにする／ホスト検査可能な経路に限定する。決定記録へ反映し、CPU 契約との差異があれば所有者へ戻す。
5. 新設シェーダーは上記の (a)〜(d) を満たす。
6. MSL の既存カーネルの引数・挙動を変えない。変える場合は再承認とする。
7. aarch64-apple-darwin のクロスビルド、Mac mini 実機検証、PR ごとの security-auditor 再監査を前提とする。MT-16・MT-17 は PR で `gemm.rs` を読む監査を受ける。

### 11.3 作成者の自己点検（監査ではない）

- `unsafe {` の件数は 3.2 のとおり `0328d8d5d` で実測した
- 4.2 で「(ii) 流用」とした行は、既存の `encode_*_dispatch` が `&MetalBuffer` を受けて `ctx.dispatch_sync` のクロージャ内で呼ばれていることを `im2col.rs`・`pooling.rs`・`layer_norm.rs`・`softmax.rs` で読んで確認した。`norm_backward.rs`・`gather_scatter.rs` は `unsafe` の行番号だけを確認しており、結線の内訳（index・型）は**実装時に読み直す必要がある**
- 4.2 の MT-14・MT-18 は未確認事項を含む。実装担当が確定した時点で本記録を更新する

## 12. 所有者の承認（2026-11-27）

出典: #4512 の承認コメント（https://github.com/Fandhe-AI/fandhe-ai/issues/4512#issuecomment-7220294444）。チャットでの回答「条件 7 項を付けて承認」による。

MT-3 の新設と、MT-4〜MT-18 の既存ブロックの流用・置換・新設シェーダーを、次の条件付きで承認した。承認した範囲が #4513〜#4519・#4522 の実装の上限となる。

1. MT-3 は `&MetalBuffer`／`MetalIndexBuffer` を受け、論理長 `len` を基準に範囲（O1・O2）・整列（O3'）・重なり（O6）の検査をヘルパー内で行い、`Result` で拒否する（O7）。生の `&MtlBuffer` と byte offset を受ける版は作らない
2. 既存のインライン結線 4 件（区分 (iii)）は、offset 引数の追加ではなく MT-3 の呼び出しへ置き換える（unsafe ブロックの純増は 0 以下）
3. 生存前提の変更（`dispatch_sync` 完了まで → `resources` への retain）は、§4.3 の L1〜L4 を満たし、SAFETY コメントに行 ID を引用する
4. 不正な Embedding id の扱い（出力のゼロ確保／status 付きの新カーネル／ホストで検査できる経路への限定）は、#4517・#4515 の実装 PR の前に確定して決定記録へ反映する。CPU 契約と差がある場合は所有者へ戻す
5. 新設シェーダーは §11.1 の (a)〜(d)（競合しない担当割り・`ulong` 添字の境界検査・threadgroup 一様な早期 return・`grid_size` ≥ 1）を満たす
6. 既存 MSL カーネルの引数・挙動は変えない。変える場合は再承認
7. aarch64-apple-darwin のクロスビルド、Mac mini 実機での検証（#4520）、PR ごとの security-auditor 再監査を前提とする。MT-16・MT-17 は PR で `gemm.rs` を読む監査を受ける

## 13. #4513（Conv2d forward）の実装結果

対象は `MetalBackendOps::conv2d_forward_device_tracked`（親 #4488）。使った行は **MT-4（im2col の流用）と MT-16（GEMM の byte offset 経路の流用）だけ**。MT-3（`set_buffer_arg_at`）は使わず、新設もしない。承認は §12 の範囲内であり、本節について新しい承認は得ていない。

### 13.1 変更の内訳

| 行 ID | 変更 | `unsafe {` の増減 |
|---|---|---|
| MT-4 | `im2col.rs` に encode-only の `MetalIm2col::encode_im2col_resident_tracked` を追加。中身は既存 `encode_im2col_dispatch` の呼び出しだけ。`ctx.encode` の `resources` に入力と col を渡す（L1）。`encode_im2col_dispatch` の SAFETY 文言を「`dispatch_sync` 完了まで、または `ctx.encode` の `resources` による retain」へ更新し MT-4 を引用（L2） | `im2col.rs` 4 → 4（0） |
| MT-16 | `ops.rs::conv2d_forward_device_impl` が既存の `encode_strided_bias_act_prepared_with_c_offset` を呼ぶ。bias なしは `(n, g)` ごとの NN、bias ありは `(n, co)` ごとの `n = 1` の TN（A = colᵀ・B = weight の `co` 行・bias は要素 offset で 1 要素）。weight・bias の offset は GEMM の要素 offset で渡す | `ops.rs` 0 → 0（0） |
| 新規 | `conv_forward_model.rs`（`objc2` 非依存の純関数。検査・offset・layout の写像） | 0 |

`gemm.rs`（20）・`elementwise.rs`（12）・`encoder_args.rs`（2）の `unsafe {` は不変。既存 MSL カーネルの引数・挙動は変えていない（条件 6）。新しいシェーダーもない。

### 13.2 §4.3 の条件

- **L1**: im2col の `resources` は入力と col。GEMM は既存契約どおり a・b・bias（ゼロ bias を含む）・c の 4 本を `resources` へ渡す
- **L3**: `token` を im2col と全 GEMM の `ctx.encode` へ渡し、`encode` と同じロック区間で登録させる。status を書くカーネルはないので `encode_with_status` は使わない
- **L4**: col のスクラッチは `MetalBuffer::alloc_uninit_pooled`（im2col が全要素を書く）。返却は `PooledMetalHandle::drop` → `ctx.defer_pool_return` で GPU 完了まで繰り延べられる。先例は `gemm.rs` の `zero_bias`（`alloc_zeroed_pooled`）。encode 経路でこの繰り延べが成立することは `zero_bias` と同じ前提に依るが、実機での確認は未了
- **検査の位置**: 全検査（device・ハンドル型・act・shape・view の範囲・u32 上限）は最初の encode より前。`K_g == 0` は `InvalidArgument` で拒否する。出力は空のとき起動せずゼロ確保だけを返す。GEMM 側の `validate_strided_dims_impl` は encode のたびに範囲を再検査するので、範囲検査はプランと GEMM の二重になっている

### 13.3 bit 一致の静的な根拠（実機は未検証）

Tape 経路 `conv2d_with_fallback` は `im2col` → `(n, g)` ごとの NN の GEMM → `ew_add_f32` → `ew_relu_f32`。

1. `gemm_tiled_bias_act` は NN・TN とも TILE 順に `acc = fma(tile_a, tile_b, acc)` で積む。`fma` の乗数は可換なので、各出力要素の積和は同じ k 順・同じ丸め。k 側のゼロ詰めは両オペランドとも 0 で、向きに依らない（`acc` は +0 から始まり -0 にならないので、ゼロ項の符号は結果に効かない）
2. epilogue の `v += bias[col]` は Tape の加算と同じ単一の f32 加算
3. epilogue の relu は `ew_relu_f32` と同一式
4. im2col は Tape と同じカーネル

単体テスト（`conv_forward_model::tests`）は offset・layout の写像を、カーネルの添字式と TILE 順 `mul_add` のホスト模型で Tape の合成と突き合わせる（groups・stride・padding・dilation・非対称 kernel・非整列 offset・特殊値）。これは写像の検証で、GPU の挙動の検証ではない。実機テストは `crates/backend-metal/tests/conv2d_forward_device_real_device.rs`（`#[ignore]`）と facade の `metal_conv_chain_forward_matches_tape_bitwise`。**どちらも実機では未実行**。bit 不一致が出ても `BitOrComposite` へ切り替えず、実測結果を所有者へ戻す。

### 13.4 申し送り

- 性能: bias ありは `N * Cout` 回、bias なしは `N * G` 回の encode になる。正しさを優先した構成で、Cout が大きい場合の改善は本 PR の対象外。選択肢は、既存 `im2col_f32` を転置器として使う案（`[N,G,P,Cout_g]` に kernel `(1, Cout_g)`）と、新シェーダー（所有者の承認が必要）。起票は承認後
- Metal の Conv2d backward・MaxPool2d・`fit_on` の E1 解除は本 issue の対象外（`check_device_layers(Device::Metal)` の拒否は維持）

### 13.5 検証状況

- Linux の単体テスト・clippy・`cargo clippy -p fandhe-ai-backend-metal --lib --tests --target aarch64-apple-darwin`・`-p fandhe-ai --lib --tests` のクロス型検査は通した
- **security-auditor の再監査（条件 7）: 本 PR の作成時点では未実施**。委譲できない実行環境だったため。観点は (a) 全範囲の検査が最初の encode より前か、(b) `resources` の漏れ、(c) SAFETY 文言と MT-4 の引用、(d) `gemm.rs` の `encode_strided_bias_act_prepared_with_c_offset`・`validate_strided_dims_impl`・`encode_dispatch_bias_act` を読んで MT-16 の流用（TN・`n = 1`・`ld = 1`・要素 offset）、(e) pooled スクラッチの返却の繰り延べ（L4）
- Mac mini 実機での検証（#4520）: 未実施

## 14. #4514（Conv2d backward）の実装結果

対象は `MetalBackendOps::conv2d_backward_weight_device_tracked`（dW・db）と `conv2d_backward_input_device_tracked`（dX。親 #4488）。使った行は **MT-4（im2col の流用）・MT-5（col2im の流用）・MT-16（GEMM の byte offset 経路の流用）・MT-17（`gemm_bias_grad_reduce_f32` の流用）だけ**。MT-3（`set_buffer_arg_at`）は使わず、新設もしない。承認は §12 の範囲内であり、本節について新しい承認は得ていない。

### 14.1 変更の内訳

| 行 ID | 変更 | `unsafe {` の増減 |
|---|---|---|
| MT-4 | 既存 `encode_im2col_resident_tracked`（#4513）を 2 通りに使う。(a) dW 用の im2col(input)。(b) db 用の転置器: `g` を `[N, 1, Cout, P]`・kernel `[1, P]`・stride 1・padding 0 の入力とみなすと col `[N, 1, P, Cout]` が `permute([0,2,3,1])` と同一配置の純コピーになる（`im2col_f32` は `value = in[in_idx]` の純コピーで、padding 分岐は常に真）。**view の offset は 0 固定**（MT-4 の結線は変えない）なので、計画は `input`・`g` の view に `offset == 0` かつ論理長 == numel を要求し、違えば `Unsupported` | `im2col.rs` 4 → 4（0） |
| MT-5 | `im2col.rs` に encode-only の `MetalIm2col::encode_col2im_resident_tracked` を追加。中身は既存 `encode_col2im_dispatch` の呼び出しだけ。`ctx.encode` の `resources` に d_col と出力を渡す（L1）。`encode_col2im_dispatch` の SAFETY 文言を MT-5・L1・L2 の引用へ更新 | `im2col.rs` 4 → 4（0） |
| MT-16 | `ops.rs` が既存の `encode_strided_bias_act_prepared_with_c_offset` を呼ぶ。dW は `(n, g)` ごとの NT（A = `g` の NN・B = col の転置 view）、dX は `(n, g)` ごとの TN（A = weight の転置 view・B = `g`）。offset は GEMM の要素 offset で渡す。bias・act なし | `ops.rs` 0 → 0（0） |
| MT-17 | `gemm.rs` に `encode_bias_grad_reduces_with_offsets` を追加。1〜2 件の縮約（dW の N 軸・db の行方向）を**1 回の `ctx.encode`** に積み、中身は既存 `encode_dispatch_bias_grad_reduce` の呼び出しだけ。検査は純関数 `layout::validate_bias_grad_reduce_calls`（m・n・ld の u32 上限・縮約元と出力の範囲・出力同士の非重複・`m == 0` 拒否）で、最初の encode より前に行う。`encode_dispatch_bias_grad_reduce` の SAFETY 文言を「`ctx.encode` の `resources` による retain」へ更新し MT-17 を引用（L2） | `gemm.rs` 20 → 20（0） |
| 新規 | `conv_backward_model.rs`（`objc2` 非依存の純関数。検査・offset・layout の写像・縮約の引数） | 0 |

`elementwise.rs`（12）・`encoder_args.rs`（2）の `unsafe {` も不変。既存 MSL カーネルの引数・挙動は変えていない（条件 6）。新しいシェーダーもない。

### 14.2 §4.3 の条件

- **L1**: im2col・col2im の `resources` は入出力。縮約の `resources` は縮約元（dW 縮約前・転置済み行）と `grad`。GEMM は既存契約どおり a・b・bias（ゼロ bias を含む）・c の 4 本
- **L3**: `token` を全 encode へ渡す。status を書くカーネルはないので `encode_with_status` は使わない
- **L4**: スクラッチ（col・dW 縮約前・転置済み行・d_col）は `alloc_uninit_pooled`。GEMM・im2col が全要素を書く（被覆は `conv_backward_model::tests` が全 call を列挙して検証）。返却は `PooledMetalHandle::drop` → `ctx.defer_pool_return` で GPU 完了まで繰り延べられる。#4513 と同じ前提で、実機での確認は未了
- **失敗時に `grad` を変えない**: `grad` を書くのは最後の 1 回の `ctx.encode` だけで、検査・確保・他の encode が失敗した場合は `grad` へ何も積まれない（encode 時点で検出できる範囲。GPU 実行時エラーは `token` で報告される）
- **範囲外（書き込み前に `Unsupported`）**: dW・db の `N == 0`・`Cout == 0`・`K_g == 0`。`Ok` で古い勾配を残さないため。dX は入力が空なら確保だけを返す

### 14.3 bit 一致の静的な根拠（実機は未検証）

Tape 経路（`Op::Conv2d` VJP）は dW = `im2col` → `gemm_batched_fp32_strict(g4, colᵀ)` → `reduce_axes_to_target_f64`、db = `permute` → `bias_grad_rows_f64`、dX = `gemm_batched_fp32_strict(w_matᵀ, g4)` → `col2im`。

1. `gemm_tiled_bias_act` は NN・NT・TN とも TILE 順に `fma` で積み、転置はロード元の添字だけが変わるので各出力要素の k 順・丸めは Tape の contiguous 化した NN と同じ
2. `gemm_bias_grad_reduce_f32` は `acc = +0.0`（f64）から行昇順に加算し 1 回だけ f32 へ丸める。`m == 1` は直接コピーで、`reduce_axes_to_target_f64`（N 軸が 1 のとき恒等・`-0.0` を保つ）・`bias_grad_rows_f64`（m == 1 のコピー）と一致する
3. db の `(n, p)` 順の和は、n ごとの部分和を f32 へ丸めると Tape と一致しないため、転置器で `[N·P, Cout]` を作って 1 回の縮約にする
4. im2col・col2im は Tape と同じカーネル

単体テスト（`conv_backward_model::tests`）は offset・layout の写像と縮約順を、カーネルの添字式・TILE 順 `mul_add`・`soft_f64` の逐語モデルで Tape の合成と突き合わせる（groups・stride・padding・dilation・非対称 kernel・非整列 offset・特殊値・相殺列・N = 1）。これは写像の検証で、GPU の挙動の検証ではない。実機テストは `crates/backend-metal/tests/conv2d_backward_device_real_device.rs`（`#[ignore]`）と facade の `metal_conv_chain_training_matches_tape_bitwise`。**どちらも実機では未実行**。bit 不一致が出ても `BitOrComposite` へ切り替えず、実測結果を所有者へ戻す。

### 14.4 申し送り

- 性能: dW・dX は `N * G` 回、縮約は 1 回の encode。正しさを優先した構成で、スクラッチ（`N * numel(W)` など）が大きい場合の改善は本 PR の対象外
- `fit_on` の E1 解除（#4521。`check_device_layers(Device::Metal)` の拒否は維持）・MaxPool2d（#4515）・Mac mini 実機検証（#4520）は本 issue の対象外
- 1 PR のまま実装した（計画では 2h 粒度を超える見込みだった）。dW と dX は 1 つの学習ステップで揃って成立しないと、チェーンは書き込み後に `KernelLaunchFailed`（poison）へ倒れるため、分割しても facade の学習比較は全部が揃った時点でしか有効化できない

### 14.5 検証状況

- Linux の単体テスト（`conv_backward_model`・`layout`）・clippy・`scripts/check-cross.sh metal-tests`（aarch64-apple-darwin のクロス型検査と clippy）は通した
- **条件 7 の再監査（Codex P1 指摘への対応。2026-11-27）**: 本 PR の作成時点では未実施だった。修正ラウンドで、security-auditor エージェントを起動できない実行環境のため、**修正担当エージェントが `gemm.rs`・`im2col.rs`・`layout.rs`・`ops.rs` の差分と関連箇所を静的に読む自己点検**を行い §14.6 に記録した。これは security-auditor の監査の代替ではなく、条件 7 の「PR ごとの security-auditor 再監査」を満たしたとは主張しない。条件の変更も所有者から得ていない（承認の拡張なし）。security-auditor による再監査は **マージ前の未了項目として残る**
- 再監査の観点: (a) 全範囲の検査が最初の encode より前か、(b) `resources` の漏れ（特に `encode_bias_grad_reduces_with_offsets`）、(c) SAFETY 文言と MT-4・MT-5・MT-17 の引用、(d) `gemm.rs` の `encode_strided_bias_act_prepared_with_c_offset`・`validate_strided_dims_impl`・`encode_dispatch_bias_grad_reduce` を読んで MT-16・MT-17 の流用（NT・TN・byte offset）、(e) pooled スクラッチの返却の繰り延べ（L4）、(f) 転置器の `Im2colDims` が純コピーであること
- Mac mini 実機での検証（#4520）: 未実施

### 14.6 条件 7 の静的自己点検の結果（MT-16・MT-17・MT-5 の生存前提）

実施者は本 PR の修正担当エージェント（security-auditor ではない）。静的な読解のみで、MSL のコンパイル・実機実行は未確認。

| 観点 | 結果 |
|---|---|
| (a) 検査が最初の encode より前か | dW・dX とも計画（`plan_conv2d_backward_*_device`）が view の範囲・offset・u32 上限を先に検査する。`grad` を書く encode は最後の `encode_bias_grad_reduces_with_offsets` 1 回だけで、dX は最後の col2im だけが dX を書く。GEMM 側は `validate_strided_dims_impl` が encode ごとに a・b・c の範囲（`checked_add`）と `m`・`n`・`k` の u32 上限を検査する。途中の GEMM が失敗しても書き込み済みなのはスクラッチだけ |
| (b) `resources` の漏れ | GEMM は a・b・bias（ゼロ bias を含む）・c の 4 本（`encode_strided_bias_act_prepared_impl`）。縮約は live な縮約元すべてと `out_buf`。col2im は `d_col`・`out`。漏れなし |
| (c) SAFETY 文言 | `encode_dispatch_bias_grad_reduce`・`encode_col2im_dispatch` の文言は MT-17／MT-5・L1・L2 を引用し、実装（`ctx.encode` の `resources` による retain）と一致する |
| (d) MT-16 の流用 | `GemmStrides::from_layouts` が `ld` の u32 上限を検査し、`required_span` が転置・非転置の双方で最終要素までの範囲を求める。offset は要素単位で渡り、バイト変換（`* size_of::<f32>()`）は範囲検査済みの値にだけ掛かる。NT・TN も同じ検査を通る。新規の `unsafe` はない |
| (d) MT-17 の流用 | `validate_bias_grad_reduce_calls` は `m == 0` 拒否・`m`／`n`／`ld` の u32 上限・縮約元と出力の範囲（overflow 安全）・出力同士の非重複を検査する。縮約元（スクラッチ）と出力（`grad`）は別バッファで alias しない。カーネル `gemm_bias_grad_reduce_f32` は `gid >= p.n` の手動境界検査を維持している（REQ-8） |
| (e) pooled スクラッチ | 返却は `ctx.defer_pool_return` で GPU 完了まで繰り延べる前提（#4513 と同じ）。実機での確認は未了 |
| (f) 転置器 | `Im2colDims` は純コピー（padding 分岐は常に真）。view の offset を 0 固定・論理長 == numel とし、違えば `Unsupported` |
| MT-5 の生存前提の変更 | 旧 `run_col2im_f32` は `dispatch_sync` で呼び出し中に完了を待った。新入口は待たず `resources` の retain に依存する。`d_col`・`out` の両方を `resources` へ渡し、`out.len() == numel`・`d_col.len() >= col_numel` を独立に検査する |

**指摘事項**: 重大な指摘なし。未了は (1) security-auditor エージェントによる再監査、(2) MSL 本体（`gemm_tiled_bias_act`・`im2col_f32`・`col2im_f32`）の再読解（本点検では `gemm_bias_grad_reduce_f32` の境界検査のみ確認）、(3) Mac mini 実機（#4520）。
