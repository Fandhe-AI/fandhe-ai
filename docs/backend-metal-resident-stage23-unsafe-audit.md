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
| MT-13 | Embedding forward（#4517） | `gather_f32`（`gather_scatter.rs`） | (iii)（結線の offset 引数化。5 節）＋MT-3 | 0（既存ブロックの変更 1。`gather_scatter.rs:334-337` の offset 0 リテラルを引数へ） | `shapes` は `setBytes` ではなく `shapes_buf: &MetalIndexBuffer`（`gather_scatter.rs:321`）を `setBuffer_offset_atIndex` で結線する（`:337`）。即時複製されるスカラーと違い GPU 完了まで保持が必要なため、`shapes_buf` は `index_buf` と並べて `resources` へ渡す（L1 の対象）。**監査の条件**: `shapes_buf` は `constant uint*`（`gather_scatter.metal:331`）で O5 の対象。**不正 id の扱いが未解決**: `gather_f32` は不正 id（負値や範囲外）で黙って `return` し、出力を初期値のままにして status を書かない（`gather_scatter.metal:350-353`）。id がデバイス上にあるとホストは書き込み前に検査できず、§10 A04 の「検査は書き込みより前」は成立しない。実装 PR（#4517）で次のいずれかを確定する: 出力をゼロ確保し不正 id をゼロ行として許容する（CPU 契約が `Err` なら契約違反）／status 付きの新カーネルにする（このとき MT-13 は (iii) ではなく (iv)）／ホスト検査可能な経路に限定する。`gather_f32` の `thread ulong coords[GS_MAX_RANK]` は `rank > GS_MAX_RANK` や `dim >= rank` でスタックを超えて書くため、ホストが検査済みかを実装時に確認する（推測）。スカラー 3 つ（`rank`・`dim`・`numel`）は `setBytes` の u32。weight が view **#4517 の調査で、前提（`gather_f32` の流用）が成り立たないと分かった（ids が f32 の `[m]` で届き、`gather_f32` は `[m, D]` の int index を要する）。§20 参照**。**§20.6 で区分 (iv)・新設シェーダー `embedding_fwd_f32` へ変更（所有者承認済み）。実装結果は §20.7** |
| MT-14 | Embedding backward（#4517） | 決定的な順序の f64 蓄積カーネル（新設）。既存 `scatter_add_f32` の加算順が CPU 契約に合うかは**未確認**で、実装時にカーネルを読んで判断する | (i)（合わなければ新設シェーダー。`unsafe` なし）＋MT-3 | 0 | 書き込み先が `grad` の offset。**監査の条件**: 重複 id の行で競合しない担当割り（行・列所有）にする。不正 id の扱いは MT-13 と同じ（§11.1 の最重要の見落とし）。**#4517 の調査で、MT-13 の前提（`gather_f32` 流用）が成り立たないと分かった。§20 参照**。**新設シェーダー `embedding_bwd_f32`（区分 (i)・`unsafe` なし）で実装した（§20.7。`scatter_add_f32` と同じ加算順・精度）** |
| MT-15 | Sigmoid／Tanh／GELU の fwd・bwd（#4522） | 新設シェーダー（`ew_relu_mask_select_f32` と同型） | (i) | 0 | u32 引数。view 起点は offset 引数で渡す前例あり（`elementwise.rs:624`） |
| MT-16 | Conv・MHA の GEMM（dW・d_input・projection・QKᵀ・AV） | `gemm.rs` の byte offset 付き経路（`:5675`・`:5941` ほか）・strided 経路 | (ii) | 0 | 既に a／b／bias／c の byte offset を持つ。追加の変更なし |
| MT-17 | Conv の bias 勾配縮約（#4514） | `gemm_bias_grad_reduce_f32`（`gemm.rs:5783` 付近） | (ii) | 0 | `bias_offset` を持つ |
| MT-18 | MHA の head 分割・結合（#4518） | strided GEMM（ld・offset）で表せるかを実装時に確かめる。表せなければ copy／permute の新設シェーダー | (ii) または (i) | 0 | 未確認。表せない場合のみ新設行 |
| MT-19 | conv の k-major im2col／col2im の入口（#5040。`im2col_kmajor_f32_i32`・`col2im_kmajor_f32_i32`） | 既存の dispatch 関数と `Im2colDims` の構造体 `setBytes` の流用に、MT-2 の空き index 3（`col_ld`）を足したもの | (ii) | 0 | `col_ld` は `set_u32_arg(encoder, col_ld, 3)` で既存 dispatch 関数より先に結線。index 3 は `im2col_f32`・`col2im_f32` とも未使用。`setComputePipelineState` の後も引数テーブルが残る前提（§26） |
| MT-20 | conv の並べ替え 2 本（#5040。`conv_cols_to_nchw_f32`・`conv_nchw_to_cols_f32`） | 新設シェーダー | (i) | 0 | MT-1・MT-2・MT-3 で結線（`unsafe` なし）。weight・bias・g が view のときの offset は MT-3。入口で `dims_valid` を再検査 |
| MT-21 | conv の統合 GEMM の 2 段 API（#5040。`plan_strided_tiled`・`encode_strided_tiled_planned_tracked`） | MT-16 の流用（`gemm.rs` の byte offset 付き strided 経路。classic の単一 K ループで `should_split_k` を通らない） | (ii) | 0 | 追加の `unsafe` なし |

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
| `scatter_add_f32` の加算順が CPU 契約に合うか | 静的には合う（`gather_scatter.metal` の出力定常方式・soft-f64・`j` 昇順。§20.1）。#4517 は新設の `embedding_bwd_f32` で同じ加算順・精度を再現した（ホスト逐語モデルが CPU 部品と bit 一致。§20.7）。実機は未検証 | #4520 |
| MHA の head 分割・結合が strided GEMM で表せるか | 未確認 | #4518 |
| 範囲外の `residual_add_device_tracked` の Metal 実装 | 追跡先なし | main の判断 |
| MT-3・生存前提の変更の承認 | 承認済み（2026-11-27。§12） | #4512 |
| 不正 id（デバイス上）の扱い（MT-13・MT-14。§11.1） | #4517 は案 (A) を所有者が承認済み（2026-11-28。§20.6）。実装済み（§20.7）。実機は未検証 | #4517・#4520（#4515 は別途） |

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
- **条件 7 の再監査（Codex P1 指摘への対応。2026-11-27）**: 本 PR の作成時点では未実施だった。修正ラウンドで、security-auditor エージェントを起動できない実行環境のため、**修正担当エージェントが `gemm.rs`・`im2col.rs`・`layout.rs`・`ops.rs` の差分と関連箇所を静的に読む自己点検**を行い §14.6 に記録した。これは security-auditor の監査の代替ではなく、条件 7 の「PR ごとの security-auditor 再監査」を満たしたとは主張しない。条件の変更も所有者から得ていない（承認の拡張なし）。security-auditor による再監査は 2026-11-28 の事後監査で実施済み（P0・P1 なし。結果は §21）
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

**指摘事項**: 重大な指摘なし。(1) security-auditor エージェントによる再監査は 2026-11-28 の事後監査で P0・P1 なし（結果は §21）。未了は (2) MSL 本体（`gemm_tiled_bias_act`・`im2col_f32`・`col2im_f32`）の再読解（本点検では `gemm_bias_grad_reduce_f32` の境界検査のみ確認）、(3) Mac mini 実機（#4520）。

### 14.7 事後監査（2026-11-28）の P2 への対応

- 指摘: `layout::validate_bias_grad_reduce_calls` は出力範囲同士の重なりしか見ず、縮約元のバッファが `out_buf` と同じ `MTLBuffer` の場合を拒否していなかった（O6 相当）
- 対応: `gemm.rs::encode_bias_grad_reduces_with_offsets` が `std::ptr::eq(src.raw(), out_buf.raw())` で同一性を判定し、純関数へ `src_is_out` として渡す。1 件でも同一なら範囲が交わらなくても最初の encode より前に拒否する。長さ不一致も拒否する。`layout::tests::bias_grad_reduce_calls_reject_source_aliasing_output` で固定した。`unsafe` の追加・MSL・tolerance の変更はない
- §21.2 の表（#4548: P0・P1 なし。base を取り込んだ後に再確認が要る）に対する再確認: origin/main（#4541・#4565 を含む）取り込み後も `crates/backend-metal/src` の `unsafe` は 184 で main と同数（純増 0）。MSL・既存カーネルの引数と挙動は変えていない

## 15. #4515（MaxPool2d forward・backward）の実装結果

対象は `MetalBackendOps::max_pool2d_forward_device_tracked`・`max_pool2d_backward_device_tracked`（親 #4488）。使った行は **MT-6（forward。既存 `max_pool2d_f32` と `encode_max_pool2d_dispatch` の流用）と MT-7（backward。argmax を再計算する新設シェーダー）だけ**。MT-3（`set_buffer_arg_at`）は使わず、新設もしない。承認は §12 の範囲内であり、本節について新しい承認は得ていない。節番号は §14（#4514。PR #4548 が追記）の次を使った。

### 15.1 変更の内訳

| 行 ID | 変更 | `unsafe {` の増減 |
|---|---|---|
| MT-6 | `pooling.rs` に encode-only の `MetalPooling::encode_max_pool2d_resident_tracked` を追加。中身は既存 `encode_max_pool2d_dispatch` の呼び出しだけ。`ctx.encode` の `resources` に入力・出力・索引 scratch を渡す（L1）。`encode_max_pool2d_dispatch` の SAFETY 文言を「`dispatch_sync` 完了まで、または `ctx.encode` の `resources` による retain」へ更新し MT-6 を引用（L2） | `pooling.rs` 6 → 6（0） |
| MT-7 | 新設 `shaders/pooling_backward.metal::max_pool2d_backward_f32`（gather 型。1 スレッド = dX の 1 要素）と、別型 `MetalPoolingBackward`（`pooling.rs`。`context_cache::cached_pooling_backward` でキャッシュ）。結線は `encoder_args::set_buffer_arg`（MT-1）と `set_u32_args`（MT-2）だけで、構造体の `setBytes` は使わない。スカラー 17 個を `[[buffer(3)]]〜[[buffer(19)]]` に u32 で渡す（バッファ 3 本と合わせて 20 スロット） | `pooling.rs` 6 → 6（0）。`encoder_args.rs` 2 → 2（0） |
| 結線 | `ops.rs` の `max_pool2d_{forward,backward}_device_impl` とトレイトのオーバーライド 2 つ | `ops.rs` 0 → 0（0） |
| 新規 | `max_pool_device_model.rs`（`objc2` 非依存の純関数。検査・計画・backward のホスト逐語モデル） | 0 |

`crates/backend-metal/src` 全体の `unsafe {`／`unsafe fn`／`unsafe impl`／`unsafe extern`（コメント行を除く）は **186 → 186**（`origin/main` の `66e020518` と本ブランチで同じ `grep` を実行した値）。`prepare_max_pool2d_device` は既定の `Ok(())` のまま（Metal は形状配列を持たない）。

既存 MSL カーネルの引数・挙動は変えていない（条件 6）。`pooling.metal` は無変更で、新カーネルは別ファイル・別ライブラリ・別パイプライン型に置いた（新カーネルがコンパイル不能でも既存の Max／Avg／AdaptiveAvg を巻き込まないため）。

### 15.2 §4.3 の条件

- **L1**: forward の `resources` は入力・出力・**索引 scratch（`MetalIndexBuffer::raw()`）**の 3 本。`max_pool2d_f32` は索引を必ず書くので、scratch を渡し忘れると関数スコープの drop で GPU 完了前に解放されうる。backward は x・g・dx の 3 本
- **L2**: SAFETY 文言を更新済み（15.1）
- **L3**: `token` を `ctx.encode` へ渡し、`encode` と同じロック区間で登録させる。status を書くカーネルはないので `encode_with_status` は使わない
- **L4**: 出力と dX は呼び出し元へ escape するので `static_metal_memory().alloc_zeroed` で確保する。プールのスクラッチは使わない（索引 scratch は `MetalIndexBuffer`。`resources` が retain する）
- **検査の位置**: 全検査（device・ハンドル型・rank・`pool2d_out_shape`・`g` の shape・`H·W <= i32::MAX`・u32 上限・view の範囲）は最初の確保・encode より前。view の範囲は `offset.checked_add(numel) <= 論理長 len`。空（`N == 0` 等）は起動せずゼロ確保だけを返す。`encode_*` 側でも `x`・`out`・`dx` の長さを独立に検査する（多層防御）

### 15.3 承認条件 4・5・6

- **条件 4（索引の扱い）**: 索引は外部から受け取らない。forward は捨て値の scratch へ書くだけで、backward はカーネル内で入力から勝者を再計算し、窓の比較にだけ使う（番地には使わない）。CPU 部品はホスト側で索引の範囲を検査するが、Metal は検査する対象そのものを持たない。窓が空にならないことは `derive_pool_dims` が起動前に保証する（空窓構成の拒否）ので、不正な索引は構造上発生しない。この点で CPU 契約との差はなく、所有者へ戻す事項はない
- **条件 5（§11.1 の (a)〜(d)）**: (a) 各スレッドは `dx[gid]` だけを書く（競合なし）。(b) 添字は `ulong`、`x`・`g` の読みは view 終端（`x_end`・`g_end`。裏のバッファの論理長を超えない値をホストが渡す）を検査してから行う。(c) 早期 return は `gid >= numel_in` のスレッド単位。barrier・simd 演算・atomic は使わない。(d) `numel == 0` では dispatch しない（`grid_size >= 1`）。いずれも `tests/pooling_source_evidence.rs` の文字列証跡で固定した
- **条件 6**: `pooling.metal`・`encode_*_dispatch`（既存 3 関数）の引数・挙動は変えていない

### 15.4 bit 一致の静的な根拠（実機は未検証）

Tape 経路は forward が `max_pool2d_f32`、VJP が `[N*C, H*W]` 上の `scatter_add_f32`（`acc = widen(+0)` から始め、`j = oh*W_out + ow` の昇順に、勝者の索引が一致した `src` を soft-f64 で加算し、最後に 1 回 narrow）。

1. forward は同じカーネル・同じ入力なので値は bit 一致する（索引の scratch は出力に影響しない）
2. backward は、位置 `(h, w)` を含みうる窓の範囲を保守的に求め、`(oh, ow)` の昇順（= `j` の昇順）に回し、各窓で `max_pool2d_f32` と同じ選択式で勝者を再計算し、一致した窓だけ同じ soft-f64 加算を行う。初期値・加算順・丸めは `scatter_add_f32` と同じで、含まない窓を飛ばしても同値（`scatter_add_f32` も一致しない `j` は加算しない）
3. 寄与が 1 つのときも bit コピーへ近道しない（`+0 + (-0) = +0` を揃えるため）

単体テスト（`max_pool_device_model::tests`。Linux で実行）は、カーネルのホスト逐語モデル `max_pool2d_backward_model` が `max_pool2d_model`（索引）＋`scatter_model`（Add）の合成と bit 一致することを、9 構成（非重なり・重なり・dilation・padding・非対称・stride 省略・1×1 出力・C > 1）× NaN の有無で確かめる。窓範囲の保守的な計算が、位置を含む窓を取りこぼさないことは、小さなパラメータ格子の全数で全窓走査と突き合わせた。これはモデルの検証で、GPU の挙動の検証ではない。実機テストは `crates/backend-metal/tests/max_pool2d_device_real_device.rs`（`#[ignore]`）。**実機では未実行**。bit 不一致が出ても REQ-2 の統一複合判定へ切り替えず、実測結果を所有者へ戻す。

### 15.5 申し送り・検証状況

- backward は窓を走査して勝者を再計算するため、窓が大きい構成では出力 1 要素あたりのコストが増える。性能の最適化は本 PR の対象外
- Metal の `fit_on` の E1 解除・`DeviceFitCaps`（#4521）、Mac mini 実機での記録（#4520）は本 issue の対象外
- 検証済み: Linux の単体テスト・証跡テスト・clippy、`aarch64-apple-darwin` へのクロス型検査（`cargo check -p fandhe-ai-backend-metal --tests --target aarch64-apple-darwin`）
- **未検証**: Metal 実機での MSL のコンパイルと実行、bit 一致の実測（#4520 で実施）。**security-auditor の再監査（条件 7）は、本ブランチの作成時点では未実施**。観点は (a) 全範囲の検査が最初の確保・encode より前か、(b) `resources` の漏れ（特に `MetalIndexBuffer`）、(c) SAFETY 文言と MT-6 の引用、(d) 新カーネルの `ulong` 添字と view 終端の検査、(e) 窓範囲の取りこぼしがないか、(f) `unsafe` の数が不変か

## 16. #4516（LayerNorm forward・backward）の実装結果

対象は `MetalBackendOps::layer_norm_forward_device_tracked`・`layer_norm_backward_device_tracked`（親 #4488）。使った行は **MT-3（`encoder_args::set_buffer_arg_at` の新設。+1）・MT-8（forward）・MT-9（dx）・MT-10（dγ・dβ）**と、Transposed の g の転置に流用した **MT-4（im2col。流用先の追加）**。承認は §12 の範囲内であり、本節について新しい承認は得ていない。節番号は §14（#4514。PR #4548 が追記）・§15（#4515）の次を使った。#4517・#4518 が並行で §16 を取った場合は、マージ順で振り直す。

### 16.1 変更の内訳

| 行 ID | 変更 | `unsafe {` の増減 |
|---|---|---|
| MT-3 | `encoder_args.rs` に `BufferArg`（検査前）・`CheckedBufferArg`（検査済み。フィールド非公開）・`check_buffer_args`・`set_buffer_arg_at` を新設。`unsafe` は `set_buffer_arg_at` 内の 1 ブロック。検査（O1・O2・O3'・O6・O7）は cfg なしの純関数 `buffer_arg_model::check_buffer_args`（Linux 単体テストあり）。`set_buffer_arg_at` は `&CheckedBufferArg` だけを受け、生の `&MtlBuffer`＋byte offset を受ける版は作っていない（§12 条件 1）。モジュール doc を `ctx.encode` の `resources` による retain を含む記述へ更新（§4.3 の補足） | `encoder_args.rs` 2 → 3（+1） |
| MT-8 | `layer_norm.rs::encode_layer_norm_dispatch` のバッファ結線 4 本のインライン `unsafe` を削除し、`CheckedBufferArg` を受けて `set_buffer_arg_at` を呼ぶ形へ置換（区分 (iii)＝置換。§12 条件 2）。ホスト経路 `run_layer_norm_f32` は offset 0 の検査済み引数を渡す（挙動不変）。encode-only の `encode_layer_norm_resident_tracked` を追加（`ctx.encode`・`resources`・`token`）。スカラーの `setBytes` ブロックはインラインのまま（§4.4 の (a)。SAFETY 文言は接頭辞を直しただけで内容は据え置き） | `layer_norm.rs` 2 → 1（−1） |
| MT-9 | `norm_backward.rs::run_layer_norm_backward_f32` の dx 用クロージャを `encode_layer_norm_bwd_dx_dispatch` へ切り出し、バッファ結線 6 本を MT-3 へ置換。スカラーの `setBytes` ブロックは切り出した関数へ移動（数は不変）。mean／rstd は `ulong`（`elem_size = 8`・`numel = rows`）で結線（O3'） | `norm_backward.rs` 8 → 6（−2。MT-9・MT-10 の合計） |
| MT-10 | 同 dγ・dβ 用クロージャを `encode_layer_norm_bwd_dwdb_dispatch` へ切り出し、バッファ結線 6 本を MT-3 へ置換。書き込み先 `dw`・`db` は `grad` の offset（O6 の重なり検査が効く）。encode-only の `encode_layer_norm_backward_resident_tracked`（dx → dwdb の 2 起動。2 起動ぶんの MT-3 検査を最初の encode より前に済ませる）を追加 | 上記に含む |
| MT-4（流用） | Transposed の g（直後が Linear の常用構成）を、`MetalIm2col::encode_im2col_resident_tracked` で行優先の作業バッファへ純コピー（格納 `[hidden, rows]` を image `[1,1,hidden,rows]`・kernel `(1, rows)` とみなす）。**既存ブロックの流用先の追加で `unsafe` 数は不変**。MT-4 の行は Conv 向けに書かれているため、LayerNorm への流用は所有者・security-auditor の確認事項として挙げる（16.5） | 0 |
| 結線 | `ops.rs` の `layer_norm_{forward,backward}_device_impl` とトレイトのオーバーライド 2 つ。`_into_tracked` は既定の `Unsupported` のまま（Metal は確保版へ落ちる） | `ops.rs` 0 → 0（0） |
| 新規 | `buffer_arg_model.rs`・`layer_norm_device_model.rs`（`objc2` 非依存の純関数。検査・計画・転置写像のホスト参照） | 0 |

`crates/backend-metal/src` 全体の `unsafe {`／`unsafe fn`／`unsafe impl`／`unsafe extern`（コメント行を除く。`cat src/*.rs | grep -v '^\s*//' | grep -c 'unsafe {\|unsafe fn\|unsafe impl\|unsafe extern'`）は **186 → 184**（純増 −2。§12 条件 2 の「純増 0 以下」を満たす）。触らなかったもの: `run_rmsnorm_backward_f32` のクロージャと共有ヘルパー `encode_reduce_dispatch`（変えるには再承認が要る）、`gather_scatter.rs`（MT-13 は #4517）。

既存 MSL（`layer_norm.metal`・`norm_backward.metal`）は変えていない（条件 6）。新設シェーダーはない（条件 5 に該当なし）。引数宣言は `tests/layer_norm_device_source_evidence.rs` で固定した。

### 16.2 §4.3 の条件

- **L1**: forward の `resources` は x・w・b（ダミーを含む）・out の 4 本。backward の dx 起動は x・w・dy（g の元バッファ、または転置後の作業バッファ）・dx・mean・rstd、dwdb 起動は x・dy・mean・rstd・dw・db の各バッファ。**mean／rstd は 2 起動にまたがるので両方に入れた**（MT-9 の条件）。作業バッファ（転置）は im2col の `resources`（入力と出力）に入る
- **L2**: バッファ結線の `unsafe` は `set_buffer_arg_at` の 1 か所へ集約した。その SAFETY に「`dispatch_sync` 完了まで、または `ctx.encode` の `resources` による retain」（L1）と O1・O2・O3'・O6 を引用した。`encode_layer_norm_dispatch`・`encode_layer_norm_bwd_*_dispatch` からはバッファ結線の SAFETY ブロックが消え（MT-3 呼び出しへ置換）、残る `setBytes` の SAFETY は文言の接頭辞（「FFI 境界 2/2」→「FFI 境界（`setBytes_length_atIndex`）」）だけを直した（内容は据え置き）
- **L3**: すべての encode へ `token` を渡す
- **L4**: 出力 dx は呼び出し元へ escape するので `static_metal_memory().alloc_zeroed`。プールのスクラッチ（ダミー・mean／rstd・転置の作業バッファ・未使用の dw／db）は `PooledMetalHandle::drop` → `ctx.defer_pool_return` で GPU 完了まで繰り延べられる
- **検査の位置**: 計画（`layer_norm_device_model`）は device／ハンドル型の後・最初の確保より前に、rank・eps・重みの shape・要素数 overflow・layout・g の論理形・`weight.is_some() == dw_offset.is_some()`・grad の範囲（`checked_add`・範囲外・dw と db の重なり）・Metal 上限（`rows`／`hidden`／`numel <= i32::MAX`・`hidden <= 2^24`。超過は書き込み前に `Unsupported`）・view の範囲（`offset + numel <= 論理長`）を検査する。MT-3 の検査は、forward は `encode_layer_norm_resident_tracked` の中で最初の encode より前に行い、backward は `MetalNormBackward::precheck_layer_norm_backward_resident`（2 起動ぶんの検査だけを実行する入口）を `ops.rs` が **Transposed の転置 encode より前**に呼ぶ（転置も encode のため。検査後に転置 → dx → dwdb の順に積む）。順序とエラー型は CPU 部品に揃えた（device 検査だけは buffer 長を得るため先頭で行う）

### 16.3 MT-3 の不変条件 O1〜O7 の実装箇所

| 条件 | 実装 |
|---|---|
| O1 | `buffer_arg_model::check_buffer_args` の `checked_mul`（`buf_len*4`・`offset*elem_size`・`(offset+numel)*elem_size`）と `checked_add`。単体テスト `rejects_overflow_in_every_multiplication` |
| O2 | 同関数の `end <= buf_len_f32 * 4`。基準は `MetalBuffer::len()` の論理長（`MTLBuffer.length` は使わない）。`numel == 0` でも `offset` 自体が範囲内であることを要求 |
| O3' | `elem_size` は 4 か 8 のみ（他は `BadElemSize`）。byte offset は `offset_elems * elem_size` なので要素サイズの倍数。mean／rstd は `elem_size = 8` |
| O4 | 既存カーネルは view 終端を受け取らないので、ホストの O2 検査が唯一の防御。`layer_norm_device_model`・MT-3 の両方で検査し、実機テストの拒否系で grad 不変を確かめる |
| O5 | LayerNorm の引数はすべて `device`。`constant` には使わない（`check_buffer_args` の doc に明記） |
| O6 | 同一 `MTLBuffer`（`buf_id` はポインタ同一性）上で、書き込み範囲が他の範囲と重なれば `Overlap`。byte 範囲で判定（要素サイズ混在も可）。dγ・dβ が同じ `grad` にある場合を含む |
| O7 | すべて `Result`。`debug_assert` に依存しない。`CheckedBufferArg` は `check_buffer_args` でしか構築できず、`set_buffer_arg_at` は検査済み型だけを受ける（`tests/layer_norm_device_source_evidence.rs` が構築箇所 1 か所を固定） |

### 16.4 設計上の判断（確認事項を含む）

- **dwdb カーネルは dw・db を無条件に両方書く**（`norm_backward.metal` の dwdb）。`weight` なし・`bias` なし（`dw_offset`／`db_offset` が `None`）の側は `hidden` 要素の scratch へ向け、`grad` には絶対に結線しない。両方 `None` なら dwdb を起動しない
- **`rows == 0`（`hidden > 0`）**: dx は積まず、dwdb だけを `rows = 0` で起動する（ループ 0 回で各列が `+0.0` を書く。CPU・CUDA 部品の「0 行の勾配は +0.0 で上書き」と同じ）。読まれない x／dy／mean／rstd は 1 要素のダミーを `numel = 0` として結線する。**実機で未確認**（#4520）
- **Transposed の g は offset 0・バッファ全体のときだけ受ける**（`encode_im2col_resident_tracked` が `input.len() == in_numel` を要求するため）。それ以外は書き込み前に `InvalidArgument`。チェーンの `g_view`（offset 0・全体 shape）は常にこれを満たす。この制限は計画のテストで固定した
- **ダミー・scratch の確保は待たない**: `alloc_zeroed_pooled` の再利用時ゼロクリアはホスト書き込みのみで `synchronize` を呼ばない（`pool.rs::alloc_inner` の #1099 の注記。フリーリスト上のバッファは GPU 未参照が構造的に保証される）。よって forward の w／b ダミー・backward の w／`rows == 0` ダミー・scratch は部品の「待たない」契約を破らない
- **Metal 上限の扱い**: Tape 経路は `hidden > 2^24` 等をホストへフォールバックするが、常駐経路にフォールバックはないので `Unsupported` を書き込み前に返す
- **転置の写像**: `layer_norm_device_model::transpose_via_im2col_model`（im2col の逐語モデル）が CPU 部品の転置ループと bit 一致することを、非正方・rows 1・hidden 1・hidden > 32 と NaN／inf の構成で単体テストした。im2col は演算を含まない純コピーなので bit は保存される

### 16.5 申し送り・検証状況

- **所有者・security-auditor への確認事項**: (1) MT-4 の LayerNorm への流用（Transposed の g の転置。16.1）が §12 の範囲内か。(2) `rows == 0` の dwdb 起動（16.4）。範囲外と判断された場合は、書き込み前に型付きで拒否する形（PR #4548 の前例）へ変える
- bit 一致の静的な根拠: forward・dx・dγ・dβ とも Tape 経路（`MetalBackendOps::layer_norm`／`layer_norm_backward`）と**同じカーネル・同じスカラー・同じ入力値**で動く。違いはバッファの offset 結線とダミーの由来だけで、ダミーはどちらもゼロ確保。行ごとの処理は threadgroup 内で完結するので `grid_size` の差は値に影響しない。Transposed の dy は純コピーで値が同じ。**実機で bit 不一致が出ても REQ-2 判定へ切り替えず、実測値を所有者へ戻す**
- 検証済み: Linux の単体テスト（`buffer_arg_model`・`layer_norm_device_model`）・証跡テスト・clippy（`--workspace --all-targets --all-features -D warnings`）、`aarch64-apple-darwin` へのクロス型検査（`scripts/check-cross.sh metal-tests`・`cargo clippy -p fandhe-ai --lib --tests --target aarch64-apple-darwin`）
- **未検証**: Metal 実機での MSL のコンパイルと実行、`#[ignore]` の実機テスト（`tests/layer_norm_device_real_device.rs`・facade の `train_step_chain_layer_norm_tests_4387::metal`）、bit 一致の実測（#4520 で実施）
- **security-auditor の再監査（§12 条件 7）は、本ブランチの作成時点では未実施**（委譲できない実行環境）。観点は (a) 全範囲の検査（計画と MT-3）が最初の確保・encode より前か、(b) `resources` の漏れ（特に mean／rstd と転置の作業バッファ）、(c) SAFETY 文言と MT-3・MT-8〜MT-10 の引用、(d) `CheckedBufferArg` の構築が `check_buffer_args` に限られること、(e) dwdb の未使用出力が `grad` に結線されないこと、(f) `unsafe` の数が純増 0 以下であること（186 → 184）、(g) MT-4 流用の可否
- Metal の `fit_on` の E1 解除・`DeviceFitCaps`（#4521）、Mac mini 実機での記録（#4520）は本 issue の対象外

## 17. #4518（MultiheadAttention forward）の実装結果

対象は `MetalBackendOps::multihead_attention_forward_device_tracked`（親 #4488）。使った行は **MT-11（softmax の流用）・MT-16（GEMM の byte offset・strided 経路の流用）・MT-18（head 分割は strided GEMM で表し、結合だけ新設シェーダー）**と、MT-1・MT-2 による結線だけ。MT-3 は使わない。承認は §12 の範囲内であり、本節について新しい承認は得ていない。節番号は §14（#4514。PR #4548 が追記）・§15（#4515）・§16（#4516）の次を使った。#4517・#4519・#4522 が並行で §17 を取った場合は、マージ順で振り直す。

### 17.1 変更の内訳

| 行 ID | 変更 | `unsafe {` の増減 |
|---|---|---|
| MT-11 | `softmax.rs` に encode-only の `MetalSoftmax::encode_softmax_resident_tracked` を追加。検証（`validate_row_kernel_launch`）・経路選択・persistent grid の式は `run_row_kernel_f32` と同一で、共有のため `select_pipeline_and_grid` へ切り出した（ホスト経路の挙動は不変）。起動は既存の `encode_softmax_dispatch` をコードを変えずに呼び、`ctx.encode` の `resources`（x・out）で retain する（L1）。`encode_softmax_dispatch` の SAFETY 文言へ「`dispatch_sync` 完了まで、または `resources` による retain」と MT-11 を追記（L2） | `softmax.rs` 2 → 2（0） |
| MT-16 | `ops.rs::multihead_attention_forward_device_impl` が既存の `encode_strided_bias_act_prepared_with_c_offset` を呼ぶ。射影 4 本は NN の GEMM（bias は epilogue の `v += bias[col]`）、`(b, h)` ごとの QKᵀ・AV は strided view の直読み。`gemm.rs` の既存関数は変えていない。分岐判定の読み取り専用ヘルパー `MetalGemm::auto_route_is_split_k`（`dispatch_auto` と同じ 3 段ゲート＋ `select_route_for_verified_device`）だけを追加した | `gemm.rs` 20 → 20（0） |
| MT-18 | head 分割はコピーしない。QKᵀ は A = q_scaled の view（offset `b*L*E + h*Dh`・`ld = E`）、B = k の同じ view を `transposed = true` で読む `[Dh, L]`。AV は B = v の view。head **結合**は GEMM の C に leading dimension が無く strided GEMM では表せないため、新設シェーダー `mha_permute_0213_f32`（区分 (i)） | 0 |
| (i) | 新設 `shaders/mha.metal`（`mha_scale_f32`・`mha_permute_0213_f32`）と `mha.rs`（`MetalMha`）。結線は `set_buffer_arg`（MT-1）と `set_u32_args`（MT-2）だけ。scale は f32 のビット列を `uint` で渡す | 0 |
| 新規 | `mha_device_model.rs`（`objc2` 非依存の純関数。検査・offset・layout の写像・ホスト参照模型） | 0 |

`crates/backend-metal/src` 全体の `unsafe {`／`unsafe fn`／`unsafe impl`／`unsafe extern`（コメント行を除く。`cat src/*.rs | grep -v '^\s*//' | grep -c 'unsafe {\|unsafe fn\|unsafe impl\|unsafe extern'`）は **184 → 184**（純増 0。`git diff -U0 -- crates/backend-metal/src/` で `unsafe {` を含む追加・削除行は 0）。既存 MSL カーネルの引数・挙動は変えていない（条件 6）。新設シェーダーの引数宣言は `tests/mha_forward_device_source_evidence.rs` で固定した。

### 17.2 §4.3 の条件と新設シェーダーの条件

- **L1**: 射影・QKᵀ・AV の GEMM は既存契約どおり a・b・bias（ゼロ bias を含む）・c の 4 本を `resources` へ渡す（view の元バッファを含む）。scale は x・out、permute は src・dst、softmax は x・out
- **L2**: softmax の SAFETY 文言を更新（MT-11 を引用）。GEMM の `encode_dispatch_bias_act` は #4513・#4515 以前から `ctx.encode` の `resources` を前提としており変更なし
- **L3**: すべての encode へ `token` を渡す（`encode` と同一ロック区間で登録）
- **L4**: scratch（qp・kp・vp・qs・scores・weights・attn・merged）は `alloc_uninit_pooled`。**すべて書いてから読む**（射影・scale・QKᵀ・softmax・AV・permute のいずれも対象の全要素を書く）。返却は `PooledMetalHandle::drop` → `ctx.defer_pool_return` で GPU 完了まで繰り延べられる。出力は `static_metal_memory()`。実機での確認は未了
- **検査の位置**: device・ハンドル型・形状・head 数・bias の all-or-none・要素数の積・u32／i32 の上限・view の範囲は純関数 `plan_mha_forward_device` が最初の確保・encode より前に済ませる。Tape の射影 GEMM が split-K へ振り向ける形状と空形状は、確保・書き込みより前に `Unsupported`（確保版へ任せる）
- **新設シェーダー（条件 5＝§11.1 の (a)〜(d)）**: (a) 1 スレッドが出力 1 要素だけを書く (b) 添字は `ulong`・`gid >= numel` の早期 return (c) バリア・simdgroup 演算なし（スレッド単位の早期 return でよい）(d) ホストは `numel >= 1` のときだけ起動し grid は 1 以上

### 17.3 bit 一致の静的な根拠（実機は未検証）

Tape 経路は `project`（`matmul` → `add`）→ `split_heads` → `sdpa_compose`（q へ `mul`〈スカラー Leaf〉→ `gemm_batched`〈`k` を転置〉→ `softmax` → `gemm_batched`）→ head 結合（permute → contiguous）→ `project`。

1. `gemm_tiled_bias_act` は転置フラグと `lda`／`ldb` で添字を変えるだけで、k の累積は TILE 順の `acc = fma(tile_a, tile_b, acc)`。範囲外のタイル要素は両オペランドとも 0 で `acc` は +0 から始まるので結果に効かない。NT の strided 読みは、Tape の `normalize_batched_operand`（ホストでの contiguous 化）後の NN と各出力要素で同じ積和列になる。Tape の `gemm_batched` は実際にこの同じ `encode_strided_bias_act_prepared_with_c_offset` を `(b, h)` ごとに NN で呼ぶので、scores・AV は**同じカーネル・同じ view の値**
2. 射影の bias は epilogue の `v += bias[col]`。Tape の `add` と同じ単一の f32 加算（`gemm.metal` 冒頭の数値契約）
3. scale は Tape の `ew_mul_f32` と同じ単一の f32 乗算（q 射影の後・head 分割の前。要素ごとの演算なので分割と可換）
4. softmax は Tape と同じ行カーネル・同じ経路選択・同じ grid 式
5. head 結合は純コピー（演算なし）

split-K の保護: 射影 `(B*L, E, E)` に加え、head GEMM の QKᵀ `(L, L, Dh)`・AV `(L, Dh, L)` にも `auto_route_is_split_k` を適用し、`true` なら書き込み前に `Unsupported` とする。Tape の `gemm_batched` が head GEMM を `dispatch_auto` へ通さず strided カーネルで積む点は静的に確認しているが、`dispatch_auto` が split-K へ振り向ける形状を黙って別カーネルで計算しないよう、保守側（拒否）に倒した（対応案 (a)）。

単体テスト（`mha_device_model::tests::strided_dispatch_matches_tape_composition_bitwise`）は、offset・layout の写像を TILE 順 `mul_add` のホスト模型で Tape の合成（contiguous な head 分割・転置の contiguous 化・permute）と突き合わせる（H ∈ {1, 2, 3, 4}・L > 32・-0・inf・NaN）。**これは写像の検証で、GPU の挙動の検証ではない**。

### 17.4 確認事項（承認済みとは書かない）

- **(1) 射影の GEMM は Tape の `dispatch_auto`（simdgroup／steel／split-K）ではなく strided の classic カーネル**で積む。#4513（Conv2d）・`linear_forward_device` と同じ前提（`gemm.metal` の数値契約）を MHA の射影へ広げたもの。split-K だけは構造上 bit 一致しないので `auto_route_is_split_k` で書き込み前に拒否する（`Unsupported`）。simdgroup／steel 経路との bit 一致は実機の実測（#4520）で確かめる
- **(2) `MetalGemm::auto_route_is_split_k`** は `gemm.rs` への読み取り専用の追加（`dispatch_auto_resident` と同じ判定式の複製）。条件 7 のとおり `gemm.rs` を読む監査の対象にする
- **(3) MT-18 の分担**: head 分割は strided GEMM で表した（(ii)）。結合は新設シェーダー（(i)）。#4519 で backward を足す際、`mha_permute_0213_f32` を逆写像（`[B, L, H, Dh]` → `[B, H, L, Dh]`。同じカーネルで d1・d2 を入れ替えて呼べる）に流用できる
- **(4) 性能**: `(b, h)` ごとに `2·B·H` 回の GEMM を encode する（正しさを優先した構成）。batched 化・中間値の保存・Graph capture・`_into` 版は対象外

### 17.5 学習チェーンの現状

Metal では MHA の forward が `Ok`、backward が既定の `Unsupported`（#4519）になる。MHA の後ろに勾配を書く層がある列（例: MHA → Flatten → Linear）では、`mha_train.rs` の規則で「書き込み後の `Unsupported` → `KernelLaunchFailed`」と poison に変わる（CUDA の #4545 後と同じ状態）。facade の `fit_on` は `DeviceFitCaps` で Metal の MHA を拒否したまま（#4521）なので、公開経路からは到達しない。

### 17.6 申し送り・検証状況

- 検証済み: Linux の単体テスト（`mha_device_model`）・証跡テスト（`mha_forward_device_source_evidence`）・clippy、`aarch64-apple-darwin` へのクロス型検査（`cargo clippy -p fandhe-ai-backend-metal --lib --tests --target aarch64-apple-darwin`）
- **未検証**: Metal 実機での MSL のコンパイルと実行、`#[ignore]` の実機テスト（`tests/mha_forward_device_real_device.rs`）、bit 一致の実測（#4520）。**bit 不一致が出ても REQ-2 判定へ切り替えず、実測値を所有者へ戻す**
- **security-auditor の再監査（§12 条件 7）は、本ブランチの作成時点では未実施**（委譲できない実行環境）。観点は (a) 全検査が最初の確保・encode より前か (b) `resources` の漏れ（view の元バッファ・scratch）(c) SAFETY 文言と MT-11・MT-16 の引用 (d) `gemm.rs` を読んだうえで、MT-16 の流用と `auto_route_is_split_k` の妥当性 (e) 新設 MSL が (a)〜(d) を満たすか (f) `unsafe` の純増が 0 であること (g) 17.4 の確認事項 (1)・(2)
- 適格性の扱い（所有者判断の事項）: 本実装は 8 の倍数・offset の整列を要しない（classic カーネルは任意の m・n・k・ld・offset を受ける）。split-K 形状だけが `Unsupported` で、この拒否をチェーンの上流（`DeviceFitCaps` の形状条件）で扱うかは #4521 の判断

## 18. #4519（MultiheadAttention backward）の実装結果

対象は `MetalBackendOps::multihead_attention_backward_device_tracked`（親 #4488）。使った行は **MT-12（softmax VJP の新設シェーダー・区分 (i)・`unsafe` なし・スカラーは u32 のみ）・MT-16（GEMM の byte offset・strided 経路の流用）・MT-17（bias 勾配縮約）・MT-18（head 分割・結合）**と、MT-1・MT-2 による結線だけ。MT-3 は使わない。承認は §12 の範囲内であり、本節について新しい承認は得ていない。節番号は §17（#4518）の次を使った。§14（#4514。PR #4548 が追記）や #4517・#4522 が並行で §18 を取った場合は、マージ順で振り直す。

### 18.1 変更の内訳

| 行 ID | 変更 | `unsafe {` の増減 |
|---|---|---|
| MT-12 | 新設 `shaders/mha_backward.metal::mha_softmax_vjp_f32`（1 スレッド = 1 行。`+0` から index 昇順の f64 逐次和・`term = g*y` は f32 の積と同じ丸め・最後に 1 回だけ narrow。`log_softmax_backward.metal` の `lsb_f64_*` を接頭辞だけ替えて逐語複製〈証跡テストで一致を固定〉）。ホスト起動は新設 `mha_backward.rs::MetalMhaBackward`（結線は MT-1・MT-2 のみ） | 0 |
| (i) | 新設 `mha_add_f32`（`dx` の合流。単一の f32 加算。forward の `mha_scale_f32` と同じ扱い） | 0 |
| MT-16 | `ops.rs::multihead_attention_backward_device_impl` が既存の `encode_strided_bias_act_prepared_with_c_offset` を NN／NT／TN の strided view で呼ぶ（`gemm.rs` の既存関数は変えていない） | 0 |
| MT-16・MT-17 | 既存の encode-only 入口 `encode_weight_and_bias_grad_with_offsets` を流用し、dW と db を 1 回の encode で grads の 2 つの offset へ書く | 0 |
| MT-18 | head 結合の逆はコピーせず `d_merged` の strided view を直読み。head 分割の逆は forward で新設した `mha_permute_0213_f32`、scale の逆は `mha_scale_f32` を流用 | 0 |
| 新規・整理 | `mha_device_model.rs` に `plan_mha_backward_device`・GEMM 呼び出し・ホスト模型を追加。`ops.rs` は forward の段を `MhaEncoder` へ切り出して共有（encode の順序・引数は不変） | 0 |

`crates/backend-metal/src` 全体の `unsafe {`／`unsafe fn`／`unsafe impl`／`unsafe extern`（§17.1 と同じコマンド）は **184 → 184**（純増 0。`git diff -U0 -- crates/backend-metal/src/` で `unsafe {` を含む追加・削除行は 0）。既存 MSL カーネルの引数・挙動は変えていない（条件 6）。

### 18.2 §4.3 の条件と新設シェーダーの条件

- **L1**: すべての encode は入出力バッファ（view の元バッファ・scratch・grads・ゼロ bias を含む）を `resources` へ渡す。**L3**: 全 encode へ `token` を渡す。**L4**: scratch は `alloc_uninit_pooled` で、全要素を書いてから読む。出力 `dx` は `static_metal_memory()`。実機での確認は未了
- **検査の位置**: device・ハンドル型・形状・head 数・bias の all-or-none・offset の範囲と重なり・要素数の積・u32／i32 の上限・view の範囲は純関数（`plan_mha_forward_device`・`plan_mha_backward_device`）が最初の確保・encode より前に済ませる。`Err` のとき grads と出力は変わらない
- **新設シェーダー（条件 5＝§11.1 の (a)〜(d)）**: (a) 1 スレッドが自分の行（softmax VJP）または 1 要素（add）だけを書く (b) 添字は `ulong`・`gid >= rows`／`gid >= numel` の早期 return (c) バリア・simdgroup 演算なし (d) ホストは `rows >= 1 && len >= 1`／`numel >= 1` のときだけ起動し grid は 1 以上。`tests/mha_backward_device_source_evidence.rs` で固定した

### 18.3 bit 一致の静的な根拠（実機は未検証）

Tape 経路は out 射影の VJP（`dA = g·Bᵀ`・`dB = Aᵀ·g`。NT／TN の classic strided カーネル）→ rank 4 の `gemm_batched`（`(b, h)` ごとに同じ strided カーネルの NN。split-K へ分岐しない）→ softmax VJP（ホスト f64 実装）→ scale の `mul` → 射影の VJP → x の 3 本の寄与を v → k → q の順に `add`。

1. dW・dX・head GEMM は同じ classic カーネルで、転置フラグと `ld`・offset で添字を変えるだけ。各出力要素の積和は同じ k 順の `fma`
2. `d_k` は Tape が `d_k_t = qsᵀ·d_scores` を積んでから転置するのに対し、本実装は `d_scoresᵀ·qs` を `[L, Dh]` で直接積む。`fma(a, b, acc)` は a と b の入れ替えで bit 不変なので各要素は同一（単体テスト `backward_dispatch_matches_tape_composition_bitwise` のホスト模型で検証）
3. softmax VJP は MSL の soft-f64 とホスト実装が同じ式・同じ順序（模型 `softmax_vjp_model` とホスト `softmax_vjp_rows` の bit 一致を L ∈ {1, 2, 31, 32, 33, 257}・±0・サブノーマル・inf・NaN〈クラス一致〉・`3e38` 級・相殺する行で検証）
4. bias 勾配は `gemm_bias_grad_reduce_f32`（ホスト f64 逐次和と bit 一致する既存契約。`.claude/rules/coding-rust.md`）
5. scale・合流の加算は単一の f32 演算

split-K の保護: 再計算する forward の段は forward と同じ判定（射影・QKᵀ・AV の `auto_route_is_split_k`）で拒否する。backward 固有の GEMM は Tape 側が split-K を通らない（`gemm_strided_nt_tn`・`gemm_batched` はどちらも classic の strided カーネルだけを呼ぶ）ことを `ops.rs` で確認した。**これは写像の検証で、GPU の挙動の検証ではない**。

### 18.4 確認事項（承認済みとは書かない）

- **(1) MT-17 の流用**: MT-17 の行は Conv2d 向けの記述。MHA の bias 勾配に使うのは流用先の追加（§16 で MT-4 を LayerNorm へ流用したのと同じ扱い）。既存の encode-only 入口のままで、生存前提は変わらない
- **(2) `mha_add_f32`**: 表の行にない補助の新設シェーダー。`unsafe` は増えず、MT-1・MT-2 の結線だけを使う（forward の `mha_scale_f32` と同じ扱い）。代わりに既存の `encode_binary_dispatch` を `ctx.encode` の下で流用すると記録外のブロックの生存前提を変えることになるため採らなかった
- **(3) 性能**: `(b, h)` ごとの GEMM を encode し、softmax VJP は 1 行 1 スレッドの soft-f64（正しさ優先の構成）。batched 化・中間値の保存・`_into`・Graph capture は対象外

### 18.5 申し送り・検証状況

- 検証済み: Linux の単体テスト（`mha_device_model`）・証跡テスト（`mha_backward_device_source_evidence`・`mha_forward_device_source_evidence`）・clippy、`aarch64-apple-darwin` へのクロス型検査（`cargo clippy -p fandhe-ai-backend-metal --lib --tests --target aarch64-apple-darwin`）
- **未検証**: Metal 実機での MSL のコンパイルと実行、`#[ignore]` の実機テスト（`tests/mha_backward_device_real_device.rs`）、bit 一致の実測（#4520）。**bit 不一致が出ても REQ-2 判定へ切り替えず、実測値を所有者へ戻す**
- **security-auditor の再監査（§12 条件 7）は、本ブランチの作成時点では未実施**（委譲できない実行環境）。観点は (a) 全検査が最初の確保・encode より前か (b) `resources` の漏れ（view の元バッファ・scratch・grads）(c) SAFETY 文言と MT-12・MT-16〜MT-18 の引用 (d) `gemm.rs` を読んだうえで、MT-16・MT-17 の流用と NT／TN／batched が split-K を通らないことの妥当性 (e) 新設 MSL が (a)〜(d) を満たすか (f) `unsafe` の純増が 0 であること (g) 18.4 の確認事項 (1)・(2)
- Metal の `fit_on` の E1 解除・`DeviceFitCaps`（#4521）、Mac mini 実機での記録（#4520）は本 issue の対象外


## 19. #4522（Sigmoid・Tanh・GELU の活性化部品）の実装結果

対象は `MetalBackendOps::activation_forward_device_tracked`・`activation_backward_device_tracked`（親 #4488）。使った行は **MT-15（新設シェーダー・区分 (i)・`unsafe` なし・スカラーは u32 のみ・view 起点は offset 引数）**と、MT-1・MT-2 による結線だけ。MT-3 は使わない。承認は §12 の範囲内であり、本節について新しい承認は得ていない。節番号は §18（#4519）の次を使った。§14（#4514。PR #4548 が追記）や #4517 が並行で §19 を取った場合は、マージ順で振り直す。

### 19.1 変更の内訳

| 行 ID | 変更 | `unsafe {` の増減 |
|---|---|---|
| MT-15（backward） | 新設 `shaders/activation_chain_backward.metal`（`chain_{sigmoid,tanh,gelu}_bwd_f32`。`#pragma clang fp contract(off)`・`factor` を f32 で確定してから 1 回だけ `g` を掛ける）。ホスト起動は新設 `activation_chain.rs::MetalActivationChain`（結線は MT-1・MT-2 のみ） | 0 |
| MT-15（forward） | 実行時生成の MSL（`activation_device_model::forward_kernel_source`）。GELU は `scalar_op_source` の prelude・式と同じ文字列、Tanh は Tape と同じ `metal::precise::tanh`、Sigmoid は Tape の符号分岐形を `metal::precise::exp` で書く。pragma なし・`pipeline::compile_source`（`compile_options()`）でコンパイル | 0 |
| 検査 | 新設 `activation_device_model.rs`（種別写像・forward/backward の計画・添字の逐語モデル）。backward の形状契約は `relu_mask_model::plan_relu_mask` を流用 | 0 |
| 結線 | `ops.rs` に `activation_{forward,backward}_device_impl` と `BackendOps` のオーバーライド 2 本、`context_cache::cached_activation_chain`、`scalar_op_source::{unary_expr,unary_prelude}` を `pub(crate)` 化（挙動・生成ソースは不変） | 0 |

`crates/backend-metal/src` 全体の `unsafe {`／`unsafe fn`／`unsafe impl`／`unsafe extern`（§17.1 と同じコマンド）は **184 → 184**（純増 0。`git diff -U0 -- crates/backend-metal/src/` で `unsafe` を含む追加・削除行はコメントのみ）。既存 MSL カーネル（`elementwise.metal` ほか）と `scalar_op_source` の生成結果は変えていない（条件 6）。`_into_tracked` の 2 本は既定の `Unsupported` のまま（チェーンの `produce_part` が確保版へ落ちる）。

### 19.2 §4.3 の条件と新設シェーダーの条件

- **L1**: encode は入出力バッファ（view の元バッファ・出力）を `resources` へ渡す。**L3**: `token` を渡す（kernel 側の失敗 status は無い）。出力は `static_metal_memory()` の新規確保で、入力との別名（O6）は生じない
- **検査の位置**: 種別（`Unsupported` はデバイス取得より前）・device・形状・offset・要素数・u32 範囲・view 終端は純関数が最初の確保・encode より前に済ませる。`None`・`Relu`・未知の variant は黙って落とさず `Unsupported`
- **新設シェーダー（条件 5＝§11.1 の (a)〜(d)）**: (a) 1 スレッドが出力 1 要素だけを書く (b) 添字は `ulong`・`gid >= numel` の早期 return・`g_off + gi < g_end`／`v_off + idx < v_end` の検査 (c) バリア・simd 演算・threadgroup memory なし (d) ホストは `numel >= 1` のときだけ起動し grid は 1 以上。`tests/activation_chain_source_evidence.rs` で固定した

### 19.3 Tape 参照との bit 一致の見込み（**未検証**）

| 部品 | Tape が計算する場所と式 | 見込み |
|---|---|---|
| Sigmoid forward | ホスト `eval::sigmoid_scalar`（`f32::exp`） | 部品は `metal::precise::exp`。ホスト libm と最終桁がずれうるため**不一致の可能性が高い** |
| Tanh forward | Metal `ew_tanh_f32`（`metal::precise::tanh`） | 同じ式・同じ `compile_options()` で一致の見込み |
| GELU forward | Metal `scalar_unary_gelu`（`scalar_op_source` の式） | 同じ文字列から生成するため一致の見込み |
| Sigmoid／Tanh backward | ホストの係数（`v*(1-v)`／`1-v*v`）に上流勾配を掛ける | `contract(off)` で同じ丸め。同じ `v` が来れば一致の見込み（Sigmoid は forward の差を引き継ぐ） |
| GELU backward | ホスト `gelu_erf_grad`（f64 の A-S erf と f64 `exp`） | MSL に `double` が無く f32 計算のため**構造上 bit 一致しない見込み** |

**この表の見込みは #4520 の実測と §23 で更新した（原因と直し方は §23）。**判定は `Cmp::BitExact`（NaN のみクラス一致）を既定にし、**予測で REQ-2 統一複合判定へ切り替えていない**。不一致が実測で出た構成だけ、記録した後に切り替える（判定式・定数は不変）。**§23 の所有者決定（2026-11-28）で、Sigmoid と CE の実測した構成だけ REQ-2 へ切り替えた（§23.10）。**

### 19.4 検証と申し送り

- 検証済み: Linux の単体テスト（`activation_device_model`。生成ソースの内容・GELU の式の共有・backward の erf 複製の一致を含む）・証跡テスト（`activation_chain_source_evidence`）・clippy、`aarch64-apple-darwin` へのクロス型検査（`cargo clippy -p fandhe-ai-backend-metal -p fandhe-ai --all-targets --target aarch64-apple-darwin`）
- **未検証**: Metal 実機での MSL のコンパイルと実行、`#[ignore]` の実機テスト（`tests/activation_device_real_device.rs`・facade の `mod metal`〈#4371／#4372／#4373 のテストを `Unsupported` 期待から Tape 比較へ反転〉）、bit 一致の実測（#4520）。**bit 不一致が出ても REQ-2 判定へ切り替えず、実測値を所有者へ戻す**
- **E1 は開けていない**: `DeviceFitCaps::resident_activations`（Metal）は `false` のまま。実機テストの結果を記録した後（受入基準 4）に #4520／#4521 で `true` にする（→ #4606 で Sigmoid・GELU について果たした。Tanh は所有者決定 #4602 で拒否のまま。結果は §25）
- **security-auditor の再監査（§12 条件 7）は、本ブランチの作成時点では未実施**（委譲できない実行環境）。観点は (a) 全検査が最初の確保・encode より前か (b) `resources` の漏れ (c) 新設 MSL が (a)〜(d) を満たすか (d) `unsafe` の純増が 0 か (e) 生成ソースが `compile_options()` を迂回していないか

## 20. #4517（Embedding forward・backward）の不正 id の扱い: 所有者への承認依頼

§20.1〜§20.5 は承認依頼の時点（コード変更なし）の記録で、そのまま残す。**案 (A) は所有者が 2026-11-28 に承認した**（§20.6）。実装結果は §20.7、再監査は §20.8。実機（MSL のコンパイルと bit 一致の実測）は未検証で、#4520 で取る。承認の有無を事実以上に書かない。作成時は §17 だったが、兄弟 issue の節と衝突したため §20 へ振り直した。

### 20.1 調査で確定した事実（基準 `origin/main` 9c9215a2e）

| 事実 | 出典 |
|------|------|
| ids は f32 に符号化した `[m]` の `DeviceBuffer` で届く。ホストでの検証は `upload_embedding_ids_checked`（範囲・2^24 上限）だけ | `crates/autodiff/src/optim/device_store/train_chain.rs:3341` |
| フックの CPU 契約: 各 id が有限・整数・`0 <= id < V` であることを書き込み前に確かめ、違反は `InvalidArgument`。`Err` のとき出力も `grad` も作らない・書かない | `crates/tensor-core/src/backend_ops.rs:5039`・`:5052`・`:5127` |
| 既存 `gather_f32` は出力と同じ形 `[m, D]` の int index（`MetalIndexBuffer`）と `shapes` バッファを要る。`run_gather_f32` は host の `&[i32]` から step ごとに index を作る。f32 の `[m]` の ids はそのまま渡せない | `crates/backend-metal/src/gather_scatter.rs:131`・`:315` |
| Metal でホストから読む経路は `synchronize()` を挟む。同期なしで読むには `unsafe fn as_host_slice`（前提は「同期済み」）を新しい呼び出し元から使う必要があり、記録にない `unsafe` の新設になる。同期を挟むと、積んである forward・backward の GPU 作業をすべて待ち、§6 が退けた「同期回数の増加」に当たる | `crates/backend-metal/src/buffer.rs:310` |
| Tape 経路（参照）の forward は `gather_with_fallback` → `gather_f32`（行のコピー。値は bit そのまま）。backward はゼロ `[V, D]` への `scatter_with_fallback(Add)` → `padding_idx` 行を `0.0` で上書き。`scatter_add_f32` は出力定常方式で、`acc = widen(input[pos])`（ここでは +0）から `j` の昇順に、index が一致した `src` を soft-f64 で加算し、最後に 1 回だけ narrow する。したがって §9 の残リスク（加算順）は**静的には CPU の f64 逐次和と一致する**（実機は未検証） | `crates/autodiff/src/grad.rs` の `with_row_zeroed`・`crates/backend-metal/src/shaders/gather_scatter.metal` の `scatter_add_f32` |
| チェーンは forward を `produce_part` で呼び、`_into` が書き込み前に `Unsupported` を返すと確保版へフォールバックする。Metal は `_into` を実装しない前例に合わせられる | `train_chain.rs` の `produce_part` |
| CE の前例: Metal は `_tracked` で `Ok` を返し、不正ラベルはカーネルが `status` に書いて、同期の完了時に `token` へ `InvalidArgument` を登録する（出力は NaN）。この非対称は CE のフック doc に Metal 固有として明記されている | `backend_ops.rs`（CE のフック doc）・`crates/backend-metal/src/cross_entropy.rs` |
| `token` が立つとチェーンは store を poison し `StorePoisoned` を返す（CPU は書き込み前の `InvalidArgument` で poison しない） | `train_chain.rs` |
| MT-3（`set_buffer_arg_at`）は `origin/main` に導入済み（`encoder_args.rs`。LayerNorm が使用） | `crates/backend-metal/src/encoder_args.rs` |

**判断**: CPU 契約と差が出ない案は「ホストで検査できる経路への限定」だけだが、Metal では同期の増加か、記録にない `unsafe` の新設なしには成り立たない。残る案（status 付き新カーネル・ゼロ行の許容）は CPU 契約と差がある。よって条件 4 に従い所有者へ戻す。

### 20.2 承認を求める案

| 案 | 内容 | `unsafe` | 同期・転送 | CPU 契約との差 |
|----|------|----------|-----------|----------------|
| **(A) 推奨** | status 付きの新設シェーダー 2 本（`shaders/embedding_resident.metal`。別ファイル）。forward は 1 スレッド 1 出力要素で id を復号（有限・整数・`0 <= id < V`）し、不正なら NaN を書き `status = 1`。backward は 1 スレッド 1 `grad` 要素で、`padding_idx` 行は +0、それ以外は `acc = widen(+0)` から `i` の昇順に `id_i == v` の `g` を soft-f64 で加算して最後に 1 回 narrow し上書きする（不正 id はどの行にも一致せず範囲外アクセスしない。加えて `status = 1`）。view 起点は u32 の offset・end 引数（§5 の案 1。MT-3 不要）。結線は MT-1・MT-2 と `encode_with_status` のみ | 0 | 同期 0・H2D 0・D2H 0 | あり（下記） |
| (B) | `gather_f32` の流用＋ids のホスト復号 | 0 | 同期が増える・index の H2D が step ごとに発生 | なし（ただし不採用） |
| (C) | 出所の印＋`as_host_slice` を同期なしで新たに呼ぶ | 新設（記録外） | 0 | なし。`DeviceBufferView` への印で tensor-core の契約変更も要る。別承認・不採用を推奨 |
| (D) | 不正 id をゼロ行として許容 | 0 | 0 | 最大（CPU は `Err`）。不採用 |

(A) の CPU 契約との差（所有者に受け入れを求める点）:

- フックは `Ok` を返し、不正 id は同期の完了時に `token` から `InvalidArgument` として遅れて伝わる。出力は NaN、`grad` は書かれた後になり、チェーンは poison して `StorePoisoned` を返す。CE（#4365）の Metal の扱いと同じで、フック doc に Metal 固有として明記する
- 通常の経路（`upload_embedding_ids`）では不正 id は H2D の前に CPU と同じ `InvalidArgument` で止まる。差が出るのは内部フックを直接呼んだときだけ
- MT-13 は「`gather_f32` の流用（区分 (iii)）＋MT-3」から「新設シェーダー（区分 (iv)）」に変わる。§6 の新設シェーダー一覧に MT-13 は入っていないため、この変更自体も承認対象

### 20.3 案 (A) の実装設計（承認後に #4517 を再開して行う。本節では実装しない）

- 配置: `embedding_resident.rs`（encode 専用 2 関数）・`embedding_device_model.rs`（`plan_*` の純関数とホスト逐語モデル）・`context_cache` への cached 取得・`ops.rs` にトレイトのオーバーライド 2 つ。`_into` は実装せず `Unsupported` のまま（`produce_part` が確保版へフォールバック）。出力は `alloc_zeroed`（escape するため pool は使わない）
- 検査は最初の確保・encode より前に `plan_*` で行う: device とハンドル型・rank・形状・`padding_idx < V`・`offset + V*D` の `checked_add` と論理長・u32 上限・出力範囲と入力 view の非重複（O6）。空の形状は起動しない
- §4.3 の L1〜L4: `resources` に ids・weight 元バッファ・出力（backward は ids・g・grad）を渡す。SAFETY 文言の変更は不要（新しい `unsafe` なし）
- §11.1 の (a)〜(d): 各スレッドは自分の 1 要素だけを書く（重複 id でも競合しない）・添字は `ulong` で view の終端を検査・早期 return は `gid >= numel` のみ（barrier・simd・atomic なし。**§20.7 確認事項 2 で訂正**: 実装は `status` を relaxed store で書く）・`numel == 0` では dispatch しない。既存の `gather_scatter.metal` は変えない（条件 6）
- bit 一致の静的な根拠: forward は行のコピーで `gather_f32` と同じ。backward は `scatter_add_f32` と初期値・加算順・丸めが同じ（寄与が 1 つでも bit コピーへ近道しない。`+0 + (-0) = +0` を揃えるため）。padding 行の +0 は `with_row_zeroed` と同じ
- テスト: Linux の単体テスト（ホスト逐語モデルを `gather_model`＋`scatter_model`＋行のゼロ化と突き合わせ。重複 id・padding あり／なし・`Transposed`・非ゼロ offset・`m = 0`・NaN／±0／inf・検査の書き込み前拒否）・証跡テスト・`#[ignore]` の実機テストと facade の `mod metal`（判定は `Cmp::BitExact`。実測前に `BitOrComposite` へ切り替えない）。Metal の `Unsupported` を期待する既存テストは `git grep` で洗い出して反転する。`DeviceFitCaps` の Metal 層フラグは #4521 まで変えない
- 申し送り: backward は O(V·D·m)。性能改善は対象外

### 20.4 所有者に判断してほしい事項

- (A) を採るか。採る場合は次の 3 点を受け入れるか: (1) 不正 id を `token` 経由で遅れて通知すること（CPU 契約との差）、(2) MT-13 を新設シェーダーに変えること、(3) フック doc を CE と同じ形で改めること
- (C) を検討する場合、tensor-core の契約変更と `unsafe` の新設を別途承認するか
- CUDA の N-6（`docs/backend-cuda-resident-stage23-launch-unsafe-audit.md` §19）と扱いを揃えるか

### 20.5 検証状況

- 静的な調査だけ。Metal 実機・MSL のコンパイルは**未実施**。security-auditor の再監査は、本節についてはコード変更がないため未実施
- 承認前のため、#4520（実機記録）・#4521（`fit_on` 解放）は対象外

### 20.6 所有者の承認（2026-11-28）

所有者は #4517 のコメント（<https://github.com/Fandhe-AI/fandhe-ai/issues/4517#issuecomment-7237564168>。チャットでの回答「承認します」）で、案 (A) を承認した。承認の範囲は次のとおりで、これを超える変更は含まない。

- status 付きの新設シェーダー 2 本（`shaders/embedding_resident.metal`）。view の起点は u32 の offset 引数（MT-3 は使わない）。結線は MT-1・MT-2・`encode_with_status` だけで、**新しい `unsafe` は 0**
- 受け入れた 3 点: (1) 不正 id を `token` 経由で遅れて通知する（CPU 契約との差）、(2) MT-13 を新設シェーダー（区分 (iv)）へ変える、(3) フック doc を CE と同じ形に改める
- (C)（tensor-core の契約変更と `unsafe` の新設）は採らない。CUDA の N-6 と扱いをそろえる
- 実装 PR は §12 の条件（REQ-8・新規 `unsafe` なし・既存 MSL 不変〈条件 6〉）を守り、security-auditor の再監査の結果を本節に追記する。実機テストは `#[ignore]` に分け、Mac mini で main が回す

### 20.7 実装結果（#4517）

| 項目 | 内容 |
|------|------|
| 新設 | `shaders/embedding_resident.metal`（`embedding_fwd_f32`・`embedding_bwd_f32`。ヘルパー `emb_f64_*` は `gather_scatter.metal::gs_f64_*`、`emb_decode_id` は `cross_entropy.metal::ce_decode_target` の接頭辞だけを変えた逐語複製。既存の `.metal` は変更なし）、`embedding_device_model.rs`（`plan_*`・ホスト逐語モデル）、`embedding_resident.rs`（macOS 限定の encode 2 本）、`context_cache::cached_embedding_resident`、`ops.rs` のオーバーライド 2 つ（`_into` は実装せず `Unsupported`。チェーンは確保版へ落ちる） |
| `unsafe` | `crates/backend-metal/src` の `unsafe {`／`unsafe fn`／`unsafe impl`／`unsafe extern`（§16.1 と同じ数え方）は **184 → 184（増減 0）** |
| §4.3 L1〜L4 | `resources` に ids・weight・出力（backward は ids・g・grad）を渡す（L1）。`token` は `encode_with_status` が同一ロック区間で登録（L3）。`m == 0` のダミーはプールから確保し GPU 完了まで繰り延べて返る（L4）。SAFETY 文言の変更なし（L2） |
| §11.1 (a)〜(d) | (a) 各スレッドは自分の 1 要素だけを書く（重複 id でも競合しない）。(b) 添字は `ulong` で、id は bit 列だけで復号し不正値では weight・grad を索引しない。(c) 早期 return は `gid >= numel`／`gid >= total` の 1 形だけ。(d) barrier・simdgroup・threadgroup memory・pragma なし。`numel == 0`・`V*D == 0` では dispatch しない |
| REQ-8 | カーネル側の手動境界検査を維持。ホストは `plan_*` で rank・形状・layout・`padding_idx < V`・`checked_*` の offset・view の範囲・u32 上限（`i32::MAX`）・`grad` と ids・g の別名を、最初の確保・`cached_context()`・encode より前に検査する（`tests/embedding_resident_source_evidence.rs` が順序を固定） |
| 空形状 | CUDA の表にそろえる: `V == 0 && m > 0` は `InvalidArgument`、`m*D == 0` の確保版は空の `[m, D]`（dispatch なし）、`m > 0 && D == 0` は ids を検査しない、backward の `m == 0 && V*D > 0` は範囲を +0 で上書き（ダミーを結線）、`V*D == 0` は何も書かない |
| bit 一致の静的な根拠 | forward は行の bit コピー。backward は `scatter_add_f32` と初期値（+0）・加算順（`i` 昇順）・丸め（最後に 1 回 narrow）が同じ。加算が 1 回でも bit コピーへ近道しない。padding 行は +0。Linux の単体テストで、カーネルの逐語ホストモデルが `CpuBackendOps::embedding_*_device_tracked` と bit 一致すること（重複 id・padding あり／なし・RowMajor／Transposed・非ゼロ offset・NaN／±0／±inf／非正規化数）と、復号が CPU の規則と一致すること（境界ビット列の網羅＋乱択）を固定した |

**view 終端検査の追加（所有者承認 2026-11-29。Codex P1）**: 両カーネルに `ids_end`・`w_end`／`g_end`・`out_end`／`grad_end`（要素単位のバッファ実長。`constant uint&`。fwd は buffer(9〜11)、bwd は buffer(13〜15)）を足し、読み書きの前に `ulong` で `index < end` を検査する（`ew_relu_mask_select_f32` と同型）。範囲外は `status` ＋ NaN（書き込み先が範囲外なら status のみ）。ホストは `end_u32(buf.len())` で渡し、`plan_*` は弱めていない。`unsafe` は 184 のまま。

**確認事項（承認の文言そのままではない選択。所有者への申し送り）**

1. 不正 id があるときの backward の `grad`: §20.2 (A) は「どの行にも一致せず `status = 1`」と書くが、承認コメントは CUDA（範囲全体を NaN）と扱いをそろえるとする。全スレッドが ids を全走査するので、「不正 id が 1 つでもあれば、そのスレッドの要素を NaN にして `status = 1`」とし、両方を満たした（範囲全体が NaN になる。padding 行も）。どちらの形でも `token` が立てばチェーンは poison するので安全性は変わらない
2. §20.3 は「atomic なし」と書くが、`status` の書き込みは `cross_entropy.metal` と同じ relaxed store（複数スレッドが同じ値 1 を書くだけ）になる。fetch 系・barrier は使わない

**検証状況**: Linux の単体テスト（モデル 6 件・証跡 5 件・既存 712 件）・clippy（Linux と `aarch64-apple-darwin`）・クロス型検査（backend-metal の tests と facade の lib tests）は pass。**未検証**: Metal 実機での MSL のコンパイルと実行、Tape との bit 一致の実測（`tests/embedding_device_real_device.rs`・facade の `train_step_chain_embedding_tests_4388::metal` は #4520 で実行。`METAL_REQ2_MEASURED` には何も登録していないので全構成が bit 一致を要求する）。backward は O(V·D·m) で、性能は未計測（対象外）。`fit_on` の E1 と `DeviceFitCaps` の Metal 層フラグは変えていない（#4521）。

### 20.8 security-auditor の再監査

実装エージェントの実行環境からは委譲できなかったため、PR #4589 のレビュー中に main が security-auditor へ委譲して実施した。観点は (a) 全検査が最初の確保・encode より前か (b) `resources` に漏れがないか (c) 新設 MSL が §11.1 (a)〜(d) を満たすか (d) `unsafe` の純増が 0 か (e) 生成ソースが `compile_options()` を迂回していないか、に加えて、複製したヘルパーが元と一致すること（証跡テストで機械検査済み）と `status` の relaxed store の扱い。

**独立再監査（security-auditor。2026-11-29・PR #4589 head `417903d3b`。静的な読み取りのみで、ビルド・MSL のコンパイル・Metal 実機は未実施）**

- 判定: **マージ可（P0・P1 なし）**。§20.6 の承認（案 (A)。status 付きの新設 MSL 2 本・§20.4 の 3 点・CUDA の N-6 とそろえる）の範囲内。本項が §12 条件 7 の独立再監査に当たる。
- `unsafe`: `crates/backend-metal/src` の非コメント行の `unsafe {`・`unsafe fn`・`unsafe impl`・`unsafe extern`（§16.1 の数え方）で 184 → 184。新しい `unsafe`・encode ヘルパーの公開・可視性の拡大はない。結線は既存の `encoder_args::{set_buffer_arg, set_u32_args}` と `encode_with_status` のみ。
- MSL（観点 (c)）: 早期 return は `gid` の範囲検査 1 形のみで、添字は `ulong`、id は整数比較で復号し、不正値では weight・grad を索引しない。`gid / d` の 0 除算はない（host が `d > 0` を保証）。host と MSL の buffer・u32 の引数順は一致する。
- 検査の順序（観点 (a)）: `plan_*`（checked 演算・view 範囲・`i32::MAX` 上限・`padding < V`）と grad の別名検査は、最初の確保・context 取得・encode より前にある。encode 側でも buffer 長を再検証する。
- 不正 id（A08）: forward は該当行、backward は範囲全体を NaN にし、`status` を立てる。同期完了時に `token` へ `InvalidArgument` が登録されるため、勾配は黙って欠けない（CUDA の N-6 と同じ契約）。
- 数値: soft-f64 の `emb_f64_*` は `gs_f64_*` の逐語複製（証跡テストで機械検査）。ホスト逐語モデルと加算順・初期値 +0・丸め 1 回・padding 行 +0 が対応する。tolerance・baseline・`METAL_REQ2_MEASURED` は不変。
- OWASP・公開面: 本番経路に `unwrap`・`expect`・panic の追加はない。依存の変更はない。`tensor-core`・autodiff は doc コメントのみ、facade はテストのみの変更で、Metal の E1 は閉じたまま。実機テストは `cfg(target_os = "macos")` と `#[ignore]` で分かれている。
- P2（本項で対応）: §20.3 の「atomic なし」に §20.7 の訂正を注記した。`docs/README.md` の「未実施」を直した。`embedding_device_model` が `pub mod` であることは `activation_device_model` と同じ前例（内部クレート）で、`lib.rs` のコメントに明記した。
- 申し送り: backward は O(V·D·m) で、本番形状では GPU の watchdog に当たる余地がある。#4520 の実測で時間を記録し、必要なら別 issue にする。MSL のコンパイルと Tape との bit 一致は未実測で、#4520 で確認する（未実測のため Metal の E1 は開かない）。
- P1（Codex。view 終端検査の欠落）への対応: 所有者承認（2026-11-29）で終端検査を追加。範囲外は status＋NaN

**終端検査の差分の再監査（security-auditor。2026-11-29・コミット `f23dfe4f3` を対象。静的な読み取りのみで、MSL のコンパイル・Metal 実機は未実施）**

- 判定: **マージ可（P0・P1 なし）**。
- 添字: forward の `out`・`ids`・`weight`、backward の `grad`・`ids`・`g` のすべての読み書きの前に `ulong` の終端比較がある（加算は `ulong` へ広げてから行う）。backward の `g` は `id == r` の行だけ読むため、読まない行の検査は要らない。
- host と MSL: buffer 番号（forward 9〜11、backward 13〜15）と引数順は一致する。`end_u32` は `u32::MAX` に飽和するが、`plan_*` が各寸法・offset・`m*D`・`V*D` を `i32::MAX` 以下に抑えるため有効な添字は `u32::MAX` 未満に収まり、検査は無効にならない。
- 範囲外は不正 id と同じく `status` の relaxed store に乗り、書ける出力要素は NaN になる（黙って欠けない）。`unsafe` は 184 → 184、本番経路に `unwrap`・`expect`・panic の追加はなく、`end_u32` は private。
- P2（本項で対応）: 証跡テストの `status` store の個数検査が `>= 2` に弱まっていたため、カーネルごとに固定した（forward 4・backward 2・合計 6）。
- 未検証（申し送り）: ホスト逐語モデル（`forward_model`・`backward_model`）は検証済みのプランを前提に終端検査を持たないため、範囲外の経路は Linux のテストでは通らない。挙動は #4520 の実機で確認する。

### 20.9 Mac 実測と判定の切り替え（#4520・所有者決定 2026-11-29）

main `1c0cf829f` を Mac mini（Apple M4・GPU 10 コア・macOS 27.0.1・rustc 1.100.0）で `--release --ignored --test-threads=1` で回した（#4520 のコメント）。

- backend `embedding_device_real_device` の 7 件は、MSL がコンパイルでき、Tape と bit 一致した（重複 id・padding・`Transposed`・非ゼロ offset を含む）。backward は O(V·D·m) だが、最大構成（m=257・V=300・D=37 など）でも 7 件で 0.23 秒で、watchdog には当たらなかった。範囲外の経路（§20.8）は実機でも通していない（テストが範囲外を作らないため）。
- facade `train_step_chain_embedding_tests_4388::metal`: MSE の 10 構成はすべて bit 一致。CE は次の 7 構成で bit 不一致が出た（REQ-2 は全構成で合格）。

| 構成（機材 `metal:Apple M4`） | 比較要素数 | bit 不一致 | 最大絶対差 | 最大相対誤差 | `req2_fail` |
|---|---|---|---|---|---|
| 4388 emb_only_1:ce | 184 | 2 | 1.19e-7 | 9.82e-8 | 0 |
| 4388 emb_linear:ce | 280 | 7 | 2.38e-7 | 1.81e-7 | 0 |
| 4388 emb_mlp_relu:ce | 520 | 12 | 2.38e-7 | 1.46e-7 | 0 |
| 4388 emb_mlp_tanh:ce | 520 | 18 | 1.49e-8 | 1.61e-6 | 0 |
| 4388 emb_ln:ce | 320 | 26 | 2.38e-7 | 4.20e-7 | 0 |
| 4388 emb_padding:ce | 520 | 5 | 1.49e-8 | 9.81e-8 | 0 |
| 4388 emb_fraction:ce | 46044 | 250 | 1.19e-7 | 1.87e-5 | 0 |

- 不一致 0 の CE は `emb_only_0`・`emb_only_2`・`emb_edge_1x1`。MSE と backend の部品単体が一致し、最初の不一致が loss（例 `emb_linear:ce` の step 1 で `1.5138413` と `1.5138415`）に出るので、§23.10 の CE 11 構成と同じく CE 部品の `exp`／`log` 由来と見ている（推測。確定はしていない）。
- **所有者決定（2026-11-29。チャットでの選択。原文「実測した CE 構成を REQ-2 判定に」。記録は #4520 のコメント）**: 上の 7 構成だけを `train_step_chain_activation_tests_4371::METAL_REQ2_MEASURED` に登録し、REQ-2 統一複合判定（全量合格が必須）にする。判定式・tolerance・baseline は変えない。MSE と不一致 0 の CE 3 構成は bit 一致のまま。ほかの機材には流用しない（キーは `metal:Apple M4`）。
- 登録後の実測（Mac mini・2026-11-29・本 PR のコミット `12693307d`。前後の ps でほかのジョブがないことを確認）: `train_step_chain_embedding_tests_4388::metal` 2 件・`train_step_chain_activation_tests_4371::metal` 8 件・`train_step_chain_gelu_tests_4372::metal` 6 件・`train_step_chain_final_activation_tests_4373::metal` 3 件がすべて pass。登録した 7 構成は上の表と同じ値で `judge=Req2`・`req2_fails=0`、ほかの構成は bit 一致のまま。

## 21. 事後監査と所有者の追認（2026-11-28）

### 21.1 経緯

#4547（Conv2d forward）・#4549（MaxPool2d）・#4550（LayerNorm）・#4552（MHA forward）・#4555（MHA backward）・#4558（Sigmoid・Tanh・GELU）は、§12 の条件 7 にある「PR ごとの security-auditor の再監査」を受けないままマージされた。各 PR の本文と本記録の §13〜§19 も「未実施」と書いていた。2026-11-28 に security-auditor が、この 6 件と未マージの #4548（Conv2d backward）を事後に監査した。監査は静的な突合だけで、Mac 実機・MSL のコンパイル・クロスビルドは再現していない。本節はその結果と、それを受けた所有者の判断を記録する。§13〜§19 にある「再監査は未実施」の記述は、本節で置き換える。

### 21.2 監査の結果

| PR | 判定 | unsafe（`crates/backend-metal/src`） | 当たる行 |
|----|------|--------------------------------------|----------|
| #4547 | P0・P1 なし | 186 → 186 | MT-4・MT-16 |
| #4549 | P0・P1 なし | 186 → 186 | MT-6・MT-7（新設シェーダー `pooling_backward.metal`） |
| #4550 | P0・P1 なし | 186 → 184 | MT-3（新設 +1）・MT-8〜MT-10（既存の結線の置き換え −3） |
| #4552 | P0・P1 なし（P2 のみ） | 184 → 184 | MT-11・MT-16・MT-18（新設シェーダー `mha.metal`） |
| #4555 | P0・P1 なし（P2 のみ） | 184 → 184 | MT-12・MT-16・MT-17・MT-18（新設シェーダー `mha_backward.metal`） |
| #4558 | P0・P1 なし（P2 のみ） | 184 → 184 | MT-15（新設シェーダー） |
| #4548（未マージ） | P0・P1 なし。base を取り込んだ後に再確認が要る | 純増 0 | MT-5・MT-16・MT-17 |

- 条件 1・2 を満たす。MT-3 は `&MetalBuffer` を受け、論理長を基準に O1・O2・O3'・O6・O7 の検査をする。`CheckedBufferArg` は `check_buffer_args` の中でしか作れない
- 条件 3 を満たす。生存前提（L1〜L4）は成り立つ。`resources` を retain しており、プールに確保した scratch の返却は `defer_pool_return` で繰り延べる
- 条件 5 を満たす。新設シェーダーはどれも §11.1 (a)〜(d) に合う
- 条件 6 を満たす。既存の MSL カーネルの引数と挙動は変えていない
- 条件 7 のうち、`gemm.rs` を読む監査を済ませた。読んだのは `validate_strided_dims_impl`・`required_span`・`gemm_tiled_bias_act`・`gemm_bias_grad_reduce_f32` で、PR ごとの再監査も本節で満たしたとみなす。クロスビルドと Mac mini での実機確認は、引き続き #4520 で行う
- tolerance・閾値・baseline の変更はなく、「実機検証済み」とも書いていない
- P2 は #4564 に持ち越した

### 21.3 所有者の追認

出典はチャットでの所有者の回答（2026-11-28「追認し事後監査を記録」）。次の使い方は §4・§6 の表になかったが、unsafe を増やさず、既存カーネルの引数と挙動も変えないため、承認範囲に含めて追認する。

1. `mha_scale_f32`（`shaders/mha.metal`）と `mha_add_f32`（`shaders/mha_backward.metal`）を、新設シェーダーとして足すこと
2. MT-17（`gemm_bias_grad_reduce_f32`）を、MHA の bias 勾配（#4555）と Conv2d の dW の N 軸縮約（#4548）に流用すること
3. MT-4（im2col）を、転置器として流用すること（#4550 の転置 g、#4548 の db）
4. `rows == 0` のときに `layer_norm_bwd_dwdb_f32` を起動すること（#4550。dγ・dβ に +0 を書くだけ）

## 22. #4564（事後監査の P2）の対応結果

### 22.1 経緯

§21.2 の事後監査で出た P2 7 件を #4564 で直した。`unsafe` の増減は 0（`crates/backend-metal/src` 全体で 184 → 184。`gemm.rs` 20・`encoder_args.rs` 3・`ops.rs` 0・`im2col.rs` 4 で不変）。`shaders/` の差分は 0（条件 6）。tolerance・閾値・baseline は変えていない。実機は未検証（#4520）。

### 22.2 変更の内訳

| 項目 | ファイル | 内容 |
|------|----------|------|
| MT-16・MT-17 の SAFETY | `gemm.rs` | `dispatch_sync`（関数スコープ）と `ctx.encode`（`resources` の retain。L1）を併記し、行 ID を引用した。`setBytes` は即時複製で生存前提が要らないと明記した |
| モジュール doc | `encoder_args.rs` | `unsafe` の内訳を MT-1・MT-2（移設で 0）・MT-3（+1）・MT-8〜MT-10 の置き換え（−3）に直した |
| split-K 判定の共通化 | `gemm.rs` | `split_k_auto_gates_open`・`split_k_route_for_effective` に集約した。順序と結果は変えていない |
| MHA backward の別名検査 | `ops.rs`・`mha_device_model.rs` | `grads` の裏の MTLBuffer が input・upstream・weight・bias と同一なら `InvalidArgument`。最初の確保・`cached_context` より前に判定する。`Unsupported` は確保版へ落ちる合図のため使わない |
| 活性化 backward の範囲防御 | `activation_chain.rs`・`activation_device_model.rs` | カーネルは範囲外で status を返さず 0 を書くため、防御は `plan_activation_backward` だけであることを doc に書いた |
| im2col の連結 view | `im2col.rs` | `input.len() == in_numel` の厳密要求により view は常に `Err` になることを doc に書いた。検査は緩めない |

### 22.3 SAFETY の棚卸し

| 関数 | 呼び出し元 | 生存前提 | 本 PR |
|------|-----------|----------|-------|
| `encode_dispatch_bias_act` | `dispatch_sync`・`ctx.encode` | 併記 | 直した |
| `encode_dispatch_bias_grad_reduce` | `ctx.encode` | `resources` の retain | 参照先を自己完結に直した |
| `encode_dispatch_tiled` | `dispatch_sync`・`ctx.encode`（`encode_tiled_plan` 経由） | 併記 | 直した |
| `encode_dispatch`・`encode_dispatch_f16`・`encode_splitk_reduce`・`encode_dispatch_tiled_f16` | `dispatch_sync` | 関数スコープ | 変更なし（`dispatch_sync` 専用） |
| `encode_dispatch_tiled_hfrag` | 両方 | 既に併記 | 変更なし |

### 22.4 `numel == 0` の突き合わせ（活性化 forward・backward）

| バックエンド | 確保版 | `_into` 版 |
|--------------|--------|-----------|
| Metal | plan が shape・offset・範囲を検査した後、同 shape の空バッファを成功で返す（encode しない） | 既定の `Unsupported` |
| CPU | device・ハンドル型を検査した後、空の `Vec` を同 shape で包んで返す | `Unsupported` |
| CUDA | ハンドル型・世代・poison を検査した後、`alloc_zeroed` で同 shape を返す | `Unsupported` |

確保版が同 shape の空バッファを成功で返す点で 3 者は揃っている。違うのは空形状のときの前段検査（Metal は offset の範囲、CUDA は世代、CPU はハンドル）だけで、不一致は見つからなかった。

### 22.5 申し送り

- #4517 で `shapes_buf`（`MetalIndexBuffer`・`constant uint*`）を offset 付きで結線する場合の前提: MT-3（`set_buffer_arg_at`／`check_buffer_args`）は `&MetalBuffer` だけを受け、`MetalIndexBuffer` を受ける口がない（§12 条件 1 は両方を受ける形を想定していた）。offset 付きで結線するには MT-3 の拡張（新しい `unsafe` の要否を含む）を別に承認する必要がある。offset 0 のまま MT-1 で結線する場合は、`resources` へ `.raw()` で渡し忘れないことが L1 の前提になる。本 PR では実装しない

### 22.6 再監査の結果（PR #4569）

- 実施日 2026-11-28。対象 sha `15522de5d74ef78f43c92b24c8f7ef35e02391de`。静的突合のみ（Metal 実機・cargo は未実行。CI は全 SUCCESS）
- 判定: マージ可（P0・P1 なし）。`unsafe` 数（`backend-metal` の `src`、コメント除外）は 184 → 184
- #4564 の P2 7 項目はすべて直っていた: MT-16・MT-17 の SAFETY、`encoder_args.rs` の doc、`auto_route_is_split_k` の判定式の共通化（評価順・経路選択は元と同じ）、MHA backward の `grads` 別名検査（ポインタ比較・`InvalidArgument`・確保の前。ヒープ共有による別名は検出しない）、範囲外 0 書き込みの doc と `numel == 0` の突き合わせ、`im2col.rs` の厳密長検査（doc のみ）、MT-3 の `MetalIndexBuffer` の口（§22.5）
- §12 の 7 条件は維持（shaders・Cargo・spec の差分 0、「実機検証済み」と書いていない）。REQ-8 は緩めていない
- 新しい P2:
  1. `resident_stage23_post_audit_source_evidence.rs` の `fn_body` の終端検出に `pub fn` がなく、本文がファイル末尾まで伸びて偽陽性になり得た。本 PR で直した（可視性・`async` の各形を追加し、次の関数を含まないことをテストで確認）
  2. `mha_device_model::check_grads_not_aliased` が `pub` だった。呼び出しは `ops.rs` と同モジュールの単体テストだけだが、`ops.rs` の呼び出しは `cfg(target_os = "macos")` 限定のため、`pub(crate)` に下げると Linux のビルド（CI の clippy `-D warnings`）で `dead_code` になる。`#[allow]` で黙らせず、同モジュールの `plan_*` と同じ `pub` に留める（backend-metal は内部クレートで facade の公開面には出ない）。理由は関数の doc に書いた。対処不要として閉じる
  3. `ops.rs` の別名検査は後段の `Unsupported` 判定より前にあり、先に `InvalidArgument` を返す。契約違反を先に拒む意図どおりなので対処不要


## 23. #4576（常駐チェーンの Sigmoid・Tanh・GELU を Tape と揃える）の実装結果と判定の切り替え

対象は #4522 の活性化部品（親 #4488）。使った行は MT-15（新設シェーダーと生成 MSL）の範囲内で、承認は §12 のまま。本節について新しい承認は得ていない。節番号は §22 の次を使った。並行 PR が §23 を取った場合はマージ順で振り直す。**Mac 実機（Mac mini・Apple M4）の実測結果と、所有者決定（2026-11-28）による判定の切り替えは §23.10**。逆アセンブル由来の `expf` の再現は取り下げた（§23.10）。

### 23.1 経緯

#4520（Mac mini・main `489ee911a`）の実測で、Sigmoid forward が Tape と 1 要素以上 bit 不一致（最大絶対差 5.96e-8）だった。backend の `activation_device_real_device` は最初の Sigmoid の assert で止まり、GELU 以降は未測定。facade の #4371・#4372・#4373 は Tanh の MSE 2 構成だけが一致し、CE を含む構成が不一致だった。所有者の決定は 3 点: (1) 判定を緩めない（REQ-2 へ切り替えない）(2) Tape 側は変えない (3) 揃えられない場合は止めて所有者へ戻す。

### 23.2 原因

| 部品 | Tape が計算する場所と式 | 旧・常駐チェーン | 状態 |
|---|---|---|---|
| Sigmoid forward | ホストの `eval::sigmoid_scalar`（符号分岐形。`f32::exp` = ホスト libm の `expf`） | 同じ分岐形を `metal::precise::exp` で計算 | **実測で不一致**。式・演算順は同じで、`exp` の実装（ホスト libm と MSL）の違いが原因 |
| Tanh forward | Metal `ew_tanh_f32`（`metal::precise::tanh`） | 同じ式 | 実測で一致（4 形状）。変更なし |
| GELU forward | Metal の生成カーネル（`scalar_op_source`） | prelude・式は同じ文字列 | 未測定（一致の見込み）。変更なし |
| Sigmoid／Tanh backward | 係数 `v*(1-v)`／`1-v*v` も上流勾配との積もホストの f32 | GPU の f32 演算 | 未測定。正規数なら一致の見込みだが、GPU の flush-to-zero で非正規数が 0 になれば不一致（MSL は FTZ を許容する）|
| GELU backward | ホストの `gelu_erf_grad`（f64 の A-S erf と f64 `exp`。最後に 1 回 f32 へ丸める）に f32 の積 | f32 で同じ式 | **構造上不一致**（MSL に `double` が無い）|

CE を含む facade 構成の不一致は**活性化とは別の原因**: #4365 の記録（`docs/compat-gpu-fit-entry-decision.md`）で、Metal の SGD × CE は ReLU だけの構成でも Tape と bit 一致しないと実測済み（CE 部品の `exp`／`log` がホスト libm と違う）。測定済みなのは Sigmoid forward の不一致と Tanh MSE の一致だけで、ほかは構造からの推定。

### 23.3 直し方

Tape と同じ IEEE の演算列を、整数演算の soft-f64 で GPU 上に再現する（浮動小数点命令を使わない）。

- f32 の `+ - * /` は「f32 → f64（無損失）→ soft-f64 演算（最近接偶数丸め）→ f32 へ 1 回丸め」。仮数 53 ≥ 2×24+2 なので二重丸めは直接の f32 演算と結果が変わらない（Figueroa の条件）。非正規数は `narrow` が正しく扱い、GPU の FTZ に依存しない
- 分岐（`x >= 0.0`・`x < 0.0`）はビット列の整数演算で、ホストの f32／f64 の意味どおり（NaN・±0 を含む）に判定する
- `exp` は fdlibm `e_exp.c` の演算列（引数縮約 + 有理近似。誤差 1 ulp 未満）を soft-f64 だけで組んだ `act_f64_exp`（反復なし）。Sigmoid forward は `narrow(act_f64_exp(widen(x)))`（正しく丸める `exp`。Tape が使う macOS の `expf` との食い違いは §23.10）とし、GELU backward は erf 内の `exp(-ax*ax)` と pdf の `exp(-0.5*x*x)` に使う。ほかの f64 演算（Horner・除算・加算）は `gelu_erf_grad` と同じ順序
- 基礎演算 `act_f64_*` は `batch_norm.metal` の `bn_f64_*` の接頭辞違いの逐語複製（ドリフトガード: `activation_chain_source_evidence.rs`）
- Tanh forward・GELU forward の生成ソースは変えていない。Tape 側（`autodiff`・`tensor-core`）・`elementwise.metal`・`scalar_op_source` の差分は 0

### 23.4 変更の内訳

| 行 ID | 変更 | `unsafe {` の増減 |
|---|---|---|
| MT-15 | 新設 `shaders/activation_chain_soft_f64.metal`（関数群のみ・カーネルなし）。`activation_chain_backward.metal` は `act_*_bwd` を呼ぶ形（f32 の erf 複製を削除）。`activation_device_model.rs` で soft + backward を連結（`BACKWARD_MSL_SRC`）し、Sigmoid forward の生成ソースの先頭へ soft を置く。固定の `&'static str` の連結だけで外部入力は入らない | 0 |
| 検証 | 新設 `activation_soft_model.rs`（GPU 非依存のホストモデル。`Soft`＝GPU と同じ整数実装、`Native`＝同じ演算列をハードウェア f64 で実行）、`tests/activation_soft_model_exhaustive.rs`（G1。`#[ignore]`）、`tests/activation_device_real_device.rs`（G2 の GPU 全数照合を追加・不一致を出し切る集計方式へ変更。`#[ignore]`・macOS） | 0 |
| テスト | facade の `mod metal`（#4371・#4372・#4373）を loss ごと（MSE／CE）に分割。`Cmp::BitExact` は変えていない（実装時点。§23.10 で実測した構成だけ `Cmp::Tally`〈REQ-2 判定〉へ変更） | 0 |

`crates/backend-metal/src` 全体の `unsafe {`／`unsafe fn`／`unsafe impl`／`unsafe extern`（§17.1 と同じコマンド）は **184 → 184**（純増 0）。tolerance・閾値・baseline は変えていない（判定の切り替えは §23.10。実装時点では `Cmp`・`REQ2_MEASURED` は未変更だった）。

### 23.5 §11.1 の (a)〜(d) と REQ-8

- (a) 1 スレッドが出力 1 要素だけを書く (b) 添字 `ulong`・`gid >= numel` の早期 return・`g_off + gi < g_end`／`v_off + idx < v_end` の検査・範囲外は 0 を書く、は変更なし (c) barrier・simd 演算・threadgroup memory・atomic・pragma（forward）なし (d) ホストの起動条件は変更なし
- ループはデータ非依存の固定回数のみ（`act_f64_div64_wide` の 128 回。`act_f64_exp` は分岐だけで反復しない）。GPU がデータ依存でハングする経路を作らない。`tests/activation_chain_source_evidence.rs` で固定した

### 23.6 性能への影響（**未計測**）

soft-f64 の `exp` と除算は要素あたりの命令数が多い（旧 `metal::precise::exp` より大きい）。常駐チェーンの活性化はチェーン全体の一部で、規模が小さい構成では問題にならない見込みだが、計測していない。性能の悪化が問題になった場合は所有者へ戻す（判定を緩める方向では解決しない）。

### 23.7 検証状況

- **検証済み（Linux）**: ホストモデルの単体テスト。ホストの `expf`／`f64::exp` を差し込んだモデルは `sigmoid_scalar`・`gelu_erf_grad` と **全 2^32 の f32 入力で bit 一致**（`model_with_host_exp_matches_tape_over_all_f32`。演算列・演算順・分岐・非正規数の再現の全数証明）。f32 の 4 則は抽出入力（特殊値を含む）でハードウェアと bit 一致。soft／native の bit 一致。MSL の転記は、soft ファイルを C++ 互換のシムでコンパイルして Rust モデルと 80 万入力で bit 一致を確認した（一時検証で、リポジトリには入れていない）。clippy・`aarch64-apple-darwin` のクロス型検査
- **Linux（glibc）での参考値**（G1 の合否ではない）: 新設 `exp` を使うモデルと glibc のホスト関数の全数照合は、GELU の係数が 0 件不一致、Sigmoid forward が 83,489 / 2^32 件の不一致。`expf` 単体では 170,648 件の不一致で、抽出入力ではその全件で新設 `exp` の結果が `f64::exp` を f32 へ丸めた値と一致している。すなわち glibc の `expf` が正しく丸められない入力で食い違っている。macOS の `expf` の結果は Mac 実機の全数照合で確かめた（§23.10）
- **Mac 実機の結果**: §23.10（G1・G2・backend・facade の metal テストを Mac mini で実行済み）
- Mac mini で main が実行する（正は結果が出た後に本節へ追記）:
  - G1: `cargo test -p fandhe-ai-backend-metal --release --test activation_soft_model_exhaustive -- --ignored --nocapture --test-threads=1`（新設 `exp` モデル vs macOS のホスト関数。**不一致が 1 件でもあれば所有者へ戻す**。例外表で埋めない。一致は測った macOS・libm の版に限る。**§23.10 で契約を変更: 合否は GELU の係数のみで、Sigmoid forward と `expf` 単体の不一致は件数の記録だけ**）
  - G2: `cargo test -p fandhe-ai-backend-metal --release --test activation_device_real_device -- --ignored --nocapture --test-threads=1`（`gpu_matches_soft_model_over_all_f32` は GPU と全 2^32 照合、ほかは Tape との照合）
  - facade: Cargo の位置引数のフィルターは 1 個だけなので、次の 3 つのコマンドに分けて回す（テスト名は loss ごとに分割: `…_mse`・`…_ce`）
    - `cargo test -p fandhe-ai --release --lib train_step_chain_activation_tests_4371::metal -- --ignored --nocapture --test-threads=1`
    - `cargo test -p fandhe-ai --release --lib train_step_chain_gelu_tests_4372::metal -- --ignored --nocapture --test-threads=1`
    - `cargo test -p fandhe-ai --release --lib train_step_chain_final_activation_tests_4373::metal -- --ignored --nocapture --test-threads=1`

### 23.8 所有者へ戻す事項

1. **CE を含む facade の metal 構成（所有者が選択肢 (a) を承認〈2026-11-28〉。§23.10 で実施済み）**: #4365 の実測で Metal の CE は Tape と bit 一致しない（REQ-2 は合格）。活性化を直しても、#4371・#4372 の CE 側は `Cmp::BitExact` のままでは pass しない見込み。選択肢: (a) CE 側だけ、#4365 と同じ実測後の REQ-2 判定にする（判定方式の変更なので所有者承認が要る）(b) CE 部品も soft-f64 の `exp`・`log` で bit 一致させる（別 issue）。本 PR は `Cmp` を変えない
2. **G1 で不一致が出た場合**: 入力・件数・macOS の版を記録して止め、所有者へ戻す。macOS の `expf` が正しく丸められない入力があれば、同じ結果を再現するには macOS の libm の挙動を別途特定する必要がある
3. **GELU forward が Mac で一致しなかった場合**: 生成カーネルの外形の違いによるコンパイル結果の差が疑われる。Tape 側は変えられないため記録して戻す
4. 受入基準の「Mac の全件 pass」は、1 の判断（承認済み）と §23.10 の実測で満たした。PR 本文は Mac の全件 pass の後に `Closes #4576` とした

### 23.9 security-auditor の再監査

再監査（security-auditor・2026-11-28・head 98a3cb4aa・静的）: P0 0 件・P1 0 件・P2 2 件。新規 unsafe 0（184 → 184）。REQ-8 の範囲検査は維持。Tape 側の差分 0。Cmp・tolerance・baseline 不変（当時）。P2-1: PR 本文の Closes を Refs へ是正。P2-2: リポジトリ外の一時シム照合は G1・G2 の実測まで参考値。

追加コミット（判定の切り替え。§23.10）は main が改めて再監査する。

- 追加コミット `41bf75180` の再監査（security-auditor・2026-11-28・静的）: P0 0 件・P1 0 件・P2 3 件（§23.4・§23.7 の旧記述と §23.10 の Tanh・GELU の書き方。本節の直後のコミットで注記を足した）。新規 `unsafe` 0（src の差分は doc コメントのみ）。REQ-2 への切り替えは「機材キー＋構成名」の登録に限り、未実測の機材・未登録の構成は bit 一致。判定関数・定数は tensor-core の正本（`composite_close_f32`）で、非有限・同じ NaN は不合格。`Cmp::Tally` は集計だけで合否は `Verdicts::record` が決める。G1 の合否は GELU の係数に限り、Sigmoid forward と `expf` は記録のみ。Apple のバイナリ由来の内容はコード・docs・テストにない。Mac の実測値は監査側では再現していない（記録のとおり受容）。

### 23.10 Mac 実測と判定の切り替え（所有者決定 2026-11-28）

#### 決定

- 逆アセンブル由来の `expf` の再現（macOS のライブラリの解析に基づく実装）は、所有者の判断で**取り下げた**。本リポジトリのコード・コメント・docs・コミットメッセージ・PR 本文に Apple のバイナリ由来の値・演算列・テーブルは含めない
- 判定の切り替えは §23.8 項 1 の選択肢 (a) にあたり、所有者が承認した。**Sigmoid と CE は、Mac で実測した構成だけ REQ-2 統一複合判定（`composite_close_f32`。全量合格が必須）へ切り替える**。Tanh・GELU・ReLU は bit 一致のまま。MSE 構成は（Sigmoid 由来の 3 件を除き）bit 一致のまま。活性化単体の bit 一致は、backend の random・G2 の全数照合と MSE 構成で担保する。CE を含む構成（Tanh・GELU の CE を含む）は、原因が CE 部品のため構成単位で REQ-2 判定になり、その構成では Tanh・GELU 自身の bit 一致は検査しない
- tolerance（`RELATIVE_TOLERANCE` 1e-3・`ABSOLUTE_RESCUE_THRESHOLD` 1e-5）・判定式・baseline は変えていない。REQ-2 の判定関数は tensor-core の正本をそのまま使い、新しい比較式は作っていない。非有限は不合格で、同じ NaN・同符号の inf も REQ-2 側では合格にしない
- 未実測の機材（M4 Max 等）は bit 一致のまま。機材は `MetalDeviceProvider::select` の `DeviceInfo::name`（`"metal:Apple M4"`）で区別する

#### 原因

Tape（ホスト）の Sigmoid は macOS の `expf` を使う。この `expf` は正しく丸められない入力を持ち、全 2^32 の f32 入力のうち 2,041,856 件（約 0.048%）で、正しく丸める `exp` の結果（常駐チェーンが使うもの）と食い違う（G1 の診断。例の入力ビット列: `0x337ffff1`〜`0x337ffff8`）。Sigmoid forward では 1,002,563 件（約 0.023%）の入力で Tape と bit が違う。dX の不一致は forward の `y` のずれに起因する（同じ構成として扱う）。CE 構成は、Metal の CE 部品の `exp`／`log` が Tape のホスト計算と違うこと（#4365 と同じ原因）。

#### Mac mini（Apple M4・macOS 27.0.1）の実測（`--release`・`--ignored --test-threads=1`）

- G2（`gpu_matches_soft_model_over_all_f32`）: Sigmoid forward・Sigmoid／Tanh／GELU backward の GPU とホストモデルの不一致は全 2^32 入力で **0 件**
- G1（`new_exp_model_matches_tape_over_all_f32`）: GELU の係数（`gelu_erf_grad`）は全 2^32 入力で **0 件**不一致。Sigmoid forward は 1,002,563 件・`expf` 単体は 2,041,856 件の不一致（記録だけ。合否に使わない。**G1 に Tanh の全数照合はない**）。G1 の合否の範囲を GELU の係数に限ったのは本 PR の変更（Sigmoid は REQ-2 とする所有者決定に沿う）
- backend `activation_device_real_device`: 7 件 pass。`offset_views`・`many_calls`・`special_values`（Tape と bit 一致）・Tanh・GELU の random は bit 一致のまま全量一致。Sigmoid の random は形状 (1,1)・(3,5)・(16,33) が bit 一致、(64,70) だけ不一致

| 構成（機材 `metal:Apple M4`） | 比較要素数 | bit 不一致 | 最大絶対差 | 最大相対誤差 | `req2_fail` |
|---|---|---|---|---|---|
| backend sigmoid random (64,70)（forward・dX・gT 両方） | 17920 | 42 | 3.58e-7 | 2.24e-6 | 0 |
| 4371 sigmoid_plain:ce | 4172 | 67 | 2.38e-7 | 1.25e-4 | 0 |
| 4371 sigmoid_momentum:ce | 4172 | 109 | 4.77e-7 | 3.05e-6 | 0 |
| 4371 sigmoid_momentum:mse | 4172 | 13 | 7.45e-9 | 2.45e-7 | 0 |
| 4371 tanh_plain:ce | 4172 | 60 | 7.45e-9 | 1.15e-5 | 0 |
| 4371 tanh2_nesterov:ce | 5452 | 134 | 2.38e-7 | 4.43e-6 | 0 |
| 4371 mixed:ce | 7196 | 97 | 2.38e-7 | 6.63e-7 | 0 |
| 4371 switching:ce | 10521 | 284 | 1.49e-8 | 1.40e-5 | 0 |
| 4371 switching:mse | 10521 | 3 | 1.16e-10 | 2.02e-7 | 0 |
| 4372 gelu_plain:ce | 4172 | 31 | 2.38e-7 | 1.79e-5 | 0 |
| 4372 gelu_momentum:ce | 4172 | 45 | 2.38e-7 | 1.50e-6 | 0 |
| 4372 gelu2_nesterov:ce | 5452 | 52 | 2.38e-7 | 1.84e-6 | 0 |
| 4372 mixed_gelu:ce | 7196 | 60 | 4.77e-7 | 1.76e-6 | 0 |
| 4372 mixed_gelu:mse | 7196 | 4 | 5.82e-11 | 7.86e-8 | 0 |
| 4372 switching_gelu:ce | 9018 | 95 | 2.38e-7 | 1.93e-6 | 0 |

- 登録は上の構成だけ（facade は `train_step_chain_activation_tests_4371::METAL_REQ2_MEASURED` の 14 構成。backend は `REQ2_MEASURED` の 1 構成）。1 回目の実測（登録なし・非停止集計）で bit 不一致が出た構成と一致する。構成名は run ごとに付けたラベル。MSE の 3 件（4371 sigmoid_momentum・switching、4372 mixed_gelu）は Sigmoid 由来、CE の 11 件は CE 部品の `exp`／`log` 由来（GELU・Tanh の差ではない）
- ほかの構成は bit 一致のまま pass: 4371 の sigmoid_plain:mse・tanh の MSE 2 件・mixed:mse、4372 の gelu の MSE 3 件・switching_gelu:mse、4373 の末尾 ReLU・Sigmoid・Tanh（MSE）、backend の Tanh・GELU
- 登録後の最終実測（Mac mini）: backend 7 件・4371 の metal 8 件・4372 の metal 6 件・4373 の metal 3 件・`fit_on_parity_tests_4378::metal` 5 件・G1（`new_exp_model_matches_tape_over_all_f32`）1 件がすべて pass。登録した構成はいずれも `req2_fail=0`
- backend の `special_values_match_tape_bits` が出力する `req2_fail`（2〜6 件）は、同じ NaN・inf のクラス一致の要素を REQ-2 側で不合格に数えたもの。この試験の合否は bit 一致（不一致 0 件）で、REQ-2 は使っていない

#### 変更の内訳

- facade: `Cmp::Tally`（落とさず `Req2Tally` へ集計）を `train_step_chain_activation_tests_4371.rs` に追加（macOS 限定）。構成別の判定表 `METAL_REQ2_MEASURED`・純関数 `judge_for_metal_key`・`verdict` と、集計を出力し終えてから合否を決める `Verdicts`。Linux の単体テスト（`judge_tests`）で、未実測機材（`metal:Apple M4 Max`・`metal:unknown`）が bit 一致になることと、同じ NaN・非有限を REQ-2 で合格にしないことを固定した。4372・4373 の metal テストも同じ判定に揃えた
- backend: `activation_device_real_device.rs` の `random_cases_match_tape_bits` を（機材, 活性化, 形状）の判定表に変更。ほかのテストは bit 一致のまま
- `activation_soft_model_exhaustive.rs`: G1 の合否を GELU の係数に限り、Sigmoid forward は件数の記録だけにした
- `unsafe`: `crates/backend-metal/src` は 184 → 184（増減 0）。依存・Tape 側・`docs/spec` の変更なし

## 24. #4521（fit_on の E1 を Metal で解除）の実装結果

facade のみの変更で、`unsafe`・依存・シェーダーの追加はない。使った行・承認は §12 のまま。本節について新しい承認は得ていない。

- `crates/backend-metal/src` の `unsafe`（`unsafe {`・`unsafe fn`・`unsafe impl`・`unsafe extern`）は 184 → 184（増減 0。§17.1 と同じ数え方）。facade も純増 0。
- §19.4 の「#4520／#4521 で `resident_activations` を true」とは異なる判断をした: 本 issue の受け入れ条件は段階 2・3 の層で、`fit_on` 層の Metal 活性化の結合テストが無いため false のまま。開けるかは所有者の判断（→ #4606 で解消。§25）。
- 新設した E1 の検査は 2 つ（CNN・ノード経路の Adam 拒否 `node_chain_adam`、LayerNorm の `hidden <= 2^24`）。いずれも拒否側（fail-closed）に倒す検査で、受理範囲を広げるものではない。
- security-auditor の監査（head 0f876026eb84bb560620624a485f1295fafe3dc6・読み取り専用・2026-11-29）: 実施済み。結論は P0・P1 なし。
  - `crates/backend-metal/src` の `unsafe (\{|fn|impl|extern)`（`git grep -hE` の行数。§17.1 の数え方とは別で絶対値は 184 と一致しない）は main 193 → head 193（差 0）。PR の追加行にも一致は 0 行。facade・autodiff も純増 0。
  - 能力表 `metal_fit_caps` を backend 側の検証と突き合わせた。確認した検証は次の 3 つ。これがあるので E1 を開いても未検証の形状は渡らない。
    - LayerNorm: hidden 上限（2^24。`layer_norm_device_model::LN_DEVICE_MAX_HIDDEN_EXACT_F32` を参照）
    - Embedding: 次元上限と `checked_mul` による桁あふれ検査、不正 id を NaN・status で返す経路
    - MHA・CNN: plan 段階の検証
  - 活性化・TransformerEncoder・Mean・ノード経路の Adam は拒否のまま。
  - 本番経路に新規の unwrap/expect・算術はなく、依存・workflow・秘密情報の変更もない。
  - Metal 実機の `#[ignore]` テスト（`fit_on_cnn_tests_4494::metal`・`fit_on_seq_layers_tests_4495::metal`・`fit_on_mha_mix_tests_4536::metal`）は Mac mini（Apple M4）で実行した。
  - head 0f876026e の結果は 13 件 pass、4 件 fail。fail は CE 構成の 4 件で、同一デバイスの Tape 参照と bit 一致しなかった。
    - `metal_cnn_ce_matches_tape_reference_with_step_lr`
    - `metal_cnn_validation_and_accuracy_match_tape_reference`
    - `metal_early_stopping_restore_and_checkpoint_match_reference_epochs`
    - `metal_seq_layers_match_the_same_device_tape_reference` の構成 A
  - 承認記録 #4361 issuecomment-7088709078 の決定 2 に従い、CE 構成の浮動小数点値を同一デバイスの Tape 参照と REQ-2 統一複合判定で比べるよう変えた。CUDA の `on_cuda_ce` と同じ形で、tolerance は変えていない。MSE 構成と離散結果は完全一致のまま。
  - 変更後（a84a4a26d）は 3 モジュール 16 件がすべて pass した。
  - CE の bit 不一致と最大絶対誤差は次のとおり。いずれも REQ-2 で合格した。
    | テスト | bit 不一致 | 最大絶対誤差 |
    |---|---|---|
    | CNN ce step_lr | 395/1172・316/1172 | 2.4e-7 |
    | CNN ce validation | 320/1172 | 1.2e-7 |
    | 系列 A | 19/156・29/156 | 6.0e-8 |
  - MSE 構成（CNN mse、系列 B・C・D、MHA 混在 4 構成）は Tape 参照と bit 一致（不一致 0）。

## 25. #4606（fit_on の E1 で Metal の Sigmoid・GELU を開く）の実装結果

facade のみの変更で、`unsafe`・依存・シェーダー・backend の変更はない。使った行・承認は §12 のまま。本節について新しい承認は得ていない。根拠は人の作業 #4602 の所有者決定（案 (a)。`fit_on` の層の結合テストを足したうえで Sigmoid・GELU を開く。Tanh は拒否のまま）。

- **開けたもの**: `metal_fit_caps()` の `resident_activations` を true にした。Dense 経路・ノード経路（LayerNorm・Embedding を含む列の `Linear(act)`）・検証データの eval チェーンを同時に開く。
- **Tanh のゲート**: `DeviceFitCaps::resident_tanh` を新設した（Metal は false。CPU・CUDA は true、ROCm・未登録は false。他のフラグから導出しない）。`check_device_activations` は `check_device_activations_with_caps` へ委譲し、Linux CI から Metal の表を検査できるようにした。`fit_on_parity_tests_4523` の `rejected_metal_activation` は変えず、引き続き拒否される。
- **拒否のまま**: Metal の Tanh・TransformerEncoder・Mean・Adam × 段階 2・3。
- **unsafe**: `crates/backend-metal/src` は 184 → 184（増減 0。§17.1 の数え方）。facade も純増 0。シェーダー・境界検査は触れていないため、issue の制約による再監査は必須ではない。受理範囲を広げる変更（E1）のため、レビュー時の security-auditor の読み取り監査の結果は PR に記録する。
- **テスト**: Linux CI の純関数テスト（`fit_on_precheck_tests_4375::metal_caps_accept_sigmoid_gelu_and_reject_tanh_on_dense_and_node_routes`）、CPU で回る構成表（`fit_on_parity_tests_4378::cpu_metal_act_cases_*`・`fit_on_seq_layers_tests_4495::act_node_fit_on_*`）、Metal 実機の `#[ignore]` テスト（`fit_on_parity_tests_4378::metal::act_*`・`fit_on_seq_layers_tests_4495::metal::metal_node_activation_*`）。判定は浮動小数点値が bit 一致、CE の構成に限り `CE_REQ2_MEASURED_KEYS` の機材だけ REQ-2、離散結果は完全一致。登録表・tolerance・RULE は変えていない。
- **Mac 実測**: 測ったツリー `7179cb2ab`（main + #4610 + #4611）・Apple M4・`--release --ignored --test-threads=1` で実測した（2026-11-30）。bit 一致を外れたのは `fit_on_seq_layers_tests_4495::act_node_mse_matches_tape_reference` の `C-sigmoid-tape` だけで、`final_params` 60 要素のうち 1 要素が不一致、最大絶対誤差 5.820766091346741e-11（REQ-2 内）。loss・step_loss・val_loss・val_logits・predict・予測クラスは bit 一致。3 回測って 3 回とも同じ。`C-gelu-tape` と Dense 経路（4378 `act_*`）の MSE 2 構成は bit 一致、CE（`A-*-tape`・4378 の CE）は `CE_REQ2_MEASURED_KEYS` の範囲で REQ-2 合格、回帰（4494・4523・4536・4371・4372・4373 の Metal）は pass。RULE-mlp-4393 §6 に従って所有者へ戻し、2026-11-30 に所有者が `C-sigmoid-tape` の 1 構成だけを REQ-2 判定へ登録することを承認した（記録 https://github.com/Fandhe-AI/fandhe-ai/issues/4606#issuecomment-7267755361 、チャットでの選択の原文「C-sigmoid を登録 (推奨)」）。登録は `fit_on_seq_layers_tests_4495.rs` の `REQ2_MEASURED_4606_NODE_MSE`（`("metal:Apple M4", "C-sigmoid-tape")` の 1 件。CPU の CI で中身と引き当てを固定）。C-gelu と Dense の MSE は bit 一致のため登録しない。unsafe・シェーダー・backend は変えていない。

## 26. #5040（conv の fwd・dX を統合 simdgroup GEMM で流す）の実装結果と監査

対象は `MetalBackendOps` の conv2d の fwd・dX（親 #5039）。使った行は **MT-19（k-major im2col／col2im の入口。区分 (ii)）・MT-20（並べ替えの新設シェーダー 2 本。区分 (i)）・MT-21（統合 GEMM の 2 段 API。MT-16 の流用）**で、ブロック増減はいずれも 0。決定記録は `docs/backend-metal-conv-simdgroup-decision.md`。承認は §12 の範囲内で、監査記録の追記と security-auditor の監査で足りるとする所有者判断（計画 `5039` の点 10）による。本節について新しい承認は得ていない。

### 26.1 `unsafe` の数

`git grep -o 'unsafe {' -- crates/backend-metal` の数は前後とも 181（増減 0）。§17.1・§24 の数（184・193）とは数え方が違うので絶対値は比べない。差分の追加行に `unsafe` の語は無いため、どの数え方でも増減は 0。

### 26.2 MT-19 の前提（`col_ld` を index 3 へ先に結線）

- `encoder_args::set_u32_arg`（MT-2）で空き index 3 に `col_ld` を結線し、その後に既存の dispatch 関数（`Im2colDims` の `setBytes`。既存ブロック）へ k-major のパイプラインを渡す。既存の `unsafe` ブロックも関数も変えない。
- 「引数テーブルが `setComputePipelineState` の後も残る」前提は、**M4 の実機で pad 列ありの B=53 を含む形で確かめた**（`conv_simdgroup_real_device_tests_5040`。新旧 bit 一致）。ほかの機種は未確認。この前提が崩れる機種では `setBytes` の +1 が要り、(iv) 新設として承認を取り直す。

### 26.3 security-auditor の監査（`d5566e134` に対して。読み取り専用）

HIGH 0・MEDIUM 1・LOW 4。切り替えの公開面を除き `89f2fa4c8` で是正した。

| 重さ | 指摘 | 是正 |
|------|------|------|
| MEDIUM | 並べ替えの encode 入口での再検査（計画側の判定の繰り返し）が必要 | 入口で `ConvSimdgroupGeometry::dims_valid`（計画と同じ式）を再検査する |
| LOW | 計画時のバッファ長の照合 | 計画に `a_len`・`b_len`・`c_len` を持たせ、最初の encode より前（`773579700`）と encode 入口で照合する |
| LOW | `p > 0`・`n_batch > 0` | 検査する |
| LOW | `dims` と幾何の整合 | `dims.n_batch`・`dims.p` と計画の幾何の一致を検査する |
| LOW | 切り替えの公開面 | 是正しない。`__set_conv_simdgroup_enabled` と `__diagnostic_conv_route_counters` は既存の `split_k_runtime` と同じく `#[doc(hidden)] pub`（macOS の cfg からしか呼ばない関数を `pub(crate)` にすると Linux で dead_code になるため）。facade の公開面には出さない |

- 是正後の再監査（`d5566e134..89f2fa4c8`）: HIGH 0・MEDIUM 0、上の是正に抜けは無い。新しい LOW 3 件（バッファ長の照合が encode 側にある・fallback を `Err` にする範囲が広がった・`prepare_*` の失敗が `Err` で返る契約の明記）は `773579700` で対応した（照合を最初の encode より前へ移し、戻す条件の分類関数に単体テストを足し、契約を `ops.rs` に書いた）。
- 実機の再実行（`89f2fa4c8`）は全テスト通過（決定記録 4.1 節）。

## 27. #5047（embedding 逆伝播の行走査カーネル）の実装結果と監査

対象は `embedding_bwd_f32`（常駐用）の走査コストの削減。新設 MSL `embedding_backward_rowscan.metal` の `embedding_bwd_rowscan_f32` を本番の backward に使い、旧カーネルは `cfg(test)` の oracle として残す。新しい承認は得ていない（§12 条件 6 の範囲。新ファイルの追加で既存 MSL・引数・挙動は変えない）。

### 27.1 `unsafe` の数

`git grep -o 'unsafe {' -- crates/backend-metal` は前後とも 181（増減 0）。差分の追加行に `unsafe` の語は無い。引数の結線は `encoder_args` の安全ヘルパだけを使う。

### 27.2 §11.1 (a)〜(d) への対応

| 項目 | 対応 |
|------|------|
| (a) 書き込みの競合 | 1 レーンが 1 出力要素だけを書く。重複 id でも競合しない |
| (b) 添字と終端 | `ids_end`・`g_end`・`grad_end` を読み書きの前に `ulong` で検査（字句証跡 `embedding_backward_rowscan_source_evidence.rs`） |
| (c) 早期 return | simd 演算を使うため、return は threadgroup 一様な `tg_threads != 32u` と `r >= v` の 2 形に限る。列範囲外・書き込み先範囲外のレーンは走査へ参加し、g の読み出しと書き込みだけを抑止する。ホストも `threadExecutionWidth == 32` を encode 前に検査する |
| (d) barrier・共有メモリ・atomic | barrier・threadgroup memory なし。atomic は `status` への relaxed store のみ |

§20.7 (d) の「simdgroup なし」は新カーネルには当てはまらない（`simd_ballot`・`simd_any` を使う）。旧カーネルは変更していない。

### 27.3 検証の状況

- Linux: ホスト逐語モデル `backward_rowscan_model` が旧カーネル相当の参照と bit 一致（形状・padding・transposed・不正 id・終端縮小）、字句証跡、clippy、`check-cross.sh metal-tests` は通過。
- **未検証**: MSL のコンパイル可否、Metal 実機での bit 一致 A/B と C3 形の GPU 時間（`embedding_backward_rowscan_real_device_tests_5047`、`#[ignore]`）。実測前は速度の効果を主張しない。
- security-auditor の独立監査は未実施。
