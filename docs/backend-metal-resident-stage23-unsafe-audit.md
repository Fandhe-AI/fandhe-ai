# Metal 段階 2・3 の常駐起動の実装前 `unsafe` 監査記録（イシュー #4511）

親 #4488（Metal で段階 2・3 の常駐部品を作る）の先頭の子 issue（M0）。後続の M1 以降（#4513 Conv2d forward・#4514 Conv2d backward・#4515 MaxPool2d・#4516 LayerNorm・#4517 Embedding・#4518／#4519 MHA forward／backward・#4522 Sigmoid／Tanh／GELU）は、本記録が挙げる `unsafe` の範囲内で実装する。範囲の承認は #4512（owner:human）で行う。形式は `docs/gpu-linalg-kernel-launch-unsafe-audit.md`（#3134）に倣う。

## 1. 状態

| 項目 | 内容 |
|------|------|
| 承認状態 | **#4512 で承認待ち。本記録の推奨（§5・§6）は未承認**。承認済みとは読まない |
| 監査の種類 | **実装前の監査記録**。対象 SHA は `origin/main` `0328d8d5d`。以降の行番号は同 SHA の `crates/backend-metal/src`・`crates/tensor-core/src` を読んで確認した |
| 変更範囲 | docs のみ。コード・`Cargo.toml`／`Cargo.lock`・tolerance・baseline・閾値・`docs/spec/` は変更しない。依存追加なし |
| security-auditor の監査 | **未実施**（本記録を作成したエージェントは subagent を起動できなかった）。§11 の自己点検は security-auditor の代替ではない。受け入れ条件「security-auditor の監査を受け結果を反映」は**未達**で、PR レビュー前に監査を受けて §11 を更新する |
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
| MT-13 | Embedding forward（#4517） | `gather_f32`（`gather_scatter.rs`） | (iii)（結線の offset 引数化。5 節）＋MT-3 | 0（既存ブロックの変更 1。`gather_scatter.rs:334-337` の offset 0 リテラルを引数へ） | `shapes` は `setBytes` ではなく `shapes_buf: &MetalIndexBuffer`（`gather_scatter.rs:321`）を `setBuffer_offset_atIndex` で結線する（`:337`）。即時複製されるスカラーと違い GPU 完了まで保持が必要なため、`shapes_buf` は `index_buf` と並べて `resources` へ渡す（L1 の対象）。スカラー 3 つ（`rank`・`dim`・`numel`）は `setBytes` の u32。weight が view |
| MT-14 | Embedding backward（#4517） | 決定的な順序の f64 蓄積カーネル（新設）。既存 `scatter_add_f32` の加算順が CPU 契約に合うかは**未確認**で、実装時にカーネルを読んで判断する | (i)（合わなければ新設シェーダー。`unsafe` なし）＋MT-3 | 0 | 書き込み先が `grad` の offset |
| MT-15 | Sigmoid／Tanh／GELU の fwd・bwd（#4522） | 新設シェーダー（`ew_relu_mask_select_f32` と同型） | (i) | 0 | u32 引数。view 起点は offset 引数で渡す前例あり（`elementwise.rs:624`） |
| MT-16 | Conv・MHA の GEMM（dW・d_input・projection・QKᵀ・AV） | `gemm.rs` の byte offset 付き経路（`:5675`・`:5941` ほか）・strided 経路 | (ii) | 0 | 既に a／b／bias／c の byte offset を持つ。追加の変更なし |
| MT-17 | Conv の bias 勾配縮約（#4514） | `gemm_bias_grad_reduce_f32`（`gemm.rs:5783` 付近） | (ii) | 0 | `bias_offset` を持つ |
| MT-18 | MHA の head 分割・結合（#4518） | strided GEMM（ld・offset）で表せるかを実装時に確かめる。表せなければ copy／permute の新設シェーダー | (ii) または (i) | 0 | 未確認。表せない場合のみ新設行 |

増減の合計: **新設 `unsafe` は MT-3 の 1 ブロックのみ（推奨案の場合）**。ただし MT-8〜MT-10・MT-13 は既存の `setBuffer_offset_atIndex(…, 0, i)` が offset 0 固定のため、MT-3 の新設だけでは非ゼロ offset に対応できない。**既存ブロックの変更は 4 件（`layer_norm.rs`・`norm_backward.rs` の 2 関数・`gather_scatter.rs` の `encode_*_dispatch`。ブロック数は不変で offset 引数の追加のみ。ホスト経路の呼び出し元は offset 0 を渡す）**。この変更は区分 (iii) として承認対象で、変更後の SAFETY コメントと既存の `layer_norm`・`gather` 系テストの再確認が要る。共有ヘルパーの一般化は 0（4.4 の (c) を採らない場合）。

### 4.3 生存前提の変更（MT-4〜MT-13 共通。監査対象）

im2col・pooling・layer_norm・softmax・norm_backward・gather_scatter のインライン `// SAFETY:` は、いずれも「バッファは呼び出し元 `ctx.dispatch_sync` が完了するまで生存する」を前提に書かれている（例: `im2col.rs:238-241`・`layer_norm.rs:230-233`）。常駐経路は `MetalContext::encode`／`encode_with_status`（`context.rs:489`・`:511`）で積み、`resources` で retain する方式で、関数スコープの完了が保証されない。つまり**ブロック数が増えなくても SAFETY の前提が変わる**。

不変条件:

- (L1) 結線する全 `MtlBuffer`（入力・出力・view の元バッファ・`status`・プールの一時バッファ・`MetalIndexBuffer`）を、漏れなく `resources` へ渡す。1 つでも漏れると、解放済みバッファへの GPU アクセスになる
- (L2) 流用するインラインの `// SAFETY:` コメントの前提文言を「`dispatch_sync` 完了まで」から「`resources` による retain」へ更新し、行 ID（MT-4〜MT-13）を引用する
- (L3) カーネルが検出する失敗（不正 ids 等）は `encode_with_status` の `status` から `token` へ登録する（段階 1 の CE と同じ。`cross_entropy.rs:158-169`）

この要点が、記録間の「新規 `unsafe` が要る」と「数を変えない」の食い違いを解く（§7）。

### 4.4 スカラー結線の選択肢（MT-4〜MT-6・MT-8 の構造体・非 u32 スカラー）

| 案 | 内容 | 評価 |
|----|------|------|
| (a) 推奨 | インラインブロックを残し、`encode_*_dispatch` を常駐経路からも呼ぶ | 変更ゼロ。MSL 契約・既存の `*_dims_size_matches_msl_struct` テスト（`im2col_model.rs`・`pooling_model.rs`）を維持。ブロック数は不変 |
| (b) | CE の前例のように、f32 を `to_bits()` の u32 で渡し MSL を `as_type<float>` に変える | ホスト経路と共有する MSL を変えるため bit 同一性・既存テストへの影響が大きい。見送り |
| (c) | `repr(C)` の全 u32 構造体だけを受ける共有ヘルパー（非公開 trait で型を限定）へ移設する | ブロックは純減するが、新しい行として承認対象になる。型限定の仕組みと `size_of` の一致検査を不変条件に含める必要があり、本ツリーの目的に対して過大。見送り |

推奨は (a)。**承認待ち（#4512）**。

## 5. offset 結線の要否

`set_buffer_arg`（MT-1）は offset 0 固定（`encoder_args.rs:34`）。連結パラメータの view や `grad` の offset を扱うフックのうち、offset 0 固定のカーネルに当たるものを列挙する。LayerNorm・Embedding の既存 `encode_*_dispatch` も offset 0 を直接書いて結線している（`layer_norm.rs:235-238`・`gather_scatter.rs:334-337`）ため、MT-3 を新設しても既存関数がそれを使わない限り view・`grad` の offset は渡せない。採用方法は次のとおり: **常駐経路から呼ぶ既存 `encode_*_dispatch` へ offset 引数を足して offset 0 リテラルを置換する（区分 (iii)。ブロック数は不変）か、常駐専用の `encode_*_resident` を別に設けて MT-3 で結線する（新設ブロックが増える）かを #4516・#4517 で選ぶ。前者を推奨**。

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

**推奨は案 2（MT-3）。承認待ち（#4512）**。新規 `unsafe` は 1 ブロックで、新しい承認単位はここだけ。新設シェーダー（MT-7・MT-12・MT-14・MT-15）は新規に引数を設計できるので、view 起点を u32 の offset 引数で渡す案 1 を使い、MT-3 を使わなくてもよい（実装担当が行ごとに選び、PR で記録する）。

MT-3 の不変条件:

- (O1) byte 換算は `offset_elems.checked_mul(size_of::<f32>())` で行い、桁あふれは型付きエラー
- (O2) `offset_elems + 必要要素数 <= buffer の要素数` を `checked_add` で encode より前に検査する
- (O3) offset は 4 バイト（f32／u32 の型整列）の倍数。ベクトルロード（`float4` 等）を使うカーネルは 16 バイト整列が要るため、対象カーネルが `device const float*` を `float4` で読んでいないかを実装時にカーネルを読んで確かめる（本記録では未確認。`layer_norm_f32` の引数は `device const float*`〈`layer_norm.metal:906-908`〉）
- (O4) カーネル側の手動境界検査（REQ-8）を維持する。ホスト側の検査があることを理由に外さない
- (O5) `constant` アドレス空間のバッファには使わない（offset 整列の要件が `device` と異なるため。対象はいずれも `device` 宣言）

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
- `layer_norm_bwd_dx_f32`／`layer_norm_bwd_dwdb_f32` は `norm_backward.metal:708`・`:827` に `return;` があり、dx は `row >= rows` の persistent ループ（同 `:52`）。早期 return の位置がバリアや `simd` 集計より前で一様かは**未確認**（実装時に各カーネルを読んで確かめる）
- `grep` では `layer_norm.metal`・`norm_backward.metal`・`gather_scatter.metal` に `threadgroup_barrier`／`simdgroup_barrier` の呼び出しは見つからなかった。`softmax.metal` は 2 行ヒットしたが、コメントか呼び出しかは未確認（バリアがあるなら早期 return が全スレッドで一様であることを実装時に確認する）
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
| MT-3・生存前提の変更の承認 | 承認待ち | #4512 |

## 10. OWASP 対応

- A03（インジェクション）: 外部由来の次元・ids・offset は FFI の前にホストで検証する（`checked_add`／`checked_mul`・u32 上限・`isize::MAX`）。MSL のソースは定数文字列（`include_str!`）で、利用者の入力を連結しない
- A04（安全でない設計）: 検査は書き込みより前に置き、`Err` のとき出力と `grad` を変えない（fail-closed）。grid 0 は起動しない
- A06（脆弱なコンポーネント）: 依存の追加・更新なし
- A08（データ整合性）: カーネルが検出した失敗は `status` から `token` へ登録する。新設・変更する `unsafe` は security-auditor の監査と #4512 の承認を通す。本記録は承認状態を事実以上に書かない

## 11. 監査結果

### 11.1 security-auditor

**未実施**。この記録の作成者は subagent を起動できなかった。「指摘なし」ではない。後続の PR レビュー前に security-auditor の監査を受け、指摘（P0／P1／P2）と対応をここへ追記し、表（4.2）へ反映する。観点: 不変条件の過不足、生存前提の変更の見落とし、offset・整列・境界、新設行の要否、承認状態の記述。

### 11.2 作成者の自己点検（監査ではない）

- `unsafe {` の件数は 3.2 のとおり `0328d8d5d` で実測した
- 4.2 で「(ii) 流用」とした行は、既存の `encode_*_dispatch` が `&MetalBuffer` を受けて `ctx.dispatch_sync` のクロージャ内で呼ばれていることを `im2col.rs`・`pooling.rs`・`layer_norm.rs`・`softmax.rs` で読んで確認した。`norm_backward.rs`・`gather_scatter.rs` は `unsafe` の行番号だけを確認しており、結線の内訳（index・型）は**実装時に読み直す必要がある**
- 4.2 の MT-14・MT-18 は未確認事項を含む。実装担当が確定した時点で本記録を更新する
