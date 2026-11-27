# 段階 2・3 の CUDA 常駐起動の実装前 `unsafe` 監査記録（U0。イシュー #4500）

親 #4487（段階 2・3 の層を CUDA の常駐チェーンで動かす）の先頭の子 issue。後続の #4501（本記録の承認）・#4502〜#4508（部品の実装）・#4509（実機テスト）は、本記録の範囲内の `unsafe` だけを使う。記録にない起動の新設が要ると分かったら、実装を止めて所有者へ戻す。

## 1. 状態

| 項目 | 内容 |
|------|------|
| 基準 | `origin/main` `0328d8d5d`。行番号は `path:line@0328d8d5d` と関数名を併記する（issue 本文の行番号は古い HEAD 基準のため、本記録の値を正とする。ずれはなかった） |
| 監査の種類 | **実装前の監査記録**。対象の起動ブロックはまだ一般化されていない。カーネルソースとホスト側検証は実コードを読んで突合した（静的突合のみ） |
| 方針 | 所有者決定 2026-11-27（#4500 本文の記載。承認コメントそのものは本記録の作成時に確認していない）。第一候補は**移設**（既存の起動ブロックを、デバイスバッファを受ける形へ一般化する。`unsafe` の数は変えない）。新設が要る箇所は本記録で箇所と理由を挙げ、個別の承認は #4501 で受ける |
| 承認状態 | **新設候補（§6）の承認は未取得**。移設の行（§4）も、#4501 の承認までは実装に使わない |
| security-auditor の監査 | **独立監査は未実施**（本記録の作成環境に security-auditor を起動する手段がなかった）。本記録は自己点検であり、「監査済み」ではない。#4500 の受け入れ条件「security-auditor の監査を受け、結果を記録に反映した」は**未達**で、#4501 または後続で独立監査を受けて §14 を更新する |
| 変更範囲 | docs のみ（本 doc と `docs/README.md`）。コード・`Cargo.toml`／`Cargo.lock`・tolerance・baseline・閾値・`docs/spec/` は変更しない |
| 未検証 | NVRTC コンパイル・GB10・RTX 3060 での実行（#4509）。本記録の主張はすべて静的なソース突合で、実機の挙動（アラインメント fault・stream 順序・parity）は確認していない |
| 後続 PR の義務 | 各 `// SAFETY:` コメントに「本 doc 名 + CU-n」を引用する（#3134 の `gpu-linalg-kernel-launch-unsafe-audit.md` も CU-n を使うため、必ず doc 名で修飾する）。PR ごとに security-auditor の再監査を受け、結果で本 doc を更新する。移設で `unsafe` の数が変わらないことを §13 の基準表と `grep -c "unsafe {"` で示す |

## 2. 記録の不整合の整理

| 記録 | 書いてあること | 本記録の結論 |
|------|----------------|--------------|
| `docs/compat-gpu-fit-entry-decision.md` §17 の #4380（Conv2d forward。同 doc の該当行） | デバイス入力から起動する常駐 im2col の起動ブロックが要り、既存の im2col 起動はホスト入力専用なので新しい `unsafe` が要る | 起動ブロックは**移設**で足りる見込み（CU-1）。新しい `unsafe` は増えない。ただし「新規監査が必要」という点は正しく、本記録がそれにあたる |
| 同 #4381（Conv2d backward） | 常駐 im2col／col2im の起動ブロックが新しい `unsafe` を要する | CU-1・CU-2 の移設で足りる見込み。dW の f64 縮約と dX の合成は §6 の要確認 |
| 同 #4387（LayerNorm）・#4388（Embedding） | デバイス入出力で起動するには新しい `unsafe` が要る | LayerNorm は CU-3〜CU-5、Embedding の gather／scatter は CU-6・CU-7 の**移設**。Embedding の ids 前処理だけは新設候補（§6 N-6） |
| `docs/train-step-resident-parts-design.md` §8 項目 1 | 既存の起動ヘルパーの引数をデバイスビューへ一般化して再利用し、`unsafe` を増やさない。新しい `unsafe` が避けられないと分かった時点で実装を止めて所有者へ戻す | 本記録の方針と同じ。段階 1 の前例（`transpose_to_pooled` の起動ブロックを `launch_transpose_f32_into`〈`gemm.rs:5293`@0328d8d5d〉へ移設し、`unsafe` の数が不変だった）に従う |

上の 2 文書は open PR で頻繁に追記されているため編集しない。両者の「新規 `unsafe`」の記述は、本記録の行ごとの結論（移設／新設候補）で置き換えて読む。

## 3. 共通の不変条件（全 CU 行。違反時の影響を併記）

| 記号 | 不変条件 | 違反時の影響 |
|------|----------|--------------|
| (a) | 形状・長さ・`i32` 変換の検証は、デバイスを触る前と起動より前に置く。`Err` のときは何も書かない（部品契約の「書き込み前に検査する」） | 不正入力でデバイスへ書く・確保する（OOB・DoS） |
| (b) | 各バッファの実長を `CudaArg::len()`／`CudaArgMut::len()`（`memory.rs:435`・`:511`@0328d8d5d）で検査する。期待長は検証済みの次元から作る。段階 1 の `launch_three_buffer_resident`（`elementwise.rs:853`）の自己検査と同型で、期待長との不一致と 0 要素を拒否する | カーネルが確保範囲外を読み書きする |
| (c) | 次元・要素数は `i32` へ切り詰めずに変換する（既存の `validate_i32_bound`・`checked_numel` を引き継ぐ）。0 要素の早期 return の契約を保つ | 次元が切り詰められ、添字が確保範囲を超える |
| (d) | **要素型**: `CudaArg`／`CudaArgMut` は f32 専用。gather／scatter の `index`、max_pool2d の `idx_out`、LayerNorm backward の `mean`／`rstd`（`double`）は f32 ではない。各行で型の扱い（内部 scratch〈`CudaSlice<i32>`／`CudaSlice<f64>`〉のまま持つ／型を一般化する／変換する／新設する）を明記する。型の一般化は `unsafe` を増やさないが、`push` の実装が増えるため security-auditor の確認対象 | 型違いのポインタを渡すと、読み書きの幅がずれて OOB になる |
| (e) | **別名**: カーネルは `__restrict__` を宣言している（`kernels_softmax.rs:136`・`kernels_im2col.rs:72`・`kernels_layer_norm.rs:57`・`kernels_norm_backward.rs:96` ほか）。`_into` 版の入出力は互いに重ならないこと。dγ／dβ のように勾配連結バッファの 2 か所へ書く場合は、重ならない部分ビューを `with_view_mut_pair`（`memory.rs:377`）で取る。scatter の `input` と `out` は別バッファにする | `__restrict__` 違反は未定義動作で、書き込みの順序が壊れる |
| (f) | **アラインメント（softmax のみ）**: softmax のカーネルは `cols % 4 == 0` のとき `float4` で読み書きする（`kernels_softmax.rs:147`・`:169`・`:319` ほか）。入力・出力ビューの先頭が 16 バイト境界でなければ misaligned address になり、sticky error で同 context を poison する。LayerNorm・norm_backward・im2col・pooling・gather／scatter のカーネルに `float4` はない（`grep float4` の結果は doc コメントのみ）。対策は (1) 常駐経路では**バッファ全体**だけを受ける、または (2) ビューの先頭オフセット（f32 要素数）が 4 の倍数であることを起動前に検査し、満たさなければ `Unsupported`／`InvalidArgument` を返す、のどちらか。実装 PR は CU-8 で (1)(2) を確定する | 実機で fault し、同 context の他の store まで壊れる |
| (g) | **生存期間（readback なし）**: 既存のホスト入力の起動は readback で同期して終わるため、scratch の drop はカーネル完了後になる。常駐の起動は同期しないので、scratch〈LayerNorm backward の `mean`／`rstd`、ダミーの `w`／`b`、gather／scatter の shape・stride 配列、max_pool2d の `idx`、転置・permute の作業領域〉をカーネル完了前に drop・プール返却してはならない。**既存の記録の読み**: `gemm.rs:6588`（`launch_tiled_f32_resident_nt` の doc）は「`b_std` を関数内で drop するとカーネル完了前に再利用・解放されうる。単一ストリームの FIFO により実際には安全な可能性が高いが、検証されていない暗黙の前提」と書き、**呼び出し元が次の同期点まで保持する**契約にしている。`launch_gemm_dw_device`（`gemm.rs:5800`）は scratch を `GemmDeviceWorkspace`（`gemm.rs:475`。`lock_device_workspace` で排他）に置き、起動のたびに作り直さない。autodiff 側は encode 済みの中間バッファを `train_chain_hold` へ退避する（`train_chain.rs:1417`・`:1450`）。`pool.rs:17-27` は、`cuMemFreeAsync` が使われるのは `has_async_alloc` の環境で、そうでない環境では同期の `cuMemFree` になると書く。**結論**: 本記録は「drop しても安全」を前提にしない。scratch は (1) 部品が `GemmDeviceWorkspace` 相当の保持領域に置く、(2) 呼び出し元へ返して `train_chain_hold` で次の同期点まで保持させる、のどちらかで保持する。(1)(2) のどちらを使うかは行ごとに実装 PR が確定する。ストリーム順序だけで安全という主張は実機未検証のため使わない | 解放済み・再利用済みのデバイスメモリをカーネルが読み書きする |
| (h) | **失敗の観測**: 既存の常駐起動は `CudaBackendOps::with_driver_call`（`ops.rs:1420`）の内側で行い、sticky error を poison・世代検査へ流す。**CUDA は `DispatchFailureCell` を使わない**（ストリーム順序契約。`kernels_cross_entropy.rs:38`）。`_tracked` の token 引数は受けるが、CUDA 側の値としての失敗表現は「カーネルが NaN を書く」方式（CE の前例。`__trap()` は sticky error で同 context を壊すため採らない）。構築（NVRTC・モジュールロード）の呼び出しも `with_driver_call` で包む（`ops.rs:1405` 付近の doc の fail-open の窓） | 構築中の sticky error が観測されず、poison されないまま使い続ける |
| (i) | ホストへ黙って落とさない。未対応は `Unsupported`（A08）。既定の `BackendOps` フックが `Unsupported` を返す契約を保つ | 判定の迂回経路ができる |
| (j) | **カーネル・起動 config の共有**: ホスト経路と常駐経路でカーネル・起動 config を完全に共有する。移設の主目的であり、同一デバイスの Tape 参照と bit 一致させる根拠でもある。新設カーネルは共有できないため、bit 一致を別途示す必要がある（§6） | 両経路で丸め順序が食い違い、parity が崩れる |
| (k) | **寸法とバッファ長の整合**: スカラー引数（寸法）とバッファ長の整合は呼び出し元の責務で、カーネル側の手動境界チェックは寸法を信頼する（`launch_three_buffer_resident` の SAFETY と同じ）。どの検証が担保するかを行ごとに書く | 寸法とバッファ長が食い違うと、カーネルの添字が確保範囲を超える |

## 4. 移設の行（CU-1〜CU-9）

呼ぶ API はいずれも cudarc の `launch_builder(..).launch(cfg)`（`unsafe fn`）。移設後の形は共通で、デバイス引数（`CudaArg`／`CudaArgMut`、i32 用の型は (d)）を受けるヘルパー（例: `launch_im2col_into(stream, &CudaArg, &mut CudaArgMut, &LaunchShape)`）を作り、ホスト経路はこれまでどおり H2D 後にそれを呼ぶ。`unsafe` ブロックの数は変えない。

| ID | 現在の場所（`crates/backend-cuda/src/`@0328d8d5d） | カーネル | 使う下流 | 行固有の不変条件・カーネル側の REQ-8 検査（ソースで確認した事実） |
|----|------|------|------|------|
| CU-1 | `im2col.rs:276`（`CudaIm2col::run_im2col_f32`） | `im2col_f32`（`kernels_im2col.rs:72`） | #4502（forward）・#4503（dW の col 再計算） | 入力長は `numel_in` と照合（`im2col.rs:243-244`）。出力は `alloc_uninit_f32(numel_out)`。カーネルは `idx < numel`（`:81`）と `h >= 0 && h < h_in && w >= 0 && w < w_in`（`:104`）を検査してから `in` を読む。`idx` は `long long`。1 スレッド 1 出力要素。`numel_out == 0` は早期 return（0 要素の契約を保つ）。`LaunchShape::derive`（`im2col.rs:119`）が `i32` 変換を担う |
| CU-2 | `im2col.rs:371`（同 `run_col2im_f32`） | `col2im_f32`（`kernels_im2col.rs:123`） | #4503（dX） | atomic を使わず 1 スレッドが 1 出力要素を書く（`acc` は `double`）。`d_col` の読み出しは `oh >= h_out`・`ow >= w_out` を `continue` で検査してから（`kernels_im2col.rs:151`）。`idx < numel`（`:132`） |
| CU-3 | `layer_norm.rs:198`（`CudaLayerNorm::run_layer_norm_f32`） | `layer_norm_f32`（`kernels_layer_norm.rs:57`） | #4505 | grid = `rows`・block = 32（`LAYER_NORM_BLOCK_DIM`。`layer_norm.rs:31`。単一 warp）。カーネルは `row >= rows` で return（`:69`）。`w`／`b` が無いときは `hidden` 要素のダミーを渡す（`has_weight == 0` でも `w[i]` を無条件に発行する predicated load があり得るため。`layer_norm.rs:143-155` のコメント）。常駐版でもダミーは `hidden` 要素以上にし、(g) で保持する。検証は `validate_layer_norm_launch`（`layer_norm.rs:38`）を共有する |
| CU-4 | `norm_backward.rs:344`（`run_layer_norm_backward_f32` の dx） | `layer_norm_bwd_dx_f32`（`kernels_norm_backward.rs:195`） | #4505 | 出力 `mean_out`・`rstd_out` は **`double`**（`rows` 要素の内部 scratch。(d)(g)）で、`lane == 0` だけが書く（`:238`）。`row >= rows` で return（`:209`）。block = 32（`NORM_BWD_DX_BLOCK_DIM`）。検証は `validate_norm_backward_launch`（`norm_backward.rs:69`）を共有する |
| CU-5 | `norm_backward.rs:396`（同 dwdb） | `layer_norm_bwd_dwdb_f32`（`kernels_norm_backward.rs:280`） | #4505 | `mean_in`・`rstd_in` は CU-4 の出力で、**同一ストリームの投入順**に依存する。1 スレッド 1 列で `col >= hidden` なら return（`:292`）。`has_weight`／`has_bias` が真の側だけ書く。dγ／dβ を勾配連結バッファの offset へ書く場合は (e) の部分ビュー（`with_view_mut_pair`）を使い、書かない側もダミー（`hidden` 要素）を渡す（現行コード `norm_backward.rs:377-384` と同じ predicated-write 対策）。累積は `double`（`acc = (double)term + acc`。coding-rust.md の勾配の長軸縮約契約） |
| CU-6 | `gather_scatter.rs:259`（`run_gather_f32`） | `gather_f32`（`kernels_gather_scatter.rs` の `GATHER_F32`） | #4506（Embedding forward） | `in`・`index`（`int`）・`out`・`out_shape`／`in_strides`（`int` の配列。`rank` 要素）。カーネルは `idx < numel` を維持し、`index_val` が `[0, in_dim_size)` の外なら `0.0f` を書く縦深防御を持つ。**これは意味論の検査ではない**: 部品契約の「ids が範囲外なら `InvalidArgument` を書き込み前に返す」は別に満たす必要がある（§6 N-6）。shape／stride 配列の置き場は (d)(g)（起動ごとの `clone_htod` は §8 の転送予算に影響する） |
| CU-7 | `gather_scatter.rs:393`（`run_scatter_f32`。Add と Overwrite が同じブロックで `func` だけを切り替える） | `scatter_add_f32`／`scatter_overwrite_f32`（`SCATTER_ADD_F32`） | #4506（Embedding backward）・#4504（MaxPool2d backward） | `index` はアドレスに使わず、`index[p] == dim_coord` の比較にだけ使う。`input` は別バッファ（(e)）で、MaxPool2d backward では 0 で初期化した `[N·C, H·W]`（`memory.rs::zero_fill`〈`:589`〉）。累積は `acc = (double)input[idx]` から `j` の昇順に `acc += (double)src[p]` し、最後に 1 回だけ `float` へ丸める。これは CPU の `scatter(Add)`（f64 で index 順に加算し最後に 1 回 f32 へ丸める。`compat-gpu-fit-entry-decision.md` §17 の #4384 記録）と同じ契約。**計算量**は出力要素ごとに `dim_len` 回の走査で、Embedding backward では出力 `[vocab, D]`・`dim_len = m` のため大きい。性能は #4506 で実測する（本記録では判定しない）。`padding_idx` 行のゼロ化の意味論は CPU 部品（`ops_train_chain_parts.rs:1357`）を参照し、適合を #4506 で確かめる（要確認） |
| CU-8 | `softmax.rs:502`（`run_row_kernel_f32_raw`。softmax と log_softmax が共有） | `softmax_f32_onepass`／`softmax_f32_twopass`（`kernels_softmax.rs`） | #4507（forward）・#4508（backward の再計算） | persistent grid（`derive_persistent_grid_*`）で `row < rows` のグリッドストライド。`float4` は `cols % 4 == 0` のときだけ（`:147`）で、端は `base + 3 < cols` で検査する。**(f) のアラインメント**が本行の固有の論点。1 パス経路の `shared_mem_bytes = cols * 4` は `softmax_route` が予算以下と判定した値だけ。ホスト版の `x_dev`・`out_dev` は確保直後のバッファ全体で先頭から始まる（確保ごとの境界保証の具体値は cudarc／プールの実装に依存し、本記録では未確認）。`_into`＋部分ビューでは先頭オフセットが任意になり得る。MHA の `[B, H, L, L]` は全体バッファを渡す想定（要確認: #4507） |
| CU-9 | `pooling.rs:415`（`run_max_pool2d_f32`） | `max_pool2d_f32`（`kernels_pooling.rs:75`） | #4504（forward。backward での索引の再計算） | 出力は `out`（f32）と `idx_out`（**`int`**）。`idx_out` は `h * w_in + w` の平面内添字で、決定記録 #4384 の「索引は入力から再計算する」に従い **f32 へ符号化しない**。内部 scratch（`CudaSlice<i32>`）に置き、CU-7 の `index`（`int`）へそのまま渡す（(d)(g)）。`validate_index_domain`（`pooling.rs:255`）で `H·W <= i32::MAX` を検査する（Tape の上限と一致）。カーネルは `idx < numel`（`:83`）と、`in` の読み出し前に `h`・`w` の範囲を検査する。添字は `long long` |

各行の「移設を守るテスト」は、(1) 既存のホスト経路テスト（`#[ignore]` の実機テストを含む。移設後も通ること）、(2) 下流が足す同一デバイスの Tape 参照との比較（#4502〜#4508）、(3) REQ-8 の機械検証（`kernels_*.rs` の `contains("if (idx < numel)")` 系の既存テスト）の 3 点で守る。移設 PR は (1)(3) が変更前後で同じ結果であることを示す。

## 5. 既存の一般化済みヘルパーの再利用（`unsafe` は不変。行 ID は付けない）

次は origin/main に存在し、デバイス入出力を受ける。意味論が各部品に合うかは、下流の実装 PR が bit 一致で確かめる。合わない場合は §6 の新設候補へ移す。

| ヘルパー | 場所 | 使う部品（案） | 備考 |
|----------|------|----------------|------|
| `launch_tiled_f32_resident`・`launch_tiled_f32_resident_nt`・`launch_tiled_f32_tn_into`・`launch_tiled_f32_nt_into` | `gemm.rs:6526`・`:6600`・`:5611`・`:5517` | Conv の GEMM・MHA の射影 | `pub(crate)` |
| `launch_gemm_dw_device`・`launch_gemm_dinput_device` | `gemm.rs:5800`・`:5901` | dW・dX の GEMM（Transposed の g） | `pub(crate)` |
| `launch_tiled_bias_act_f32_resident` | `gemm.rs:6426` | bias 付き GEMM | bias を epilogue で加算する。単一の IEEE 加算で Tape の `matmul → add` と bit 一致するかは段階 1 の Linear の記録を参照（要確認: #4502） |
| `launch_transpose_f32_into`・`launch_bias_reduce` | `gemm.rs:5293`・`:5989` | 転置・bias 縮約 | **いずれも private `fn`**。他モジュール（`conv`・`mha` の部品）から使うには `pub(crate)` への可視性変更が要る。`unsafe` は増えないが、実装 PR で明記する |
| `launch_binary_resident`・`launch_unary_resident` | `elementwise.rs:615`・`:787` | 加算・残差の合成・dx の和 | `UnaryElementwiseOp` にスカラー倍があるかは要確認（§6 N-5） |
| `launch_sum_axis_generic_into` | `reduce.rs:421` | 軸縮約 | 累積器の型と順序が Tape のホスト縮約（`reduce_axes_to_target_f64`・`bias_grad_rows_f64`）と一致するかは要確認（#4503・#4508） |
| `zero_fill`・`copy_from_dtod` | `memory.rs:589`・`:547` | scatter の `input` の 0 初期化 | `unsafe` の数は §13 の表を参照 |
| バッチ GEMM | `gemm.rs:3469`（`run_tiled_f32_batched`）・`ops.rs:877` | Conv（`gemm_batched`）・MHA | ホスト入力版は H2D 後に `launch_tiled_f32_resident` をバッチ回数だけ呼ぶ**バッチループ**で、新規 `unsafe` を持たない。デバイス入力版も同じ呼び出しを繰り返す形で足りる見込み。ただし**選択カーネルは `a_offset % 4`・`n % 4`・`k % 4` に依存**し（同 doc の数値契約）、デバイスビューの offset がホスト版と同じ整列になるかは要確認（#4502・#4507）。Conv の `gemm_batched(w_mat [G, Cout_g, Kg], col [N, G, Kg, P])` の**バッチ軸のブロードキャスト**をホスト版がどう扱うか（`batched_matmul_plan`）も要確認 |

## 6. 新設候補（承認は #4501 で受ける。いずれも本記録では「新設が必要」と断定しない）

下の表は、**ソースを読んで見つかった事実**と**未確認の仮説**を分けて書く。仮説は実装 PR が確かめるまで承認の根拠にしない。

| ID | 箇所・用途 | 確認できた事実 | 未確認（要確認） | 代替案 |
|----|-----------|----------------|------------------|--------|
| N-1 | head の分割・結合（MHA の `[B,L,H,Dh] ⇄ [B,H,L,Dh]` の permute）。#4507・#4508 | CPU 部品は `reshape → permute` の view を作り、`contiguous` で実体化する（`ops_train_chain_mha.rs:118-130`・`run_stages`）。CUDA に permute カーネルは存在しない（`kernels_*.rs` に permute の定義なし） | Tape の CUDA 経路は host の `contiguous` なので、device で bit 一致させるのは純粋なコピー（丸めなし）。順序の問題はない | (a) 平坦化した置換の添字で CU-6 の gather を使う（添字の H2D が §8 に当たる）、(b) permute カーネルを新設（新規 `unsafe` 1 件）、(c) stride 付き GEMM で吸収（GEMM カーネルの変更になり、bit 一致の再検証が要る） |
| N-2 | softmax の VJP（MHA backward）。#4508 | CUDA に `log_softmax_backward`（`kernels_log_softmax_backward.rs`）はあるが softmax の VJP はない。CPU 部品は `tensor-core::attention_grad_ref::softmax_vjp_rows` を呼ぶ（`ops_train_chain_mha.rs:31`）。Tape は host で呼ぶ | `softmax_vjp_rows` の総和順（行内を逐次に f64 で総和し、`(y as f64)*(g as f64 - dot)` を 1 回だけ f32 へ丸める、という本記録時点の理解）は #4508 で本体のソースを読み直して確定する。bit 一致させるには同じ順序が要る（例: 1 スレッドが 1 行を逐次に処理する） | `log_softmax_backward` の再利用は式が違うため不可の見込み（要確認）。新設なら新規 `unsafe` 1 件 |
| N-3 | Conv の bias の `[1,Cout,1,1]` へのブロードキャスト加算・MHA の `[E]` bias。#4502・#4507 | Tape の CUDA `add` は host で `broadcast_with` → `contiguous()` で実体化してから同長のバッファを加算する（`ops.rs:1462-1500`）。Conv の CPU 部品は `y = ops.add(&y, &bt)`（`ops_train_chain_parts.rs:1851`）、MHA の `project` も `ops.add(&y, bias)` | device 上で bias を `[m, n]` へ広げるカーネルが要るか、epilogue 融合（§5 の `launch_tiled_bias_act_f32_resident`）で bit 一致するか。Conv は bias が `[1,Cout,1,1]` で GEMM の列ではなく**チャネル軸**のため、行列の epilogue がそのまま使えない可能性がある | チャネル軸の broadcast add を新設カーネルにする（新規 `unsafe` 1 件）／GEMM の出力レイアウトで吸収 |
| N-4 | `gemm_batched` の第 2 引数が転置 view の場合（Conv の dW `col_t`・MHA の `k_t`・dX の `w_mat_t`）。#4503・#4507・#4508 | CPU 部品は転置 view を渡し、CUDA の host 経路は `contiguous` で実体化する | device で転置を作る（§5 の `launch_transpose_f32_into` をバッチごとに呼ぶ）か、NT／TN 変種で同じカーネルになるか。バッチ軸付きの転置は既存の 2 次元転置の繰り返しで足りる見込み | 新規 `unsafe` は増えない見込み（§5 の再利用）。bit 一致は要確認 |
| N-5 | スカラー倍 `q * (1/sqrt(Dh))`（MHA）。#4507・#4508 | CPU 部品は `ops.mul(&q_heads, &Tensor::scalar(scale))`。CUDA の host 経路は `scalar_binary`（`ops.rs:1698`・`:6580`）と `kernels_scalar_op.rs` を持つ | 常駐版（デバイス入出力）のスカラー起動があるか。`launch_unary_resident` は `UnaryElementwiseOp` を取り、スカラー倍が含まれるかは未確認 | 既存の scalar 起動を移設で一般化する（`unsafe` 不変）。無ければ新設 |
| N-6 | Embedding の ids。#4506 | ids は f32 符号化の `DeviceBuffer` で届き、`upload_embedding_ids`（`train_chain.rs:3297`）が H2D の前に有限・整数・範囲を検査する。CPU 部品は書き込み前に ids を再検査する（`decode_embedding_ids`）。CUDA のカーネルは `[0, in_dim_size)` の外を 0 にする縦深防御だけを持ち、`InvalidArgument` を返せない（(h)）。gather の `index` は出力と同じ shape（`index.len() == numel_out`。`gather_scatter.rs:198`）なので `[m]` の ids を `[m, D]` へ広げる必要がある | (1) f32 の ids を `int` へ変換して D 方向へ広げる前処理を、`cast.rs` の `cast_f32_to_i32`（`kernels_cast.rs:73`）の移設で賄えるか、専用カーネルが要るか。(2) 書き込み前の ids の再検査をデバイスで満たす方法 | (2) の案: (i) 失敗フラグ付きの検査カーネルを新設、(ii) `upload_embedding_ids` のホスト検証と CU-6 のカーネル内の範囲検査で足りるとする判断（所有者判断。CE の `kernels_cross_entropy.rs:38` は同様に「ホスト検証が先に止め、カーネルは NaN を書く多層防御」とした前例）、(iii) D2H で読み戻す（§8 の D2H・待ちの予算に当たるため不採用の見込み） |
| N-7 | MHA の bias 勾配（`bias_grad_rows_f64`）・`dx = ((dv + dk) + dq)`・Conv の dW の `reduce_axes_to_target_f64`。#4503・#4508 | CPU 部品は tensor-core の host の f64 縮約核を呼ぶ。dx は加算の順序を固定している（`ops_train_chain_mha.rs:15-22`） | §5 の `launch_bias_reduce`・`launch_binary_resident` が同じ f64 累積・同じ順序で bit 一致するか。Metal では soft-f64 が bit 一致契約（coding-rust.md）。CUDA の `launch_sum_axis_generic_into` の累積型は未確認 | 一致しなければ縮約カーネルの新設（新規 `unsafe`） |

新設の件数は、確定した行だけを数えると **0 件**（すべて「要確認」）である。上の 7 項目のうち、実装 PR で「既存で足りない」と確定したものが新設になり、その時点で本記録へ追記して #4501 の承認範囲に入れる（記録にない新設は実装を止めて所有者へ戻す）。

## 7. 部品ごとの起動列（対応づけ。対応しない起動が残らないことを確認する表）

| 部品（下流） | forward | backward |
|--------------|---------|----------|
| Conv2d（#4502・#4503） | CU-1（im2col）→ §5 バッチ GEMM（w_mat × col）→ N-3（bias）→ ReLU 融合は §5 の activation 系 | dW: CU-1（col 再計算）→ N-4（col の転置）→ §5 バッチ GEMM → N-7（N 軸の f64 縮約）。db: N-7。dX: N-4（w_mat の転置）→ §5 バッチ GEMM → CU-2 |
| MaxPool2d（#4504） | CU-9（`idx` は捨てる。値だけを返す） | CU-9（索引を再計算）→ `zero_fill` → CU-7（Add） |
| LayerNorm（#4505） | CU-3 | CU-4 → CU-5 |
| Embedding（#4506） | N-6（ids 前処理）→ CU-6 | `zero_fill` → N-6 → CU-7（Add。`padding_idx` は要確認） |
| MHA forward（#4507） | §5 GEMM×3 → N-3（bias）→ N-1（split）→ N-5（scale）→ N-4（k の転置）→ §5 バッチ GEMM → CU-8 → §5 バッチ GEMM → N-1（merge）→ §5 GEMM + N-3 | forward の中間値の再計算（上の列）→ §5 GEMM（dA・dB）→ N-4 → §5 バッチ GEMM → N-2 → N-5 → N-1 → N-7 → §5 の加算で dx |

## 8. §12 転送予算との関係（申し送り）

`docs/compat-gpu-fit-entry-decision.md` §12 の学習 1 step の上限は H2D ≤ 2・D2H ≤ 1・待ち ≤ 1（本記録は転記であり、規範は同 §12）。ホスト入力版の起動は gather／scatter の shape・stride 配列（`clone_htod`。`gather_scatter.rs:242-245`・`:374-376`）を毎回 H2D しており、そのまま常駐へ移すと**転送回数が増える**。N-1 を gather で賄う案（添字の H2D）も同様。実装 PR は (1) 形状をキーにしたデバイス側のキャッシュ（初回のみ H2D。step の外の準備で済ませる）、(2) 配列を持たず寸法をスカラー引数で渡すカーネル（新設）の比較を記録し、上限を超える構成は採らない。CU-6・CU-7 の実装 PR が最初の当事者になる。

## 9. REQ-8 の維持

- カーネル側の手動境界チェック（`idx < numel`・`row >= rows`・`col >= hidden`・`h/w` の範囲・`base + 3 < cols`）は、性能・ベクトル化を理由に省かない（coding-rust.md「カーネル実装の境界検査」）。本記録で確認した検査は §4 の各行に書いた。
- 添字の型は `long long`（im2col・pooling・gather／scatter・LayerNorm の `row_base`）。ホスト側の上限は `i32::MAX`（`validate_i32_bound`・`validate_softmax_launch`）。実機で `numel` が `i32::MAX` に近いケースの動作は未検証（#4509）。
- 検査の位置は、ホスト（§3 (a)(b)(c)）→ カーネル（手動境界チェック）の 2 段。移設で前段を弱めない。

## 10. 早期 return とバリアの一様性

LayerNorm・norm_backward・softmax は warp 内の縮約を使う。`row >= rows` の早期 return は **warp 全体が同じ値で分岐する**（`row = blockIdx.x`。block = 1 warp）ため、`__shfl*` や `__syncwarp` を含む後続の経路に部分的な到達はない（`kernels_layer_norm.rs:69`・`kernels_norm_backward.rs:108`・`:209`）。softmax の persistent grid の `row < rows` ループも block 単位で一様。dwdb／im2col／pooling／gather／scatter は warp 内の縮約を持たない。**確認できたのは静的な読みの範囲**で、コンパイル後の PTX・実機の挙動は未確認（#4509）。

## 11. OWASP Top 10 対応

| 観点 | 対応 |
|------|------|
| A03 入力検証 | NVRTC のソースは定数文字列で、利用者入力を連結しない。形状・長さ・`i32` 変換は起動前（§3 (a)(b)(c)）。ids と index の値域は、ホストの `upload_embedding_ids` とカーネル内の範囲検査の両方に置く（N-6 の判断が #4501 の承認事項） |
| A04 安全でない設計 | grid／要素数の `i32` 上限・0 要素の扱い・アラインメントと別名の不変条件（§3 (e)(f)）・未対応は `Unsupported`（fail-closed） |
| A06 | 依存の追加・更新なし |
| A08 データ整合性 | `with_driver_call`・poison・世代検査に参加する（§3 (h)）。ホストへ黙って落とさない。`unsafe` の追加と移設は security-auditor の監査を経る。承認していないものを承認済みと書かない |
| 秘密情報 | 該当しない（workflow・hooks・設定を変更しない） |

## 12. 申し送り（残リスクと担当）

| 項目 | 担当 |
|------|------|
| 本記録の承認（移設 9 行の承認と、新設候補の個別承認） | #4501 |
| security-auditor の独立監査（本記録の §14） | #4501 または後続（未実施） |
| (f) の方針（全体バッファのみ／offset 検査）の確定 | #4507 |
| (g) の保持方式（ワークスペース／呼び出し元保持）の確定 | #4502〜#4508 の各 PR |
| N-1〜N-7 の確定（既存で足りるか、新設か） | #4502〜#4508 の各 PR（新設は本記録へ追記して #4501 の範囲に入れる） |
| 実機（GB10・RTX 3060）での NVRTC・parity・アラインメント・stream 順序の確認 | #4509 |
| `ResidentChainNode` の残差加算（`residual_add_device_tracked`。`train_chain.rs:2566`）の CUDA 実装。**CPU の実装だけがあり**（`backend-cpu/src/ops.rs`・`ops_train_chain_parts.rs:1268`）、backend-cuda に実装がない。#4487 の分解（#4502〜#4509）に含まれない | **範囲外・未起票**（起票は所有者の承認後。`out-of-scope-tracking.md`） |
| Metal・ROCm の常駐部品 | 本記録の範囲外（別記録） |

## 13. `unsafe` 数の基準表（`origin/main` `0328d8d5d`。方法: `grep -c "unsafe {" <file>`）

| ファイル | 件数 | 備考 |
|----------|------|------|
| `im2col.rs` | 2 | CU-1・CU-2 |
| `layer_norm.rs` | 1 | CU-3 |
| `norm_backward.rs` | 4 | CU-4・CU-5 と rmsnorm backward の 2 件（本記録の対象外） |
| `gather_scatter.rs` | 3 | CU-6・CU-7 と one_hot の 1 件（`:472`。対象外） |
| `softmax.rs` | 1 | CU-8 |
| `pooling.rs` | 3 | CU-9 と avg_pool2d・adaptive_avg_pool2d（対象外） |
| `elementwise.rs` | 7 | 段階 1 で一般化済みの `launch_three_buffer_resident`（`:900`）・`launch_binary_resident_with`（`:818`）を含む |
| `memory.rs` | 5（コメント行 2〈`:951`・`:1310`〉を含む。実ブロックは 3） | `grep -c` はコメント内の `unsafe {` も数える。差し引いた件数が実際の `unsafe` ブロック |
| `gemm.rs` | 28 | 段階 1 の GEMM 系 |
| `cast.rs` | 1 | N-6 の移設候補 |
| `transpose.rs` | 3 | |
| `reduce.rs` | 12 | |

移設 PR は、対象ファイルの件数が変更の前後で同じであること（`ops.rs` は 0 のまま）を PR 本文に示す。新設を承認した PR は、増えた件数と CU／N の ID を示す。

## 14. security-auditor の監査結果

**未実施**。対象 SHA は `0328d8d5d`。本記録は作成者（実装担当）の自己点検で、静的突合のみ（実機・NVRTC は未確認）。独立監査を受けたら、次の形式で追記する。

| 指摘 | 重大度（P0／P1／P2） | 対応 |
|------|----------------------|------|
| （未実施のため空） | | |

自己点検で特に独立監査に見てもらいたい点: (1) §3 (g) の「drop しても安全とは前提にしない」という結論と保持方式、(2) §3 (f) のアラインメントの扱い、(3) §3 (d) の型の一般化（`CudaArg` の i32・f64 版）の `push` の安全性、(4) §6 の新設候補の分類。
