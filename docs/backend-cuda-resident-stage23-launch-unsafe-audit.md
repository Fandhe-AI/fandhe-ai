# 段階 2・3 の CUDA 常駐起動の実装前 `unsafe` 監査記録（U0。イシュー #4500）

親 #4487（段階 2・3 の層を CUDA の常駐チェーンで動かす）の先頭の子 issue。後続の #4501（本記録の承認）・#4502〜#4508（部品の実装）・#4509（実機テスト）は、本記録の範囲内の `unsafe` だけを使う。記録にない起動の新設が要ると分かったら、実装を止めて所有者へ戻す。

## 1. 状態

| 項目 | 内容 |
|------|------|
| 基準 | `origin/main` `0328d8d5d`。行番号は `path:line@0328d8d5d` と関数名を併記する（issue 本文の行番号は古い HEAD 基準のため、本記録の値を正とする。ずれはなかった） |
| 監査の種類 | **実装前の監査記録**。対象の起動ブロックはまだ一般化されていない。カーネルソースとホスト側検証は実コードを読んで突合した（静的突合のみ） |
| 方針 | 所有者決定 2026-11-27（#4500 本文の記載。承認コメントそのものは本記録の作成時に確認していない）。第一候補は**移設**（既存の起動ブロックを、デバイスバッファを受ける形へ一般化する。`unsafe` の数は変えない）。新設が要る箇所は本記録で箇所と理由を挙げ、個別の承認は #4501 で受ける |
| 承認状態 | **移設 CU-1〜CU-9 は所有者が条件 9 項付きで承認済み（2026-11-27。§15）**。新設候補 N-1〜N-7（§6）は未承認で、実装 PR で新設が要ると確定した時点で個別に承認を得る |
| security-auditor の監査 | **実施済み（2026-11-27。指摘と対応は §14）**。監査は静的突合のみで、実機・NVRTC は未確認。判定は全 9 行が「条件付き OK」で、条件は §14.1 と §3・§4 の追記に反映した。これは承認ではなく、承認は #4501 で所有者が行う |
| 変更範囲 | docs のみ（本 doc と `docs/README.md`）。コード・`Cargo.toml`／`Cargo.lock`・tolerance・baseline・閾値・`docs/spec/` は変更しない |
| 未検証 | NVRTC コンパイル・GB10・RTX 3060 での実行（#4509）。本記録の主張はすべて静的なソース突合で、実機の挙動（アラインメント fault・stream 順序・parity）は確認していない |
| 後続 PR の義務 | 各 `// SAFETY:` コメントに「本 doc 名 + CU-n」を引用する（#3134 の `gpu-linalg-kernel-launch-unsafe-audit.md` も CU-n を使うため、必ず doc 名で修飾する）。PR ごとに security-auditor の再監査を受け、結果で本 doc を更新する。移設で `unsafe` の数が変わらないことを §13 の方式（監査を受けて強化）で示す |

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
| (a) | 形状・長さ・`i32` 変換の検証は、デバイスを触る前と起動より前に置く。`Err` のときは何も書かない（部品契約の「書き込み前に検査する」）。**多段起動の部品は、検証と scratch 確保をすべて最初の起動より前に済ませる**（監査 §14.1 見落とし 1。`norm_backward.rs:344` の dx 起動の後に dγ／dβ 用の `alloc_zeros`〈`:360-384`〉が続くため、常駐版でここが失敗すると dx だけが書かれる） | 不正入力でデバイスへ書く・確保する（OOB・DoS） |
| (b) | 各バッファの実長を `CudaArg::len()`／`CudaArgMut::len()`（`memory.rs:435`・`:511`@0328d8d5d）で検査する。期待長は検証済みの次元から作る。段階 1 の `launch_three_buffer_resident`（`elementwise.rs:853`）の自己検査と同型で、期待長との不一致と 0 要素を拒否する。**各行はゼロ要素の扱いを明記する**: `launch_three_buffer_resident` は長さ 0 を拒否し、`launch_unary_resident` は Ok を返す（`elementwise.rs:870`・`:807`）。ゼロ長でも出力に値が要る行（CU-7 の `index` 空、LayerNorm backward の dγ／dβ）は、書き込み前に `copy_from_dtod`／`zero_fill` を行う（`gather_scatter.rs:339-345`・`norm_backward.rs:311-318` はホスト経路で入力コピー／ゼロ返却をしている）。期待長との比較は等値で行い、`>=` に緩めない | カーネルが確保範囲外を読み書きする |
| (c) | 次元・要素数は `i32` へ切り詰めずに変換する（既存の `validate_i32_bound`・`checked_numel` を引き継ぐ）。0 要素の早期 return の契約を保つ | 次元が切り詰められ、添字が確保範囲を超える |
| (d) | **要素型**: `CudaArg`／`CudaArgMut` は f32 専用。gather／scatter の `index`、max_pool2d の `idx_out`、LayerNorm backward の `mean`／`rstd`（`double`）は f32 ではない。各行で型の扱い（内部 scratch〈`CudaSlice<i32>`／`CudaSlice<f64>`〉のまま持つ／型を一般化する／変換する／新設する）を明記する。型の一般化は `unsafe` を増やさないが、`push` の実装が増えるため security-auditor の確認対象 | 型違いのポインタを渡すと、読み書きの幅がずれて OOB になる |
| (e) | **別名**: カーネルは `__restrict__` を宣言している（`kernels_softmax.rs:136`・`kernels_im2col.rs:72`・`kernels_layer_norm.rs:57`・`kernels_norm_backward.rs:96` ほか）。`_into` 版の入出力は互いに重ならないこと。dγ／dβ のように勾配連結バッファの 2 か所へ書く場合は、重ならない部分ビューを `with_view_mut_pair`（`memory.rs:377`）で取る。scatter の `input` と `out` は別バッファにする | `__restrict__` 違反は未定義動作で、書き込みの順序が壊れる |
| (f) | **アラインメント（softmax のみ。監査で書き換え。下記「方針」を正とする）**: softmax のカーネルは `cols % 4 == 0` のとき `float4` で読み書きする（`kernels_softmax.rs:147`・`:169`・`:319` ほか）。入力・出力ビューの先頭が 16 バイト境界でなければ misaligned address になり、sticky error で同 context を poison する。LayerNorm・norm_backward・im2col・pooling・gather／scatter のカーネルに `float4` はない（`grep float4` の結果は doc コメントのみ）。対策は (1) 常駐経路では**バッファ全体**だけを受ける、または (2) ビューの先頭オフセット（f32 要素数）が 4 の倍数であることを起動前に検査し、満たさなければ `Unsupported`／`InvalidArgument` を返す、のどちらか。実装 PR は CU-8 で (1)(2) を確定する。**方針（監査で書き換え）**: `CudaArg` に offset アクセサはない（`memory.rs:430-486`）ため、`_into` は先頭 offset（f32 要素数）を**引数で受け**、`cols % 4 == 0` かつ offset % 4 ≠ 0 のとき `Unsupported` を返すか、`launch_gemm_dw_device` と同様に staging コピーする（先例: 呼び出し元が `direct_offset` を渡し、4 要素境界でなければ staging する。`gemm.rs:5788-5793`）。基底確保の 256 バイト整列は同箇所の前提で、**実機未確認（推測）** | 実機で fault し、同 context の他の store まで壊れる |
| (g) | **生存期間（readback なし）**: 既存のホスト入力の起動は readback で同期して終わるため、scratch の drop はカーネル完了後になる。常駐の起動は同期しないので、scratch〈LayerNorm backward の `mean`／`rstd`、ダミーの `w`／`b`、gather／scatter の shape・stride 配列、max_pool2d の `idx`、転置・permute の作業領域〉をカーネル完了前に drop・プール返却してはならない。**既存の記録の読み**: `gemm.rs:6588`（`launch_tiled_f32_resident_nt` の doc）は「`b_std` を関数内で drop するとカーネル完了前に再利用・解放されうる。単一ストリームの FIFO により実際には安全な可能性が高いが、検証されていない暗黙の前提」と書き、**呼び出し元が次の同期点まで保持する**契約にしている。`launch_gemm_dw_device`（`gemm.rs:5800`）は scratch を `GemmDeviceWorkspace`（`gemm.rs:475`。`lock_device_workspace` で排他）に置き、起動のたびに作り直さない。autodiff 側は encode 済みの中間バッファを `train_chain_hold` へ退避する（`crates/autodiff/src/optim/device_store/train_chain.rs:1417`・`:1450`）。`pool.rs:17-27` は、`cuMemFreeAsync` が使われるのは `has_async_alloc` の環境で、そうでない環境では同期の `cuMemFree` になると書く。**結論**: 本記録は「drop しても安全」を前提にしない。scratch は (1) 部品が `GemmDeviceWorkspace` 相当の保持領域に置く、(2) 呼び出し元へ返して `train_chain_hold` で次の同期点まで保持させる、のどちらかで保持する。(1)(2) のどちらを使うかは行ごとに実装 PR が確定する。ストリーム順序だけで安全という主張は実機未検証のため使わない。**監査の追記**: `train_chain_hold` は `Vec<DeviceBuffer<f32>>` のみ（`crates/autodiff/src/optim/device_store.rs:619`）で、f64 の `mean`／`rstd` や i32 の `idx`・形状配列は (2) では保持できない。`GemmDeviceWorkspace` も必要長を超えると作り直して旧 scratch を drop する設計である。f64・i32 の scratch の保持は保持先の型拡張（autodiff 側の変更を含む可能性が高い）か backend 内ワークスペースが要り、**#4501 の承認事項**とする | 解放済み・再利用済みのデバイスメモリをカーネルが読み書きする |
| (h) | **失敗の観測**: 既存の常駐起動は `CudaBackendOps::with_driver_call`（`ops.rs:1420`）の内側で行い、sticky error を poison・世代検査へ流す。**CUDA は `DispatchFailureCell` を使わない**（ストリーム順序契約。`kernels_cross_entropy.rs:38`）。`_tracked` の token 引数は受けるが、CUDA 側の値としての失敗表現は「カーネルが NaN を書く」方式（CE の前例。`__trap()` は sticky error で同 context を壊すため採らない）。構築（NVRTC・モジュールロード）の呼び出しも `with_driver_call` で包む（`ops.rs:1405` 付近の doc の fail-open の窓）。**監査の追記**: 各 CU 行は入力・出力・scratch の世代（`resource_generations`）を `with_driver_call` へ渡す。`ops.rs:1420` の `with_driver_call` は世代を取るが、各モジュールの `with_driver_call(self.ordinal, f)`（`im2col.rs:203`・`layer_norm.rs:121` 等）は取らない。ホスト経路は `self.stream` 上で確保するため暗黙に満たされるが、常駐は外部バッファが入るため世代検査が要る（段階 1 の渡し方は未確認） | 構築中の sticky error が観測されず、poison されないまま使い続ける |
| (i) | ホストへ黙って落とさない。未対応は `Unsupported`（A08）。既定の `BackendOps` フックが `Unsupported` を返す契約を保つ | 判定の迂回経路ができる |
| (j) | **カーネル・起動 config の共有**: ホスト経路と常駐経路でカーネル・起動 config を完全に共有する。移設の主目的であり、同一デバイスの Tape 参照と bit 一致させる根拠でもある。新設カーネルは共有できないため、bit 一致を別途示す必要がある（§6） | 両経路で丸め順序が食い違い、parity が崩れる |
| (k) | **寸法とバッファ長の整合**: スカラー引数（寸法）とバッファ長の整合は呼び出し元の責務で、カーネル側の手動境界チェックは寸法を信頼する（`launch_three_buffer_resident` の SAFETY と同じ）。どの検証が担保するかを行ごとに書く。**監査の追記**: `_into` は `ops.rs` の事前検査（`im2col_out_shape`〈`ops.rs:6151`・`:6198`、`tensor-core/src/ops_shape.rs:1457-1484`〉等）に頼らず、行ごとに再検査する。CU-1／CU-2: rank 4、`groups \| cin`、`k_g == cin_g·kh·kw`、`cin_g >= 1`、`out[0] == N`、`P == h_out·w_out`。CU-6: 非 `dim` 軸の `out_shape[a] <= in_shape[a]`。CU-9: `validate_and_shape`（`pooling.rs:368`）と `validate_index_domain`（`:255`）。ホスト経路と共有する | 寸法とバッファ長が食い違うと、カーネルの添字が確保範囲を超える |

## 4. 移設の行（CU-1〜CU-9）

呼ぶ API はいずれも cudarc の `launch_builder(..).launch(cfg)`（`unsafe fn`）。移設後の形は共通で、デバイス引数（`CudaArg`／`CudaArgMut`、i32 用の型は (d)）を受けるヘルパー（例: `launch_im2col_into(stream, &CudaArg, &mut CudaArgMut, &LaunchShape)`）を作り、ホスト経路はこれまでどおり H2D 後にそれを呼ぶ。`unsafe` ブロックの数は変えない。

| ID | 現在の場所（`crates/backend-cuda/src/`@0328d8d5d） | カーネル | 使う下流 | 行固有の不変条件・カーネル側の REQ-8 検査（ソースで確認した事実） |
|----|------|------|------|------|
| CU-1 | `im2col.rs:276`（`CudaIm2col::run_im2col_f32`） | `im2col_f32`（`kernels_im2col.rs:72`） | #4502（forward）・#4503（dW の col 再計算） | 入力長は `numel_in` と照合（`im2col.rs:243-244`）。出力は `alloc_uninit_f32(numel_out)`。カーネルは `idx < numel`（`:81`）と `h >= 0 && h < h_in && w >= 0 && w < w_in`（`:104`）を検査してから `in` を読む。`idx` は `long long`。1 スレッド 1 出力要素。`numel_out == 0` は早期 return（0 要素の契約を保つ）。`LaunchShape::derive`（`im2col.rs:119`）が `i32` 変換を担う。**監査の条件**: `LaunchShape::derive` は `k_g == cin_g·kh·kw`・`groups \| cin`・`out_shape[0] == N`・rank 4 を検査せず（rank は `debug_assert_eq!` のみ。`:227-236`）、これらを担保するのは `ops.rs` の `im2col_out_shape` である。常駐部品が `ops.rs` を経由せず `_into` を直接呼ぶと `n*cin+c` の範囲外読み出しになり得るため、`_into` 内で再検査する（§3 (k)）。入力実長は `numel_in` と**等値**で比較し（`:244`）、`numel_i` の `i32` 検査（`:257`）を `numel_out as u32`（`:264`）より前に置く順序を保つ。出力は `alloc_uninit_f32` だが、カーネルは範囲外でも `out[idx] = 0` を書くため全要素が書かれる。`LaunchShape` は private のため、ヘルパーは `im2col.rs` 内に置く |
| CU-2 | `im2col.rs:371`（同 `run_col2im_f32`） | `col2im_f32`（`kernels_im2col.rs:123`） | #4503（dX） | atomic を使わず 1 スレッドが 1 出力要素を書く（`acc` は `double`）。`d_col` の読み出しは `oh >= h_out`・`ow >= w_out` を `continue` で検査してから（`kernels_im2col.rs:151`）。`idx < numel`（`:132`）。**監査の条件**: CU-1 と同じ再検査に加え、`cin_g == 0`（`cin / groups.max(1)`）を拒否する（カーネル内で `c / cin_g` がゼロ除算になる）。`col_idx`（`:156`）は `oh`・`ow` 以外を検査しないため、`d_col` の長さは `numel_col` と等値にする。出力は全要素書き込み（`acc = 0` から） |
| CU-3 | `layer_norm.rs:198`（`CudaLayerNorm::run_layer_norm_f32`） | `layer_norm_f32`（`kernels_layer_norm.rs:57`） | #4505 | grid = `rows`・block = 32（`LAYER_NORM_BLOCK_DIM`。`layer_norm.rs:31`。単一 warp）。カーネルは `row >= rows` で return（`:69`）。`w`／`b` が無いときは `hidden` 要素のダミーを渡す（`has_weight == 0` でも `w[i]` を無条件に発行する predicated load があり得るため。`layer_norm.rs:143-155` のコメント）。常駐版でもダミーは `hidden` 要素以上にし、(g) で保持する。検証は `validate_layer_norm_launch`（`layer_norm.rs:38`）を共有する。**監査の条件**: カーネルは単一 warp 前提で `__shfl_xor_sync` の full mask を使い（`kernels_layer_norm.rs:80-95`）、`blockDim.x == 32` の検査はカーネルになく `LAYER_NORM_BLOCK_DIM` 定数に依存する。起動 config を引数で受けるヘルパーに一般化しない。ダミー `w`／`b` は `hidden` 要素を `zero_fill` する。出力は全要素書き込み |
| CU-4 | `norm_backward.rs:344`（`run_layer_norm_backward_f32` の dx） | `layer_norm_bwd_dx_f32`（`kernels_norm_backward.rs:195`） | #4505 | 出力 `mean_out`・`rstd_out` は **`double`**（`rows` 要素の内部 scratch。(d)(g)）で、`lane == 0` だけが書く（`:238`）。`row >= rows` で return（`:209`）。block = 32（`NORM_BWD_DX_BLOCK_DIM`）。検証は `validate_norm_backward_launch`（`norm_backward.rs:69`）を共有する。**監査の条件**: `mean`／`rstd` は `CudaSlice<f64>` の scratch で、`CudaArg` は f32 専用のため型の一般化か scratch の独自構造が要る（(d)）。ホスト経路は `alloc_zeros`（`:333-335`）だが、カーネルは `lane == 0` で全 `rows` 行を書くため `_into` では非ゼロ初期化でも足りる。多段起動の途中失敗は §3 (a) の追記を参照 |
| CU-5 | `norm_backward.rs:396`（同 dwdb） | `layer_norm_bwd_dwdb_f32`（`kernels_norm_backward.rs:280`） | #4505 | `mean_in`・`rstd_in` は CU-4 の出力で、**同一ストリームの投入順**に依存する。1 スレッド 1 列で `col >= hidden` なら return（`:292`）。`has_weight`／`has_bias` が真の側だけ書く。dγ／dβ を勾配連結バッファの offset へ書く場合は (e) の部分ビュー（`with_view_mut_pair`）を使い、書かない側もダミー（`hidden` 要素）を渡す（現行コード `norm_backward.rs:377-384` と同じ predicated-write 対策）。累積は `double`（`acc = (double)term + acc`。coding-rust.md の勾配の長軸縮約契約）。**監査の条件**: (1) dγ／dβ に `with_view_mut_pair` を使うときは `first.end <= second.start` が必要で、満たさないと `None` が返る（`memory.rs:383-388`）。`None` は型付きエラーにし、γ が先の並びを明記する（逆順なら引数を入れ替える）。(2) カーネルは `dw[col] =`（上書き。`kernels_norm_backward.rs:310`）のため、勾配バッファが加算契約でないことを確認する（**train_chain の契約は未確認**）。(3) `mean`／`rstd` は CU-4 の出力に依存するため、同一ストリーム順が前提。ゼロ長は dw／db をゼロで返す（`norm_backward.rs:311-318`）ため、`_into` では `zero_fill` が要る |
| CU-6 | `gather_scatter.rs:259`（`run_gather_f32`） | `gather_f32`（`kernels_gather_scatter.rs` の `GATHER_F32`） | #4506（Embedding forward） | `in`・`index`（`int`）・`out`・`out_shape`／`in_strides`（`int` の配列。`rank` 要素）。カーネルは `idx < numel` を維持し、`index_val` が `[0, in_dim_size)` の外なら `0.0f` を書く縦深防御を持つ。**これは意味論の検査ではない**: 部品契約の「ids が範囲外なら `InvalidArgument` を書き込み前に返す」は別に満たす必要がある（§6 N-6）。shape／stride 配列の置き場は (d)(g)（起動ごとの `clone_htod` は §8 の転送予算に影響する）。**監査の条件**: カーネルが守るのは `dim` 軸の `index_val` だけ（`kernels_gather_scatter.rs:86`）で、非 `dim` 軸は `out_shape[a] <= in_shape[a]` を前提にし、`run_gather_f32` 自身は検査しない（`gather_scatter.rs:186-237`。`gather_out_shape` と `debug_assert` 頼み）。`_into` に再検査を置く（§3 (k)）。`index.len() == numel_out`（`:198`）は継承する |
| CU-7 | `gather_scatter.rs:393`（`run_scatter_f32`。Add と Overwrite が同じブロックで `func` だけを切り替える） | `scatter_add_f32`／`scatter_overwrite_f32`（`SCATTER_ADD_F32`） | #4506（Embedding backward）・#4504（MaxPool2d backward） | `index` はアドレスに使わず、`index[p] == dim_coord` の比較にだけ使う。`input` は別バッファ（(e)）で、MaxPool2d backward では 0 で初期化した `[N·C, H·W]`（`memory.rs::zero_fill`〈`:589`〉）。累積は `acc = (double)input[idx]` から `j` の昇順に `acc += (double)src[p]` し、最後に 1 回だけ `float` へ丸める。これは CPU の `scatter(Add)`（f64 で index 順に加算し最後に 1 回 f32 へ丸める。`compat-gpu-fit-entry-decision.md` §17 の #4384 記録）と同じ契約。**計算量**は出力要素ごとに `dim_len` 回の走査で、Embedding backward では出力 `[vocab, D]`・`dim_len = m` のため大きい。性能は #4506 で実測する（本記録では判定しない）。`padding_idx` 行のゼロ化の意味論は CPU 部品（`ops_train_chain_parts.rs:1357`）を参照し、適合を #4506 で確かめる（要確認）。**監査の条件**: `index` は比較にだけ使い（`kernels_gather_scatter.rs:150-156`・`:201-205`）、`p` は `index_shape` と `len` が一致する限り範囲内。`input` と `out` は別バッファにする（`__restrict__`・全要素書き込み）。**ゼロ長**: `run_scatter_f32` は `numel_index == 0` で `input.to_vec()` を返す（`:339-345`）ため、`_into` では `out` へ `input` を D2D コピーする（怠ると未初期化の `out` が残る） |
| CU-8 | `softmax.rs:502`（`run_row_kernel_f32_raw`。softmax と log_softmax が共有） | `softmax_f32_onepass`／`softmax_f32_twopass`（`kernels_softmax.rs`） | #4507（forward）・#4508（backward の再計算） | persistent grid（`derive_persistent_grid_*`）で `row < rows` のグリッドストライド。`float4` は `cols % 4 == 0` のときだけ（`:147`）で、端は `base + 3 < cols` で検査する。**(f) のアラインメント**が本行の固有の論点。1 パス経路の `shared_mem_bytes = cols * 4` は `softmax_route` が予算以下と判定した値だけ。ホスト版の `x_dev`・`out_dev` は確保直後のバッファ全体で先頭から始まる（確保ごとの境界保証の具体値は cudarc／プールの実装に依存し、本記録では未確認）。`_into`＋部分ビューでは先頭オフセットが任意になり得る。MHA の `[B, H, L, L]` は全体バッファを渡す想定（要確認: #4507）。**監査の条件**: (f) の方針（offset を引数で受ける）に従う。`out` の長さ検査が要る（ホスト版は `out` を `x.len()` で確保するため `validate_softmax_launch`〈`softmax.rs:435`〉は `x` の長さしか見ない）。`rows == 0 \|\| cols == 0` は早期 return（`:437`） |
| CU-9 | `pooling.rs:415`（`run_max_pool2d_f32`） | `max_pool2d_f32`（`kernels_pooling.rs:75`） | #4504（forward。backward での索引の再計算） | 出力は `out`（f32）と `idx_out`（**`int`**）。`idx_out` は `h * w_in + w` の平面内添字で、決定記録 #4384 の「索引は入力から再計算する」に従い **f32 へ符号化しない**。内部 scratch（`CudaSlice<i32>`）に置き、CU-7 の `index`（`int`）へそのまま渡す（(d)(g)）。`validate_index_domain`（`pooling.rs:255`）で `H·W <= i32::MAX` を検査する（Tape の上限と一致）。カーネルは `idx < numel`（`:83`）と、`in` の読み出し前に `h`・`w` の範囲を検査する。添字は `long long`。**監査の条件**: `idx_out` は `i32` scratch（ホスト版は `alloc_zeros<i32>`。`pooling.rs:400`）。`validate_index_domain`（`:255`）と `validate_and_shape`（`:368`）の再検査を `_into` に残す。出力は全要素書き込み |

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
| N-6 | Embedding の ids。#4506 | ids は f32 符号化の `DeviceBuffer` で届き、`upload_embedding_ids`（`crates/autodiff/src/optim/device_store/train_chain.rs:3297`）が H2D の前に有限・整数・範囲を検査する。CPU 部品は書き込み前に ids を再検査する（`decode_embedding_ids`）。CUDA のカーネルは `[0, in_dim_size)` の外を 0 にする縦深防御だけを持ち、`InvalidArgument` を返せない（(h)）。gather の `index` は出力と同じ shape（`index.len() == numel_out`。`gather_scatter.rs:198`）なので `[m]` の ids を `[m, D]` へ広げる必要がある | (1) f32 の ids を `int` へ変換して D 方向へ広げる前処理を、`cast.rs` の `cast_f32_to_i32`（`kernels_cast.rs:73`）の移設で賄えるか、専用カーネルが要るか。(2) 書き込み前の ids の再検査をデバイスで満たす方法 | (2) の案: (i) 失敗フラグ付きの検査カーネルを新設、(ii) `upload_embedding_ids` のホスト検証と CU-6 のカーネル内の範囲検査で足りるとする判断（所有者判断。CE の `kernels_cross_entropy.rs:38` は同様に「ホスト検証が先に止め、カーネルは NaN を書く多層防御」とした前例。**監査の意見: (ii) 単独は不可**。下記）、(iii) D2H で読み戻す（§8 の D2H・待ちの予算に当たるため不採用の見込み） |
| N-7 | MHA の bias 勾配（`bias_grad_rows_f64`）・`dx = ((dv + dk) + dq)`・Conv の dW の `reduce_axes_to_target_f64`。#4503・#4508 | CPU 部品は tensor-core の host の f64 縮約核を呼ぶ。dx は加算の順序を固定している（`ops_train_chain_mha.rs:15-22`） | §5 の `launch_bias_reduce`・`launch_binary_resident` が同じ f64 累積・同じ順序で bit 一致するか。Metal では soft-f64 が bit 一致契約（coding-rust.md）。CUDA の `launch_sum_axis_generic_into` の累積型は未確認 | 一致しなければ縮約カーネルの新設（新規 `unsafe`）。**監査の追記**: `launch_sum_axis_generic_into`（`reduce.rs:421-470`）は f64 を軸方向に昇順逐次加算し 1 回だけ f32 へ丸める契約で、bit 一致の見込みは高い（静的突合）。ただし軸長 1 のときは直接コピーが要る（`-0.0` を保つため。`gemm.rs:5997-6002`）。同関数はゼロ次元を `Err` にする（`reduce.rs:423-431`） |

**N-1〜N-7 への監査の意見**（§14.2 に集約。いずれも承認ではない）: N-1 は選択肢 (a)（gather で代用）が添字の H2D で §8 の予算（H2D ≤ 2）に当たるため、(b) の新設を先に所有者へ提示し (a) は予算を満たす場合に限る優先順を推奨する。N-2 は新設が現実的で、f64 逐次総和の順序契約は #4508 で固定する。N-3 は Conv の `[1,Cout,1,1]` が GEMM の epilogue に載らない可能性が高いとの見立てに同意する。N-4 は `launch_transpose_f32_into` が private `fn` のため `pub(crate)` 化は可視性変更であり、実装 PR で明記することを条件にする。N-5 は `UnaryElementwiseOp` の定義を監査では見つけられず、スカラー倍の有無は推測のままで、`kernels_scalar_op.rs` の移設を第一にするのは妥当。

**N-6 への監査の意見（(ii) 単独は不可）**: メモリ安全性の面では (ii) で足りる（gather は `dim` 軸の範囲外を 0 にし〈`kernels_gather_scatter.rs:86`・`:101`〉、scatter は `index` を番地に使わない）。論点は A08（整合性）と CPU 契約との同等性である。**cast のマスキング**: `cast_f32_to_i32`（`kernels_cast.rs:72`）は NaN→0・小数は切り捨て・範囲外は飽和のため、NaN・`1.5`・`-0.5` はカーネル内の範囲検査より前に有効な行番号（0 や 1）へ化ける。CPU 部品は非有限・非整数・負・範囲外を `InvalidArgument` にする（`backend-cpu/src/ops_train_chain_parts.rs:1177-1190`）。`embedding_forward_device_core` はバックエンドのトレイト入口で `DeviceBufferView` を直接受ける（`:1196`）ため、部品の外側の層に守らせる (ii) は CPU と防御の厚みが非対称になる（推測を含む）。失敗の観測性も、CE は NaN を書く（`kernels_cross_entropy.rs:38` 付近）のに対し gather は無言で `0.0` を書く点で劣る。次のいずれかを条件にする。(ii-a) cast を使わず、カーネル内で CE と同形の復号（有限・整数・`id < 2^31`・整数同士の範囲比較）を行い、不正は NaN で表す専用 NVRTC カーネル（提案。`[m]` の ids から `[m,D]` への展開と形状 H2D を避けられるが、(j) のカーネル共有を手放す。gather は純コピーで bit 一致は自明、scatter-add は f64 昇順の加算順テストが要る。起動を載せる `launch_three_buffer_resident` は意図的に private〈`elementwise.rs:845-848`〉で、子モジュール化か可視性変更かは所有者の判断事項）。(ii-b) (ii) を採るなら、出所が `upload_embedding_ids` のハンドルだけであることをバックエンド入口（`Unsupported`）で担保し、不正 ids の注入テストを `#[ignore]` で置く。(i)（検査カーネル＋失敗フラグ）は D2H と待ちが増えるため不採用、(iii) も不採用に同意する。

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
| security-auditor の独立監査（本記録の §14） | 実施済み（2026-11-27。静的突合のみ）。移設 PR ごとの再監査は後続 |
| (f) の方針（全体バッファのみ／offset 検査）の確定 | #4507 |
| (g) の保持方式（ワークスペース／呼び出し元保持）の確定 | #4502〜#4508 の各 PR |
| N-1〜N-7 の確定（既存で足りるか、新設か） | #4502〜#4508 の各 PR（新設は本記録へ追記して #4501 の範囲に入れる） |
| 実機（GB10・RTX 3060）での NVRTC・parity・アラインメント・stream 順序の確認 | #4509 |
| `ResidentChainNode` の残差加算（`residual_add_device_tracked`。`crates/autodiff/src/optim/device_store/train_chain.rs:2566`）の CUDA 実装。**CPU の実装だけがあり**（`backend-cpu/src/ops.rs`・`ops_train_chain_parts.rs:1268`）、backend-cuda に実装がない。#4487 の分解（#4502〜#4509）に含まれない | **範囲外・未起票**（起票は所有者の承認後。`out-of-scope-tracking.md`） |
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

**監査の指摘（2026-11-27）: この基準表（`grep -c "unsafe {"`）だけでは検査として不十分である**。表の件数自体は実測と一致する（im2col 2・layer_norm 1・norm_backward 4・gather_scatter 3・softmax 1・pooling 3・elementwise 7・memory 5・gemm 28・cast 1・transpose 3・reduce 12）が、(1) 表に載せたファイルしか見ず新規ファイルの `unsafe` を検知できない、`unsafe impl`（`gemm.rs:6832`）・`unsafe extern`（`nvrtc.rs:1797`・`:2090`・`:3562`）も見逃す、(2) カーネル `func` や起動 config を引数で受ける形に一般化すると、1 ブロックのまま別カーネルを起動できる（件数は同数で到達範囲だけが広がる）、(3) 1 つ増やして 1 つ減らす変更や、ブロック内の起動数の増加を検知できない、(4) コメント内の `unsafe {` も数える（`memory.rs` は 5 のうち実ブロック 3）。代替として、移設 PR は次を示す。(a) backend-cuda crate 全体で `unsafe` の全出現（`unsafe {`／`unsafe fn`／`unsafe impl`／`unsafe extern`）をコメントを除いて数えた前後比較。(b) ブロックごとの「所属関数・到達可能なカーネル・可視性」の一覧表。(c) `ops.rs`（0 のまま）と autodiff・facade 側の増減。(d) 可能なら `clippy::undocumented_unsafe_blocks` の有効化の提案（ワークスペースの lints に該当設定は見当たらなかった）。

移設 PR は、対象ファイルの件数が変更の前後で同じであること（`ops.rs` は 0 のまま）を PR 本文に示す。新設を承認した PR は、増えた件数と CU／N の ID を示す。

## 14. security-auditor の監査結果（2026-11-27）

実施済み。対象 SHA は記録基準 `0328d8d5d` と、監査時の main `1d46c7d33` の突合（行番号は main 側の値が数行ずれる。例: `upload_embedding_ids` は `:3302`、本記録は `:3297`）。**静的突合のみで、実機・NVRTC の挙動は確認していない**。ファイル編集・issue／PR への投稿は行っていない。これは承認ではなく、承認は #4501 で所有者が行う。

### 14.1 行 ID ごとの判定

総評: 移設 9 行の基本方針は妥当（`launch_three_buffer_resident`〈`elementwise.rs:853`〉が自身で実長を検査する形〈`:867-878`〉で先例になる）。ただし SAFETY 根拠には、一般化すると崩れる前提が 2 系統ある。形状整合の検査が呼び出し元（`ops.rs`）頼みである点（CU-1・CU-2・CU-6）と、N-6 の cast マスキングである。以上から全行を「条件付き OK」とした。

| ID | 判定 | 条件（詳細は §3・§4 の「監査の条件」） |
|----|------|------------------------------------------|
| CU-1 im2col | 条件付き OK | `_into` 内の再検査、実長の等値比較、`numel_i` の `i32` 検査の順序、全要素書き込みの確認、ヘルパーは `im2col.rs` 内 |
| CU-2 col2im | 条件付き OK | CU-1 と同じ再検査に加え `cin_g == 0` の拒否、`d_col` 長の等値 |
| CU-3 LayerNorm fwd | 条件付き OK | `validate_layer_norm_launch` の共有、単一 warp 前提のため起動 config を引数化しない、ダミーの `zero_fill` |
| CU-4 LN bwd dx | 条件付き OK | f64 scratch の型扱い（(d)）、多段起動の検証・確保を最初の起動の前に |
| CU-5 LN bwd dwdb | 条件付き OK | `with_view_mut_pair` の並びと `None` の型付きエラー、上書き契約の確認（**未確認**）、同一ストリーム順、ゼロ長の `zero_fill` |
| CU-6 gather | 条件付き OK | 非 `dim` 軸の再検査、`index.len()` の継承、形状配列の置き場（(g)・§8） |
| CU-7 scatter | 条件付き OK | `input` と `out` は別バッファ、`numel_index == 0` の D2D コピー |
| CU-8 softmax | 条件付き OK | (f) の書き換え後の方針、`out` の長さ検査 |
| CU-9 max_pool | 条件付き OK | `idx_out` の `i32` scratch、`validate_index_domain`・`validate_and_shape` の再検査 |

### 14.2 N-1〜N-7 への意見・見落としの指摘

- N-1〜N-7 への意見は §6 の末尾に反映した（N-6 は (ii) 単独不可で、(ii-a) か (ii-b) の二択）。
- 整数・grid は、確認した範囲では問題ない（grid は `x` 次元のみ、`numel`・`rows` は `i32::MAX` 以下に検査、添字は `long long`、max_pool の `(int)(h*w_in+w)` は `H·W <= i32::MAX` 検査と整合）。実機では未確認。
- 見落としとして次を指摘した: (1) 多段起動の途中失敗（§3 (a) に反映）、(2) ゼロ長は「何も書かない」とは限らない（§3 (b)・CU-5・CU-7 に反映）、(3) 同一 context・世代の担保（§3 (h) に反映）、(4) (f) は記述どおりには実装できない（§3 (f) を書き換え）、(5) (g) の保持方式は型の都合で実現できない部分がある（§3 (g) に反映。#4501 の承認事項）、(6) 性能と TDR（推測）: scatter-add は出力要素ごとに `dim_len` 回走査し、Embedding backward（`[vocab,D]`、`dim_len = m`）はディスプレイ接続の RTX 3060 で長時間カーネルになり得る。性能判定は #4506 に委ねるが、(ii-a) の専用カーネルを選ぶ根拠にもなる、(7) 記録内の `train_chain.rs` はすべて `crates/autodiff/src/optim/device_store/` 配下であり backend-cuda ではない（パスを修飾して訂正済み）。
- §13 の基準表は検査として不十分（§13 に反映）。

### 14.3 要確認（報告と記録・実機の食い違い、または未確認のため、書き換えず残す）

- CU-5: 勾配バッファが「加算」契約でないか（`train_chain` の契約は未確認）。カーネルは上書き（`dw[col] =`）。
- §3 (h): 段階 1 の `with_driver_call` への世代の渡し方（未確認）。
- §3 (f): 基底確保の 256 バイト整列（`gemm.rs:5788-5793` の前提で、実機未確認）。
- N-5: `UnaryElementwiseOp` にスカラー倍が含まれるか（監査でも定義を見つけられず、推測のまま）。
- N-2: `softmax_vjp_rows` の総和順（監査側も未読）。
- 行番号: 本記録は `0328d8d5d`、監査は `1d46c7d33` を読んでいる。本記録 §1 の「ずれはなかった」は `0328d8d5d` 基準の記述で、main では数行ずれる箇所がある。実装 PR で再確認する。

### 14.4 承認時の条件の候補（所有者判断）

**以下は監査が提案する候補であり、所有者が承認した、という記録ではない**。承認と条件の確定は #4501 で所有者が行う。

1. 承認範囲は CU-1〜CU-9 の**移設のみ**とし、N-1〜N-7 の新設は個別承認とする。
2. 移設 PR ごとに security-auditor の再監査を受ける。
3. 起動ヘルパーは `func`・起動 config を引数で受けない（カーネル固定）。
4. `_into` に §3 (k) の再検査を実装し、ホスト経路と共有する。
5. (g) の保持方式と (f) の方針を、実装前に所有者へ確認する（autodiff 側の型変更を含む場合は別承認）。
6. N-6 は (ii-a) か、(ii-b) の出所制約を入口で担保する場合に限り承認する。cast 経由で不正 ids が有効な行に化ける実装は不可とする。
7. §13 の検査を crate 全体＋ブロック一覧に改め、PR 本文に添付する。
8. tolerance・閾値・baseline は変更しない。
9. 実機（GB10・RTX 3060）の確認は #4509 まで未達であり、「実機検証済み」と書かない。

## 15. 所有者の承認（2026-11-27）

出典: #4501 の承認コメント（https://github.com/Fandhe-AI/fandhe-ai/issues/4501#issuecomment-7220302559）と条件 5 の確認（https://github.com/Fandhe-AI/fandhe-ai/issues/4501#issuecomment-7220320871）。チャットでの回答「条件 9 項を付けて承認」による。

移設 CU-1〜CU-9 を、次の条件付きで承認した。承認した範囲が #4502〜#4508 の実装の上限となる。

1. 承認範囲は CU-1〜CU-9 の移設のみ。新設候補 N-1〜N-7 は、実装 PR で新設が要ると確定した時点で個別に承認を得る
2. 移設 PR ごとに security-auditor の再監査を受ける
3. 起動ヘルパーはカーネル（`func`）・起動 config を引数で受けない（カーネル固定）
4. `_into` は `ops.rs` の事前検査に頼らず、§3 (k) の形状再検査を実装し、ホスト経路と共有する
5. scratch の保持方式（§3 (g)）と float4 の offset 方針（§3 (f)）は、所有者が次のとおり確認した
   - **(f)**: `_into` は先頭 offset（f32 要素数）を引数で受け、`cols % 4 == 0` かつ offset % 4 ≠ 0 のときは起動前に `Unsupported` を返す（fail-closed）。staging コピーは採らない。この拒否に当たる構成が出た場合、実装 PR は止めて所有者へ戻す
   - **(g)**: backend-cuda 内のワークスペース（`GemmDeviceWorkspace` 相当）に f64・i32 の scratch と形状配列を置き、autodiff の型（`train_chain_hold`）は変えない。ワークスペースの作り直し（拡張）で旧 scratch を drop するのは同期点の後に限る。§8 の転送予算（待ち ≤ 1）を超える構成になる場合、実装 PR は止めて所有者へ戻す
6. Embedding の ids は、cast（NaN→0・小数切り捨て）で不正な ids が有効な行に化ける実装を不可とし、(ii-a) カーネル内の復号と検査、または (ii-b) 出所制約の入口での担保、のいずれかに限る（§6 N-6）
7. unsafe の数は backend-cuda crate 全体（`unsafe {`／`unsafe fn`／`unsafe impl`／`unsafe extern`、コメント除外）で数え、ブロックごとの所属関数・到達カーネル・可視性の一覧を PR 本文に添付する（§13 の代替方式）
8. tolerance・閾値・baseline は変更しない
9. 実機（GB10・RTX 3060）の確認は #4509 まで未達であり、「実機検証済み」と書かない

## 16. #4502（Conv2d forward）の実装結果（2026-11-27）

出典: 実装 PR（イシュー #4502。親 #4487）。**静的突合とコンパイル・driver 非接触の単体テストのみで、実機・NVRTC の挙動は確認していない（「実機検証済み」ではない。実機は #4509）**。

### 16.1 CU-1（im2col の移設）

- `crates/backend-cuda/src/im2col.rs` の im2col 起動ブロックを、カーネル固定の private 関数 `launch_im2col_kernel`（`CudaArg`／`CudaArgMut` 受け）へ移した。ホスト入力版 `run_im2col_f32`（H2D 後に `CudaArg::Slice`）と常駐版 `launch_im2col_f32_into` の両方がこの 1 か所を通る。`func`・起動 config は引数で受けない（承認条件 3）。`// SAFETY:` は本 doc の CU-1 を引用する。
- §3 (k) の再検査は `validate_im2col_launch`（rank 4・`groups | cin`・`cin_g >= 1`・`k_g == cin_g*kh*kw`・`out[0] == N`・`P == h_out*w_out`）に集約し、ホスト版・常駐版が共有する（承認条件 4）。rank は `LaunchShape::derive` の添字アクセスより前に検査する。長さは `==` で比べ、`numel_i` の `i32` 検査は `numel_out as u32` より前に置く。`numel_out == 0` は常駐版で何もせず `Ok`。
- 単体テスト（driver 非接触）: `im2col::tests::validate_im2col_launch_*`。

### 16.2 N-3（bias）の結論: 新設なし。「GEMM の出力レイアウトで吸収」で実装した

- 常駐 GEMM の epilogue（`gemm_tiled_bias_act_f32`）の bias は列（n 軸）方向で、Conv の bias はチャネル（GEMM の行）方向のため、`[Cout_g, P]` の向きでは載らない。そこで `(n, g)` ごとに `Cᵀ [P, Cout_g] = colᵀ [P, K_g] · W_gᵀ [K_g, Cout_g] + bias[col]`（Relu は epilogue の `act` で融合）を `launch_tiled_bias_act_f32_resident` で求め、`launch_transpose_f32_into` で `[Cout_g, P]` へ戻す。**新設カーネル・新規 `unsafe` なし**（既存ヘルパーの再利用。§5 の `launch_transpose_f32_into` は private から `pub(crate)` へ可視性だけ変更した）。
- bit 一致の静的な根拠: (i) 各出力の積和は同じ k 順・同じ乗数の fma（`fma(a, b, acc)` の乗数は可換）、(ii) epilogue の `v += bias[col]` は Tape の `ew_add_f32`（`a + b`）と同じ単一の IEEE 加算、(iii) Relu の式は `ew_relu_f32` と同じ、(iv) 転置は丸めのないコピー。
- **未確認（#4509 で実機に回す）**: ホストが Pipeline を選ぶ形状（`P % 4 == 0 && K_g % 4 == 0`）では、(T) は Classic 構造の epilogue 版になる。Classic と Pipeline の bit 同一性は `kernels_tiled_pipeline.rs` 冒頭の GB10 実測にしか根拠がなく、本形状では未検証（段階 1 の Linear の常駐 forward と同じ前提）。不一致が出たら、判定を緩めずに止めて所有者へ戻す。
- 精度は常に FP32 strict の tiled 経路（`linear_forward_device` と同じ）。`gemm_precision()` が TF32 系の opt-in のときの Tape 側（per-batch TF32）は bit 一致の対象外。

### 16.3 GEMM のカーネル選択と staging（所有者の確認が要る点）

- ホストの Tape 経路は `(n*G+g)*Cout_g*K_g` を `a_offset` として渡し、`K_g % 4 == 0` なら常に 4 の倍数なので、Pipeline か Classic かは `P`・`K_g` の 4 の倍数性だけで決まる。常駐側の重みは連結バッファ内の view で、offset が 4 の倍数でないことが普通に起こる。
- そこで bias なしの経路は、ホストが Pipeline を選ぶ形状（`P % 4 == 0 && K_g % 4 == 0`）で重みの offset が 4 の倍数でないときに限り、重みを backend 内ワークスペースの整列スロットへ `copy_from_dtod`（コピーは bit 不変）してから GEMM へ渡す（先例: `launch_gemm_dw_device` の staging）。偽の `a_offset` は渡さない（cp.async の整列違反になる）。それ以外の形状は Classic で整列不要なのでコピーしない。bias あり経路は重みを転置スロット（offset 0）へ作るので staging は不要。
- **確認事項**: §15 の条件 5 (f) は「softmax の float4 の `_into` では staging コピーを採らず、4 の倍数でない offset は `Unsupported`」と確認している。本件は GEMM のオペランドで §3 (f) の「`launch_gemm_dw_device` と同様に staging する」先例に沿うが、この staging が (f) の確認の範囲に入るかは所有者の判断を要する（入らない場合は、該当形状を `Unsupported` にする変更が小さく済む）。**承認済みとは書かない**。

### 16.4 scratch の保持（§3 (g)・承認条件 5 (g)）

- `col`・`colᵀ`・`W_gᵀ`・`Cᵀ`・活性化前の出力・staging は、`CudaIm2col` が持つ backend 内ワークスペース（`Mutex<ConvDeviceWorkspace>`。grow-only。`GemmDeviceWorkspace` 相当）に置き、起動を積み終えるまで `Mutex` を保持する。`PooledCudaHandle` や呼び出し元へ返さない一時バッファは使わない。autodiff の型（`train_chain_hold`）は変更していない。
- grow（作り直し）で外れた旧領域は**直ちに drop せず**、`ConvDeviceWorkspace::retired` へ退避する。退避の直後（途中失敗時も）に `record_event` で `fence` を記録し、次回の起動の冒頭で `fence.is_complete()`（非ブロッキングの問い合わせ）が真のときだけ `retired` を drop する。fence 完了は、旧領域を使う作業がすべて完了した（同期点を越えた）ことを意味するため、承認条件 5 (g)「旧 scratch の drop は同期点の後に限る」を、追加の待ち（§8 の待ち ≤ 1 は未変更）なしで満たす。ストリーム順序の解放だけを根拠にしない（§3 (g)）。`is_complete` はエラー時も偽を返すので保守側に倒れる。この方式の実機での確認は未了（#4509）。
- CUDA Graph capture 中は `CaptureExclusionRejected` で拒否する（ワークスペースのアドレスを Graph へ焼き込む設計は #4503 以降）。

### 16.5 `unsafe` の数

`origin/main`（`9becb0fe9`）と本変更で、`grep -rnE 'unsafe[[:space:]]*(\{|fn|impl|extern)' crates/backend-cuda/src` からコメント行を除いた件数は **168 → 168（増減 0）**。ファイル別: `im2col.rs` 2 → 2（CU-1 を移設。ホスト版・常駐版が同じ 1 ブロックを通る）、`ops.rs` 0 → 0、`gemm.rs` 29 → 29（可視性のみ変更）。到達するカーネルの追加はない（`im2col_f32`・`tiled_f32`／`tiled_pipeline_f32`・`tiled_bias_act_f32`・`transpose_smem_f32`・`ew_relu_f32` はいずれも既存）。

### 16.6 テストと security-auditor の再監査

- driver 非接触（CI で実行可能）: `ops::tests::conv2d_forward_device_*`（デバイス不一致・未対応 act・形状不一致・poison・旧世代）、`im2col::tests::validate_im2col_launch_*`。
- 実機（`#[ignore]`。**未実行**）: `crates/backend-cuda/tests/conv2d_forward_device_real_device.rs`（Tape 合成との bit 比較。Pipeline・Classic・offset 非整列・groups・特殊値）、facade の `cuda_conv_chain_forward_matches_tape_bitwise`。判定は bit 一致（NaN のみクラス一致）で、緩めていない。
- **security-auditor の再監査（承認条件 2）は、この実装を作成した実行環境に監査エージェントへの委譲手段がなく、未実施**。実装 PR のレビュー段階で実施し、結果をこの節の後ろへ追記する。

### 16.7 security-auditor の再監査（承認条件 2）

- **状態: 未実施**。本修正ラウンドの実行環境に security-auditor への委譲手段（サブエージェント起動）がなく、再監査の結果を記録できない。unsafe 件数は不変（168）だが、常駐デバイス入力から unsafe 起動へ至る経路（`launch_conv2d_forward` の入力・重み・bias の view と、scratch の寿命）が増えているため、承認条件 2 の再監査は引き続き必須であり、省略しない。
- 監査に渡す観点: (1) 入力・重み・bias の長さ・offset 検査（等値検査と `i32` 上限）が最初の起動より前にあること、(2) scratch の grow・退避・fence による drop 順序（§16.4）、(3) staging（§16.3。所有者の確認待ち）、(4) CUDA Graph capture 拒否。
- 再監査の観点追記（PR #4541 のレビュー指摘への対応）: 退避 scratch の寿命管理に「fence の記録が失敗した場合は古い fence を完了判定に使わず、fence を無効化してストリーム同期に成功したときだけ退避領域を解放する（同期も失敗なら保持）」を加えた（`im2col.rs::drain_retired_after_sync`）。再監査では、この経路でも drop が同期点の後になることを確認すること。再監査自体は未実施のまま。
- **所有者の承認は得ていない**（§15 は CU-1〜CU-9 の移設承認であり、本節の再監査・§16.3 の確認事項への承認ではない）。
