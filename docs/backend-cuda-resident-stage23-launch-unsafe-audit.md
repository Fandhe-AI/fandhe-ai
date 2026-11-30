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

### 16.3 GEMM のカーネル選択と重み view の整列（staging は採らない。所有者決定 2026-11-28）

- ホストの Tape 経路は `(n*G+g)*Cout_g*K_g` を `a_offset` として渡し、`K_g % 4 == 0` なら常に 4 の倍数なので、Pipeline か Classic かは `P`・`K_g` の 4 の倍数性だけで決まる。常駐側の重みは連結バッファ内の view で、offset が 4 の倍数でないことが普通に起こる。
- 当初案は、bias なし・ホストが Pipeline を選ぶ形状（`P % 4 == 0 && K_g % 4 == 0`）で offset が 4 の倍数でない重みを整列スロットへ D2D コピー（staging）して渡すものだった。**所有者の決定（2026-11-28）で staging は採らない**。当該構成は `check_conv_weight_alignment`（`im2col.rs`。driver 非接触の純関数）が `CudaError::UnsupportedLaunchLayout`（`BackendError::Unsupported`）で拒否する。偽の `a_offset` は渡さない（cp.async の整列違反になる）。
- 検査は 2 か所: `ops.rs::conv2d_forward_device_core` が**出力の確保より前**（空出力の分岐の後）、`launch_conv2d_forward` が最初の起動より前。bias あり経路は重みを転置スロット（offset 0）へ作るので整列に依らず対象外。それ以外の形状（Classic になる形状）は整列不要で対象外。
- staging 用のコピー・`staged` scratch・`copy_from_dtod` は削除した。固定するテスト: `im2col::tests::check_conv_weight_alignment_rejects_only_unaligned_pipeline_no_bias`・`ops::tests::map_conv_forward_error_maps_rejections_to_typed_errors`（Linux で回る）、実機テストの `rejected` ケース。

### 16.4 scratch の保持（§3 (g)・承認条件 5 (g)）

- `col`・`colᵀ`・`W_gᵀ`・`Cᵀ`・活性化前の出力は、`CudaIm2col` が持つ backend 内ワークスペース（`Mutex<ConvDeviceWorkspace>`。grow-only。`GemmDeviceWorkspace` 相当）に置き、起動を積み終えるまで `Mutex` を保持する。`PooledCudaHandle` や呼び出し元へ返さない一時バッファは使わない。autodiff の型（`train_chain_hold`）は変更していない。
- grow（作り直し）で外れた旧領域は**直ちに drop せず**、`scratch.rs::FencedRetire`（LayerNorm・MHA と共通の状態機械。独自実装は廃止）へ退避する。退避の直後（途中失敗時も）に `finish_retire` が `record_event` で fence を記録し（記録に失敗したら同期に成功したときだけ解放、同期も失敗なら保持）、次回の起動の冒頭の `begin_call` で fence の完了（非ブロッキングの問い合わせ）が確認できたときだけ drop する。fence 完了は、旧領域を使う作業がすべて完了した（同期点を越えた）ことを意味するため、承認条件 5 (g)「旧 scratch の drop は同期点の後に限る」を、追加の待ち（§8 の待ち ≤ 1 は未変更）なしで満たす。ストリーム順序の解放だけを根拠にしない（§3 (g)）。`is_complete` はエラー時も偽を返すので保守側に倒れる。この方式の実機での確認は未了（#4509）。
- CUDA Graph capture 中は `CaptureExclusionRejected` で拒否する（ワークスペースのアドレスを Graph へ焼き込む設計は #4503 以降）。

### 16.5 `unsafe` の数

merge 後（`origin/main` `04ab57d70` を取り込んだ状態）の実測。`git grep -hE 'unsafe[[:space:]]*(\{|fn|impl|extern)' -- crates/backend-cuda` からコメント行を除いた件数（`src`・`tests` 込み）は、`origin/main` **206**・本 PR の修正前 **206**・修正後 **206**（増減 0）。ファイル別（`src`）: `im2col.rs` 2 → 2（CU-1 を移設。ホスト版・常駐版が同じ 1 ブロックを通る。もう 1 つは既存の `run_col2im_f32`）、`ops.rs` 0 → 0、`gemm.rs` **28** → 28（本 PR で `gemm.rs` は変更しない。#4543 の `launch_transpose_f32_into` の `pub(crate)` 化が main に入っているため）。旧記載の「29」は誤りで、実測は 28 である。新しい `unsafe` は足していない。到達するカーネルの追加はない（`im2col_f32`・`tiled_f32`／`tiled_pipeline_f32`・`tiled_bias_act_f32`・`transpose_smem_f32`・`ew_relu_f32` はいずれも既存）。`launch_im2col_kernel`（`unsafe` を持つ）は、`input.len()`・`out.len()` の等値検査を起動の直前に自身でも行う（`numel_in` を引数で受ける）。

### 16.6 テストと security-auditor の再監査

- driver 非接触（CI で実行可能）: `ops::tests::conv2d_forward_device_*`（デバイス不一致・未対応 act・形状不一致・poison・旧世代）、`im2col::tests::validate_im2col_launch_*`。
- 実機（`#[ignore]`。**未実行**）: `crates/backend-cuda/tests/conv2d_forward_device_real_device.rs`（Tape 合成との bit 比較。Pipeline・Classic・offset 非整列〈Pipeline 形状・bias なしは `Unsupported` を確認〉・groups・特殊値）、facade の `cuda_conv_chain_forward_matches_tape_bitwise`。判定は bit 一致（NaN のみクラス一致）で、緩めていない。
- **security-auditor の再監査（承認条件 2）は、この実装を作成した実行環境に監査エージェントへの委譲手段がなく、未実施**。実装 PR のレビュー段階で実施し、結果をこの節の後ろへ追記する。

### 16.7 security-auditor の再監査（承認条件 2）

- **状態: 実施済み（2026-11-28）**。security-auditor が 2 回監査した。1 回目は取り込み前（b2d2c54f7）の事後監査で、重みの staging が条件 5 (f) に反するという P1 が出た。2 回目は修正後（d752360ea）の再監査で、判定は「マージ可」、P0・P1 はなかった。2 回目で確かめた点は次のとおり。unsafe は 206 → 206 で、当たる行は CU-1（`launch_im2col_kernel`）だけ。`check_conv_weight_alignment` の拒否条件は、`gemm.rs` の `tiled_f32_kernel_kind` が Pipeline を選ぶ条件（`a_offset % 4 == 0 && n % 4 == 0 && k % 4 == 0`）と過不足なく一致する。拒否と事前検査は、出力の確保と最初の起動より前にある。`FencedRetire` が旧 scratch を drop するのは同期点の後に限る（確保失敗の経路も同じ）。取り込みで main 側の部品を壊していない。P2 のうち、エラーメッセージの空白と本節の更新は本 PR で直した。残る 1 件（bias あり・Pipeline 形状の実機での bit 一致）は #4509 の実測で確かめ、不一致なら緩めずに止めて所有者へ戻す
- 監査に渡す観点: (1) 入力・重み・bias の長さ・offset 検査（等値検査と `i32` 上限）が最初の起動より前にあること、(2) scratch の grow・退避・fence による drop 順序（§16.4）、(3) 重み view の整列拒否（§16.3。staging は採らない）と、`validate_tiled_k_bound`・転置カーネルの有無の事前検査（最初の起動より前）、(4) CUDA Graph capture 拒否。
- 再監査の観点追記（PR #4541 のレビュー指摘への対応）: 退避 scratch の寿命管理に「fence の記録が失敗した場合は古い fence を完了判定に使わず、fence を無効化してストリーム同期に成功したときだけ退避領域を解放する（同期も失敗なら保持）」を加えた（現在は `scratch.rs::FencedRetire::finish_retire` が同じ規律を担う。`im2col.rs` 独自の `drain_retired_after_sync` は廃止）。再監査では、この経路でも drop が同期点の後になることを確認した（上記）。
- **所有者の承認は得ていない**（§15 は CU-1〜CU-9 の移設承認であり、本節の再監査への承認ではない。§16.3 の staging 不採用は所有者決定 2026-11-28。事後監査と追認の記録は §22）。

## 17. #4504（MaxPool2d。CU-9・CU-7 の移設）の実装記録

PR #4541（Conv2d forward。#4502）が §16 を追加するため、番号が衝突しないよう本節は §17 とした。承認（§15）の範囲内の移設だけを行い、N-1〜N-7 の新設はない。

### 17.1 移設したブロック（backend-cuda crate 全体の `unsafe` 出現数。コメント除く）

| 項目 | 前 | 後 |
|------|----|----|
| crate 全体（`unsafe {`／`fn`／`impl`／`extern`） | 168 | 168 |
| `pooling.rs` | 3 | 3 |
| `gather_scatter.rs` | 3 | 3 |
| `ops.rs` | 0 | 0 |

| ブロック | 所属関数 | 到達カーネル | 可視性 |
|----------|----------|--------------|--------|
| CU-9 | `CudaPooling::launch_max_pool2d_f32_into`（旧 `run_max_pool2d_f32` から移設。ホスト経路も本関数を呼ぶ） | `max_pool2d_f32` のみ | `pub(crate)` |
| CU-7 | `CudaGatherScatter::launch_scatter_f32_into`（旧 `run_scatter_f32` から移設。ホスト経路も本関数を呼ぶ） | `reduce` から選ぶ `scatter_add_f32`／`scatter_overwrite_f32` のみ | `pub(crate)` |
| （対象外・不変） | `run_avg_pool2d_f32`・`run_adaptive_avg_pool2d_f32`・`run_one_hot_f32`・`run_gather_f32`（CU-6 は #4506） | — | — |

- ヘルパーは `CudaFunction`・起動 config を引数で受けない（承認条件 3）。
- 起動前の再検査は等値で行う（承認条件 4）。CU-9 は `validate_and_shape`・`validate_index_domain`・`input.len() == numel_in`・`out.len() == idx.len() == numel_out`・`i32` 上限。CU-7 は rank・`dim`・非 `dim` 軸の `index_shape <= in_shape`（以前は `debug_assert` のみ。`validate_scatter_dims`）、`ScatterDeviceShape` と `(in_shape, index_shape)` の照合、4 バッファの長さ、`i32` 上限。ホスト経路と共有する。
- `numel_index == 0` は `_into` が型付きエラーで拒否し、ホスト経路が従来どおり `input` のコピーを返す（常駐 backward は出力が非空のときだけ起動するため到達しない）。
- `input` と `out` は別バッファ（カーネルの `__restrict__`）。ホスト経路は別確保、常駐 backward は `input` = ゼロ scratch・`out` = dX で満たす。

### 17.2 scratch の保持（承認条件 5(g)）

`CudaPooling` が `PoolDeviceWorkspace`（`Mutex`）を持つ。索引 `i32`・捨て値 `f32`・ゼロ `f32` は grow-only で offset 0 から使い、形状配列（`ScatterDeviceShape`。ホスト値とデバイス配列を対で所有。1 回の H2D）はキー `(N·C, H·W, Hout·Wout)` で保持する。**step の外**で `BackendOps::prepare_max_pool2d_device`（autodiff の常駐チェーンが最初の起動・capture 試行より前に層ごとに呼ぶ。冪等）が準備し、追い出さない（上限 256 件。超えたら準備を型付きエラーで拒否）。backward は準備済みの形状しか使わず、未準備なら転送せず型付きエラー（`InvalidArgument`）で最初の確保・起動より前に拒否する。拡張で外した旧 scratch 領域は退避キューへ入れ、退避の直後に `record_event` で記録した fence が完了したときだけ解放する。fence を記録できないときは `synchronize` に成功したときだけ解放する（失敗なら保持）。起動を積み終えるまでロックを保持し、backward の「索引の書き込み → 読み出し」に他スレッドの書き込みが割り込まない。CUDA Graph capture 中は `CaptureExclusionRejected` で拒否する。autodiff の型は変えていない。

### 17.3 §8 の転送予算（本 PR は CU-7 の最初の利用者）

| 区間 | H2D | D2H | 同期 |
|------|-----|-----|------|
| forward | 0 | 0 | 0 |
| backward | 0（未準備の形状は転送せず型付きエラー） | 0 | 0 |
| 準備（`prepare_max_pool2d_device`。step の外・チェーンの最初の起動より前。新しい形状ごと。2 回目以降は 0） | 形状 1 件につき 1（`3 × rank = 6` 個の `i32` = 24 bytes。pageable のため暗黙の待ちを伴いうる） | 0 | 0 |

比較した代替案: (1) 形状配列のキャッシュ（採用）、(2) 配列を持たず寸法をスカラー引数で渡すカーネル（新しいカーネル・新しい unsafe に当たり未承認のため不採用）。`memset` 系の別値書き込みは cudarc 0.19.8 の safe API が `memset_zeros` だけのため採らない（ゼロ領域は毎回 `memset_zeros`。H2D ではない）。

**Codex 指摘（P1）への対応**: 旧実装は backward の中でキャッシュミスの H2D を行い、形状の異なる Pool 層が複数あると初回 step で層数分の転送が起き、16 件超の形状では追い出しで後続 step にも転送が漏れた。いまは転送を準備段（step の encode より前）へ移し、step 中は転送しない構造（未準備は型付きエラー）にした。追い出しはない。

**所有者の確認事項**: 準備段の H2D は形状ごとに 1 回で、1 つのチェーンに形状の異なる Pool 層が複数あると 1 回の準備段で複数回になる（§12 の H2D ≤ 2 は step 当たりの上限として「step の外」に出したが、準備段の回数まで予算に含めるかは判断していない）。含めるとされた場合は形状配列を 1 本へ束ねる、またはスカラー引数のカーネル（別承認）が解消案になる。本記録は「予算内」とは書かない。

### 17.4 REQ-8 の維持・数値契約

カーネル側の手動境界チェックは不変（カーネルは変更していない）。CPU 部品にあるホストでの索引範囲検査は、デバイスでは D2H が要るため置かない。索引は CU-9 が `[0, H·W)` で書いた値だけで、CU-7 は比較にしか使わない（番地に使わない）ため、外部から索引を注入する境界はなく、不正があっても範囲外アクセスにはならず寄与が落ちるだけである。数値は Tape の `Op::MaxPool2d`（forward 値と VJP の `[N·C, H·W]` 上の `scatter(Add)`）と同じカーネル・同じ index 順を使い、同一デバイスの Tape と bit 一致を目標とする。tolerance・閾値・baseline は変更していない。

### 17.5 検証と未検証

- 参考実行（このマシンの RTX 3060。NVRTC は CUDA 13 の共有ライブラリを `LD_LIBRARY_PATH` で与えた）: `backend-cuda/tests/max_pool2d_device_real_device.rs` の 7 件（乱数・同値/NaN/±inf/-0.0・offset ビュー・形状交互・感度・N=0・不正入力）が同一デバイスの Tape と bit 一致で通った。判定は緩めていない。既存の `pooling`・`gather_scatter` の実機テストも回帰なし。**これはローカルでの参考実行であり「実機検証済み」ではない**（承認条件 9。正式な記録は #4509）。
- GPU なしの単体テスト: 退避キュー、`MaxPoolArgs`、`validate_scatter_dims`、driver 前の拒否（device 不一致・rank・`g` の shape・空窓・poison）。
- 未検証: CUDA の Conv→Pool チェーン全体の同一デバイス比較（Conv2d の CUDA 部品は #4502・#4503。チェーンは #4509・#4510）、GB10 の実測、準備段の H2D の §12 判断（上記）・`prepare_max_pool2d_device` を含む実機テスト（ローカルでは `cargo clippy` までで、CUDA 実機テストは未実行）。
- 再監査（承認条件 2）: 実装担当エージェントによる自己点検のみ。独立した security-auditor の再監査は**未実施**で、PR のレビューで実施する必要がある。

## 18. #4505（LayerNorm。CU-3・CU-4・CU-5 の移設）の実装記録

#4541（Conv2d forward。#4502）が §16 を、#4504 が §17 を使っているため、本節は §18 とした（並列の兄弟 issue が §18 を使う場合は、マージ時に番号を振り直す）。承認（§15）の範囲内の移設だけを行い、N-1〜N-7 の新設はない。

### 18.1 移設したブロック（backend-cuda crate 全体の `unsafe` 出現数。コメント除く。`unsafe {`／`fn`／`impl`／`extern`）

| 項目 | 前 | 後 |
|------|----|----|
| crate 全体（`src`・`tests`・`benches` を含む。`origin/main` `5b1157db4` 基準） | 206 | 206 |
| `layer_norm.rs` | 1 | 1 |
| `norm_backward.rs` | 4 | 4 |
| `gemm.rs` | 28 | 28 |
| `ops.rs` | 0 | 0 |
| `scratch.rs`（新設。safe の確保・event 記録だけ） | — | 0 |

§17.1 の 168 とは数える範囲が違う（本節は tests・benches を含めた全 `*.rs`）。前後を同じ方法で数えた値が同数であることが要点である。

| ブロック | 所属関数 | 到達カーネル | 可視性 |
|----------|----------|--------------|--------|
| CU-3 | `CudaLayerNorm::launch_layer_norm_f32_into`（旧 `run_layer_norm_f32` から移設。ホスト経路も本関数を呼ぶ） | `layer_norm_f32` のみ | `pub(crate)` |
| CU-4 | `CudaNormBackward::launch_layer_norm_bwd_dx_into`（旧 `run_layer_norm_backward_f32` の dx から移設。ホスト経路も本関数を呼ぶ） | `layer_norm_bwd_dx_f32` のみ | `pub(crate)` |
| CU-5 | `CudaNormBackward::launch_layer_norm_bwd_dwdb_into`（同 dwdb から移設。ホスト経路も本関数を呼ぶ） | `layer_norm_bwd_dwdb_f32` のみ | `pub(crate)` |
| （対象外・不変） | `run_rmsnorm_backward_f32` の 2 ブロック | — | — |

- ヘルパーは `CudaFunction`・起動 config を引数で受けない（承認条件 3）。単一 warp 前提の `LAYER_NORM_BLOCK_DIM`・`NORM_BWD_DX_BLOCK_DIM`（32）は各ファイルの定数のまま。
- 起動前の再検査は**等値**で行う（承認条件 4。`ops.rs` の事前検査に頼らない。ホスト経路と共有する）。CU-3: `validate_layer_norm_launch`（`eps`・`x.len() == rows*hidden`・`w.len() == b.len() == hidden`〈ダミーも含む〉・`i32` 上限）と `out.len() == x.len()`。CU-4: `validate_norm_backward_launch` と `dx.len() == rows*hidden`・`mean.len() == rstd.len() == rows`。CU-5: 同検査と `mean`／`rstd` = `rows`・`dw`／`db`（ダミー含む）= `hidden`。`rows == 0 || hidden == 0` は何も起動せず `Ok`。
- `mean`／`rstd`（`f64`）は `CudaArg` を一般化せず、cudarc の `CudaView<f64>`／`CudaViewMut<f64>` のまま渡す（§3 (d)。`pooling.rs` の `CudaViewMut<i32>` と同じ扱い）。
- ホスト経路 `run_layer_norm_backward_f32` は、dγ／dβ（ダミー含む）の `alloc_zeros` を dx の起動より前へ移した（§3 (a)。確保をまとめて先に済ませる並べ替えだけで、値・結果は変わらない）。
- `CudaGemm::launch_transpose_f32_into` を private から `pub(crate)` へ可視性だけ変えた（§5 の再利用。`unsafe` は増えない。#4541 も同じ 1 行を変える）。
- `input` と `out` は別バッファ（`__restrict__`）。ホスト経路は別確保、常駐経路は `ops.rs` が出力を別バッファへ確保または `&mut` で受ける（Rust の借用が別名を許さない）。dγ／dβ は `with_view_mut_pair`（offset の小さい側を先に渡し、`None` は `InvalidArgument`）で重ならない部分ビューを取る。

### 18.2 scratch の保持（承認条件 5(g)）と 5(f)

`CudaLayerNorm` が `LnFwdWorkspace`、`CudaNormBackward` が `LnBwdWorkspace`（いずれも `Mutex`）を持つ。すべて grow-only で offset 0 から使う。

| ワークスペース | 中身 | 用途 |
|----------------|------|------|
| `LnFwdWorkspace` | ゼロダミー `f32`（`hidden`） | `w`／`b` が無い側の読み取り専用引数（カーネルは `has_*` が偽なら書かない。predicated load 対策で `hidden` 要素） |
| `LnBwdWorkspace` | `mean`・`rstd`（`f64`・`rows`）、転置した `g`（`f32`・`rows*hidden`。Transposed のときだけ）、ゼロダミー（`hidden`）、`sink_w`・`sink_b`（`hidden`） | dx が書く統計、転置コピー先、`w` 無しのダミー、dγ／dβ の片側だけが要るときに書かれない側へ渡す 2 本のダミー（同時に `__restrict__` 引数になるため別バッファ） |

- 拡張で外した旧領域は `scratch.rs::FencedRetire` の退避キューへ入れ、退避の直後に `record_event` で記録した fence が完了したときだけ解放する。fence を記録できないときは `synchronize` に成功した場合だけ解放し、同期も失敗なら保持し続ける（`pooling.rs::PoolDeviceWorkspace` と同じ規律。その型には依存しない）。
- ワークスペースのロックは、確保・拡張から全起動を積み終えるまで保持する（転置 → dx → dwdb の間に他スレッドの書き込みが割り込まない。同一ストリームの FIFO が前提）。ストリームは `cached_gemm`・`cached_norm_backward`・`cached_layer_norm` とも `device.stream()` の同一ストリーム（`CudaDevice::stream` の `Arc` の複製）である。
- CUDA Graph capture 中は型付きエラーで拒否する（scratch の拡張・転置を graph へ焼き込まない）。
- 転送予算: forward・backward とも **H2D 0・D2H 0・待ち 0**（scratch は `alloc_zeros` の device 確保だけ。fence の `synchronize` は record_event が失敗した例外経路に限る）。
- **5(f)**: LayerNorm・norm_backward・transpose のカーネルに `float4` はない（§3 (f) の確認どおり。`kernels_layer_norm.rs`・`kernels_norm_backward.rs`・`kernels_transpose.rs`）。offset の 16 バイト整列制約は不要で、`weight`／`bias` の view は任意の offset を受ける（実機テスト `forward_accepts_offset_views_for_weight_and_bias`）。

### 18.3 部品の起動列と順序

backward（`ops.rs::layer_norm_backward_device_core` → `CudaNormBackward::launch_layer_norm_backward`）: (1) 全検査・capture 拒否・転置の可否（`transpose_smem_f32_available`・`transpose_rows_fit_grid_y_limit(hidden)`）・scratch の拡張と fence を**最初の起動より前**に済ませる（§3 (a)。ここで `Err` になっても `grad`・`out` は書かれない）→ (2) `g` が Transposed なら `launch_transpose_f32_into` で格納 `[hidden, rows]` を論理 `[rows, hidden]` へ純粋に転置コピー（演算なし。丸めがないので bit 一致は保たれる）→ (3) CU-4（dx。`mean`／`rstd` を書く）→ (4) dγ／dβ のどちらかが要るときだけ CU-5。`mean`／`rstd` は `lane == 0` が全 `rows` 行を書くためゼロ初期化に頼らない。`Unsupported` になりうる判定はすべて (1) に置いたので、チェーン側が書き込み後の `Unsupported` を poison へ変換する経路には乗らない。

- **CU-5 の上書き契約（§14.3 の確認事項）**: カーネルは `dw[col] =`（上書き）で、`BackendOps::layer_norm_backward_device_tracked` の契約も「上書きする（加算しない）」。両者が一致することを確認した。`grad` の範囲外は変わらず、2 回目の呼び出しでも結果は同じ（実機テスト `backward_matches_tape_bit_exact` が検証）。
- **ゼロ長**: `rows == 0`（`hidden > 0`）では dγ／dβ の範囲を `zero_fill`（`memset`。H2D ではない）で 0 にする（ホスト経路の `vec![0.0; hidden]` と同値）。`hidden == 0` は書く範囲がない。`out` ありの空形状は書き込み前に `Unsupported`（CPU 部品と同じ。確保版へ回る）。いずれも世代・poison を検査してから返す。
- `ops.rs` の検査（rank・`eps`・shape・`checked_mul` と `i32` 上限・device・ハンドル型・offset の `checked_add`・範囲・重なり・`out` の shape）は CPU 部品と同じ順序・同じエラー型にした。

### 18.4 REQ-8 の維持

カーネルソース（`kernels_layer_norm.rs`・`kernels_norm_backward.rs`）は変更していない。`if (row >= rows) return;`・`if (col >= hidden) return;` 等の手動境界検査はそのまま。既存の `kernels_*` の REQ-8 文字列テストは前後で同じ結果。

### 18.5 検証と未検証

- 参考実行（このマシンの RTX 3060・sm_86。NVRTC は CUDA 13 の共有ライブラリを `LD_LIBRARY_PATH`、ヘッダを `CUDA_INCLUDE_PATH` で与えた）:
  - `backend-cuda/tests/layer_norm_device_real_device.rs` の 7 件（forward・backward の同一デバイス Tape との bit 一致〈hidden 1・4・5・8・32・33・70・257、rows 1〜9、affine の有無 4 通り、RowMajor・Transposed、dγ／dβ の逆順配置、NaN・±inf・-0.0・2e20・相殺する巨大値を含む入力〉、`_into` と確保版の一致、weight／bias の非 0 offset view、不正入力で `grad`・`out` が不変、`rows == 0`、形状を変えた繰り返し〈scratch の拡張〉、感度確認）が通った。判定は `to_bits()` の完全一致（NaN はクラス一致）で、tolerance は使っていない。
  - facade のチェーン比較（`train_step_chain_layer_norm_tests_4387::cuda`）: **MSE は LayerNorm の全構成が bit 不一致 0**（`Cmp::BitExact` で固定）。**CE は不一致が出た**（中間 LN で 16〜48/472、最大絶対差 1.19e-7）が、**LayerNorm を含まない対照 MLP の CE でも同様に不一致**（4/408、1.49e-8）で、LayerNorm 起因ではない（#4364 の CE 実測と同じ傾向）。CE の構成だけ REQ-2 統一複合判定（`Cmp::BitOrComposite`。定数は不変）で判定し、全 step で合格した。
  - 既存の LayerNorm・norm_backward の実機テスト（`layer_norm_parity`・`norm_backward_parity`・facade `norm_backend_parity` の `cuda_layer_norm_*`）は移設の前後で回帰なし。
  - **これはローカルでの参考実行であり「実機検証済み」ではない**（承認条件 9。GB10 は未実測。正式な記録は #4509）。tolerance・閾値・baseline は変更していない（承認条件 8）。
- GPU なしの単体テスト: 退避キューの状態機械、既存の `validate_*`、`ops.rs` の検査（CPU 部品の `layer_norm_device_parity` が同じ契約を CPU 側で固定している）。
- 未検証・範囲外: GB10 の実測、`fit_on` の CUDA 解放（#4510）、Graph capture 中の LayerNorm（拒否のまま）、Metal・ROCm の LayerNorm 部品。
- 再監査（承認条件 2）: 実装担当エージェントによる自己点検のみ。独立した security-auditor の再監査は**未実施**で、PR のレビューで実施する必要がある（この記録は「監査済み」を意味しない）。

## 19. #4506（Embedding。CU-6・CU-7）で N-6 の新設が要ると確定した記録と承認の依頼

#4541 が §16 を、#4504 が §17 を、#4505 が §18 を使っているため、本節は §19 とした（並列の兄弟 issue が §19 を使う場合は、マージ時に番号を振り直す）。**§19.1〜§19.4 はコード変更を伴わない確定事項と承認の依頼で、記述時点では N-6 は承認されていなかった（受入基準 1・2 は未達で、#4506 は所有者の承認待ちだった）。その後、2026-11-28 に所有者が (ii-a) を承認し、§19.5 に承認の内容、§19.6 に実装記録、§19.7 に再監査を追記した。**

### 19.1 確定事項（基準コミット `198bf1b12`）

#4506 の実装には、Embedding の ids の前処理（§6 N-6）の新設が要る。§15 条件 1 は N-6 を実装 PR で新設が要ると確定した時点で個別に承認を得るとしており、承認の記録はまだない（#4506・#4501 のコメントと §15 を確認した）。条件 6 は ids の扱いを (ii-a)・(ii-b) に絞る制約であり、N-6 の新設の承認ではない。

| 事実 | 出典 |
|------|------|
| ids は f32 符号化の `DeviceBuffer`（`[m]`）で届く。ホストでの検証は `upload_embedding_ids_checked` だけ | `crates/autodiff/src/optim/device_store/train_chain.rs:3340-3380` |
| `gather_f32`・`scatter_add_f32` の `index` は `int` で、出力（scatter は src）と同じ形 `[m, D]` が要る。`[m]` の ids を stride の工夫で代用できない | `crates/backend-cuda/src/kernels_gather_scatter.rs` |
| デバイス上で f32 を i32 へ変える既存の経路はない。`cast.rs` はホスト入力の `run_f32_to_i32` だけで、移設は CU-1〜CU-9 に入っていない | `crates/backend-cuda/src/cast.rs:168`、§6・§13 |
| §5 の一般化済みヘルパーは、すべて f32 入出力だけ | `crates/backend-cuda/src/*.rs` の `resident`／`_into` |
| §7 の起動列は Embedding を「N-6 → CU-6」「`zero_fill` → N-6 → CU-7」と書いている | §7 |

### 19.2 承認を求める案（いずれも承認済みではない）

| 案 | 内容 | `unsafe` の増減 | 転送予算（step 内） | CPU 契約との差 |
|----|------|-----------------|---------------------|----------------|
| (ii-a) 推奨 | 専用の NVRTC カーネルを 2 本新設する。`embedding_fwd_f32` は ids `[m]` と weight `[V*D]` から out `[m*D]` を作る。`embedding_bwd_f32` は出力要素 (v, d) ごとに j の昇順で f64 に加算し、最後に 1 回だけ f32 へ丸める（`padding_idx` の行は 0.0）。ids はカーネル内で CE と同じ形に復号する（有限・整数・`0 <= id < V`。違反は NaN）。起動は CE と同じく `elementwise` の子モジュールから `launch_three_buffer_resident` に載せる | 新しいブロック 0（crate 全体の数は不変）。ただし `launch_three_buffer_resident` の到達カーネルが 2 本増える（§13 が指摘する「件数が同じでも到達範囲が広がる」に当たる） | H2D 0・D2H 0・待ち 0（寸法はスカラー引数） | 不正な ids を `InvalidArgument` で事前に止められず NaN を書く（CE の前例と同じ）。部品契約の「書き込み前に `InvalidArgument`」とは非対称 |
| (ii-b) | `cast.rs` の起動ブロックをデバイス入力へ移設し、ids の出所が `upload_embedding_ids` だけであることをバックエンドの入口で担保する。`[m]` を `[m, D]` へ広げる処理も要る | `cast.rs` の移設 1 件（承認範囲外）。出所の担保は `DeviceBufferView` に出所の印がないため tensor-core の契約変更が要る見込み（別承認） | 展開用の index・形状配列を step の外で準備しないと H2D が増える | 出所の担保が崩れると不正な ids が有効な行に化ける（条件 6 の趣旨に反する） |
| 不採用 | (i) 検査カーネル＋失敗フラグ、(iii) D2H での読み戻し | — | D2H・待ちが予算を超える | — |

### 19.3 性能の注意

backward は O(V·D·m) で、CU-7 と同じくディスプレイをつないだ RTX 3060 では TDR の可能性がある（推測）。測定は実装 PR で行い、参考実行として記録する（承認条件 9）。

### 19.4 所有者に判断してほしい事項

- (ii-a) と (ii-b) のどちらを採るか
- (ii-a) の場合、`launch_three_buffer_resident` の到達範囲を広げてよいか。子モジュールにするか、可視性を変えるか
- 不正な ids を NaN で表すことによる CPU 契約との差を受け入れるか（出所制約を併用するか）
- (ii-b) の場合、tensor-core の契約変更を承認するか

承認の記録が出るまで、#4506 の実装には着手しない（受入基準 3）。承認後は (ii-a) の手順（カーネル 2 本・計画型・ops.rs の結線・実機テスト）で実装する。

### 19.5 所有者の承認（2026-11-28）

出典: <https://github.com/Fandhe-AI/fandhe-ai/issues/4506#issuecomment-7237563630>。§19.4 の判断事項に答えたもので、要点は次のとおり。承認の範囲はこれを超えない。

1. (ii-a) を採る。専用の NVRTC カーネル `embedding_fwd_f32`・`embedding_bwd_f32` を 2 本新設する。ids はカーネル内で CE と同じ形に復号し（有限・整数・`0 <= id < V`）、違反は NaN にする。backward は j（ids の行）の昇順に f64 で加算し、最後に 1 回だけ f32 へ丸める。
2. 起動経路は `elementwise` の子モジュールから `launch_three_buffer_resident` に載せる。到達カーネルが 2 本増えることは認められている。新しい `unsafe` ブロックは 0 で、可視性は変えない。
3. 不正な ids を事前に `InvalidArgument` で止めず NaN で表す。CE の前例と同じこの CPU 契約との差は受け入れ済み。
4. (ii-b) と tensor-core の契約変更は採らない。
5. 実装 PR の義務は 3 つ: §15 の承認条件 1〜9 を維持する・security-auditor の再監査を受けて結果を §19 に追記する・実機テストは `#[ignore]` で分ける。

### 19.6 実装記録（#4506）

**カーネルの契約と CPU・Tape との対応**

| 項目 | CUDA（`kernels_embedding.rs`） | CPU 部品・Tape との関係 |
|------|------|------|
| 復号 | `emb_decode_id`: `!(f >= 0 && f < 2^31)`・`floorf(f) != f` で -1、`int t = (int)f; t < V ? t : -1`（整数比較。`(float)V` と比べない） | CE の `ce_decode_target` と同形。CPU は `decode_embedding_ids` で `InvalidArgument` |
| forward | 1 スレッド 1 出力要素。`out[i,d] = weight[t*D + d]`（純コピー。NaN payload・`-0.0`・inf も保存） | `Var::embedding` の gather と bit 一致（実機で確認） |
| backward | 1 スレッド 1 grad 要素。f64 の `acc` へ j 昇順に `__dadd_rn`、最後に `__double2float_rn` を 1 回。`padding_idx` の行は `+0.0` | Tape の CUDA `scatter_add_f32`＋`with_row_zeroed`・CPU `embedding_backward_device_core` と同順（bit 一致） |
| 不正 id（forward） | 該当行 `out[i, :]` の全要素を NaN | CPU は書き込み前に `InvalidArgument`（承認済みの差） |
| 不正 id（backward） | ids に 1 つでも不正値があれば grad の範囲 `[V, D]` 全体を NaN（`padding_idx` の行も） | 同上。CUDA には status がないため、不正 id を「どの行にも一致しない」扱いにすると勾配が黙って欠ける（A08）。値で観測させる |
| 禁止事項 | `atomicAdd`・`float4`・`cp.async`・`#include`・`__trap()`・`fmaf` を使わない（ソースの棚卸しテストで固定） | — |

**空形状と host で決まるケース**（起動プリミティブは長さ 0 を拒むため、起動前に処理する。poison・世代の検査は経由する）

| ケース | CPU 部品 | CUDA |
|------|------|------|
| forward 確保版で `m*D == 0` | 空の `[m, D]` を返す（ids は検査する） | 空の `[m, D]` を確保して返す。起動しない。`m > 0 && D == 0` では ids を検査できない（書く要素がない）。**差として記録する** |
| forward `_into` で `m*D == 0` | `Unsupported` | 書き込み前に `Unsupported` |
| forward で `V == 0 && m > 0` | ids の検査で `InvalidArgument` | host で `InvalidArgument`（D によらない） |
| backward で `m == 0`・`V*D > 0` | 範囲を 0 で上書き | 範囲を `zero_fill`（memset。H2D ではない） |
| backward で `V*D == 0` | 書く要素なし | Ok（書かない） |
| backward で `V == 0 && m > 0` | `InvalidArgument` | host で `InvalidArgument` |
| backward で `m > 0 && D == 0 && V > 0` | ids を検査し、書く要素はない | Ok（ids は検査できない）。**差として記録する** |

**`unsafe` と起動経路（条件 7 の一覧）**

| 項目 | 前 | 後 |
|------|----|----|
| `crates/backend-cuda` 全体（§18.1・§24.1 と同じ数え方） | 206 | 206 |
| `elementwise.rs` | 7 | 7 |
| 新設ファイル（`kernels_embedding.rs`・`elementwise/embedding.rs`） | — | 0・0 |

- 差分に `unsafe` を含むコード行はない（コメントと doc のみ）。
- `launch_three_buffer_resident` は private のまま。呼び出し元（子モジュール）は `cross_entropy`・`embedding`・`softmax_vjp`。可視性は変えていない。到達カーネルは `embedding_fwd_f32`・`embedding_bwd_f32` の 2 本増えた。SAFETY コメントに Embedding の項（plan から `lens`・`ints` を作ること・読み書きの範囲が `lens` に収まること・起動構成）を足した。
- 条件 5(f)（整列拒否）: カーネルは `float4`・`cp.async` を使わないため対象外。条件 5(g)（scratch）: 形状配列も i32・f64 の scratch も持たないため該当なし。
- REQ-8: `idx` の上限・`i < m`・`id < V` の手動境界チェックを残した。添字は `long long`。host 側は `checked_mul`・`checked_add`・`i32::MAX` 以下・view の範囲（`ln_view_storage`）・`padding_idx < V` を書き込み・起動より前に型付きエラーで検査する。
- §8 転送予算: H2D 0・D2H 0・待ち 0（寸法はスカラー引数）。
- 計算量: backward は O(V·D·m)。実行時間は参考値で、性能ゲートではない。

**検証と未検証**

- 検証済み（GPU 不要）: `cargo fmt --all --check`、`cargo clippy -p fandhe-ai-backend-cuda -p fandhe-ai-tensor-core -p fandhe-ai --all-targets --all-features -- -D warnings`、`cargo clippy -p fandhe-ai-backend-cuda --all-targets -- -D warnings`（feature 無効）、`cargo test -p fandhe-ai-backend-cuda --lib embedding`（plan・ソースの棚卸し・ホスト逐語モデルと CPU 部品の bit 比較・driver 前の拒否）、`cargo test -p fandhe-ai --lib train_step_chain_embedding_tests_4388`（CPU の既存テスト不変）。
- 参考実行（RTX 3060・sm_86・driver 595.91.07。toolkit 非搭載のため CUDA 13.0 の NVRTC と include を一時的に展開して `LD_LIBRARY_PATH`・`CUDA_INCLUDE_PATH` で渡した。コードは変えていない）: `tests/embedding_device_real_device.rs` の `#[ignore]` 7 件が全 pass（Tape と bit 一致・offset 付き view・不正 id の NaN・拒否で書かない・空形状・1 要素の感度）。facade の `cuda` モジュールの 5 件が全 pass（MSE は全構成 bit 不一致 0。CE は対照 MLP と同様に bit 不一致が出るため `BitOrComposite`、最大差 3.6e-7）。
- **GB10 での実機検証は未実施**（#4509 の範囲。上の参考実行を「実機検証済み」と書かない。承認条件 9）。`fit_on` の E1 は閉じたまま（#4510）。

### 19.7 security-auditor の再監査（承認条件 2）

**独立再監査（security-auditor。2026-11-29・対象 head `bf84d5b99`）**

- 方法: 静的な突合（`git diff 81825425a...bf84d5b99`）。実機テストは main が別に回した（下記）。判定: **マージ可（P0・P1 なし）**。§19.5 の承認条件（(ii-a) の専用カーネル 2 本・新しい `unsafe` 0・可視性不変）を満たす。本項が §15 条件 2 の独立再監査に当たる。
- `unsafe`: backend-cuda 全体で 206 → 206（§18.1 と同じ数え方。コメント行を除く）。差分の追加行に `unsafe` を含むコード行はなく（コメントと doc のみ）、新設の 2 ファイルは 0。
- 起動形: `launch_three_buffer_resident` は private のまま。呼び出し元は `elementwise.rs` 本体と子モジュール 3 つ（`cross_entropy`・`embedding`・`softmax_vjp`）の計 6 か所。到達カーネルは `embedding_fwd_f32`・`embedding_bwd_f32` の 2 本増（承認済み）。SAFETY の前提（plan の `revalidate`、plan から作る `lens`・`ints`）は新しい呼び出し元でも成り立つ。
- REQ-8: カーネルの手動チェック（`idx`・`i < m`・整数比較の `t < V`）と `long long` の添字を維持。host は checked 演算・`i32::MAX` 以下・grad 範囲・`padding_idx < V` を起動前に検査し、`as u32` の切り詰めは起きない。
- 別名と A08: 書き込み先は `&mut` で、読み取り側の view と重ならない。不正 id は forward で該当行、backward で範囲全体（padding 行も）を NaN にし、勾配が黙って欠ける経路はない。
- 数値・OWASP: f64 アキュムレータ・j 昇順・f32 への丸め 1 回で、`atomicAdd` 等は使わない。本番経路に `unwrap`・`expect`・panic はなく、依存・公開面・可視性の変更もない（`tensor-core` の変更は doc コメントのみ）。
- **実機（RTX 3060・sm_86・driver 595.91.07、main が実行）**: `tests/embedding_device_real_device.rs` の `#[ignore]` 7 件、facade の `train_step_chain_embedding_tests_4388` の CUDA 5 件が全 pass。退行確認の `mha_forward_device_real_device` 7 件・`softmax_vjp` の実機 5 件も全 pass。toolkit 非搭載のため NVIDIA 公式の CUDA 13.0.88 の NVRTC と include を一時的に展開して `LD_LIBRARY_PATH`・`CUDA_INCLUDE_PATH` で渡した（コードは変えていない）。GB10 は #4509 の範囲。
- 下の自己記入（2026-11-28）の訂正: 対象コミットは `c71a3f541` ではなく `bf84d5b99`。呼び出し元に `elementwise.rs` 本体を加える。それ以外の記述はコードと一致した。

**実装側の自己記入（2026-11-28。履歴として残す）**

- 日付: 2026-11-28。対象コミット: `c71a3f541`（PR #4586 の head）。方法: 静的な突合（`git diff origin/main...c71a3f541`）。実機・NVRTC での確認はしていない。
- **監査の実施者に関する限定**: 実装セッションとは別のコンテキストで、レビュー指摘（Codex P1）への対応として fix エージェントが security-auditor の観点で実施した。この環境にも監査用 subagent を起動する手段がなく、専用の security-auditor エージェントによる実施ではない。所有者が専用 security-auditor による再実施を求める場合は、本節の確認項目をそのまま引き継げる。
- 判定: マージ可（P0・P1 なし、P2 1 件）。承認条件（§19.5: (ii-a) の専用カーネル 2 本・新しい `unsafe` 0・可視性不変）を満たす。
- `unsafe`: 差分の追加行に `unsafe` を含むコード行はなく（コメントと doc のみ）、新設の `kernels_embedding.rs`・`elementwise/embedding.rs` は 0。crate 全体 206 → 206。
- 起動形: `launch_three_buffer_resident` は private のまま。呼び出し元は `cross_entropy`・`embedding`・`softmax_vjp` で、到達カーネルは `embedding_fwd_f32`・`embedding_bwd_f32` の 2 本増（承認済み）。SAFETY コメントの前提は、plan（非公開フィールド・起動前に `revalidate`）から作る `lens`・`ints` と対応している（forward は `lens = [m, V*D, m*D]`、backward は `[m, m*D, V*D]`）。
- 境界検査（REQ-8）: カーネルは `idx >= m*D`（forward）・`idx >= V*D`（backward）で戻り、`i < m`・`t < V`（整数比較。`(float)V` と比べない）の手動チェックと `long long` の添字を維持している。host は `checked_mul`・`checked_add`、`m`・`m*D`・`V*D` が `i32::MAX` 以下であること、grad の範囲 `offset + V*D <= grad_numel`、`padding_idx < V` を起動・書き込みより前に検査する。積が `i32::MAX` 以下に制限されるため、`grid_dim` の `as u32` で切り詰めは起きない。
- 別名: backward の `grad` は `&mut DeviceBuffer` の部分ビューで、`g`・`ids` は共有借用のため、同一バッファとの重なりは借用規則で排除される。forward の `out` も同様。
- 不正 id の NaN 契約: forward は該当行を NaN、backward は ids に不正値が 1 つでもあれば範囲全体（`padding_idx` の行を含む）を NaN にする。勾配が黙って欠ける経路はない（A08）。承認済みの CPU 契約との差。
- 数値: backward は f64 アキュムレータへ j 昇順に `__dadd_rn`、最後に `__double2float_rn` を 1 回。`atomicAdd`・`float4`・`cp.async`・`#include`・`__trap`・`fmaf` は使わない（ソース棚卸しテストで固定）。
- OWASP: 本番経路に `unwrap`・`expect`・panic はない。入力検証は型付きエラー。依存・公開面・可視性の変更はない。
- P2-1: 空形状で `m > 0 && D == 0` のとき ids を検査できない（書く要素がない）。§19.6 に差として記録済みで、対処不要。
- 未検証: GB10 の実機検証は #4509 の範囲。RTX 3060 の参考実行は §19.6 のとおりで、本節の静的監査はそれを代替しない。

## 20. #4507（MultiheadAttention forward。CU-8 の移設）の実装記録

#4541 が §16 を、#4504 が §17 を、#4505 が §18 を、#4506 の承認依頼が §19 を使っているため、本節は §20 とした（並列の兄弟 issue が §20 を使う場合は、マージ時に番号を振り直す）。承認（§15）の範囲内の移設（CU-8）だけを行い、N-1〜N-7 の新設はない（N-1・N-4・N-5 と、N-3〈`[E]` bias〉・mask の結論は 20.4）。`unsafe` ブロックは増えていない。

### 20.1 移設したブロック（backend-cuda crate 全体の `unsafe` 出現数。コメント除く。`unsafe {`／`fn`／`impl`／`extern`）

| 項目 | 前 | 後 |
|------|----|----|
| crate 全体（`src`・`tests`・`benches` を含む。`origin/main` `cb1a6a5cb`〈前〉・`f91fb660e`〈後〉基準。§18.1 と同じ数え方） | 206 | 206 |
| `softmax.rs` | 1 | 1 |
| `gemm.rs` | 28 | 28 |
| `memory.rs` | 3 | 3 |
| `ops.rs`・`scratch.rs` | 0 | 0 |
| `mha.rs`（新設。起動は既存の承認済みヘルパーだけ） | — | 0 |
| `autodiff`／`facade`／`tensor-core` | 4／28／1 | 4／28／1 |

§18.1 は基準を `5b1157db4`（206）としている。`cb1a6a5cb`・`f91fb660e` を §16.5 と同じ方法で数え直すといずれも 206 で、本節の旧記載「205」は誤りだった（§16.5 の「旧記載の 29 は誤り」と同じ訂正。事後監査 §22.2 の 206 とも整合する。#4563 で訂正）。前後を同じ方法で数えて同数であることが要点である。

| ブロック | 所属関数 | 到達カーネル | 可視性 |
|----------|----------|--------------|--------|
| CU-8 | `CudaSoftmax::launch_row_kernel_f32_into`（旧 `run_row_kernel_f32_raw` の起動ブロックから移設。ホスト経路 `run_softmax_f32_raw`・`run_log_softmax_f32` も本関数を呼ぶ） | `softmax_f32_onepass`／`softmax_f32_twopass`／`log_softmax_f32_onepass`／`log_softmax_f32_twopass`（旧ブロックと同じ 4 本。`RowKernel` の enum で選ぶ） | `pub(crate)` |

- ヘルパーは `CudaFunction`・起動 config を引数で受けない（承認条件 3）。カーネルは内部 enum `RowKernel::{Softmax, LogSoftmax}` で選ぶ。ブロックを 2 つに分けると `unsafe` が 1 件増えるため、1 つのブロックのまま 4 本を enum で切り替える。
- 起動前の再検査は**等値**で行う（承認条件 4。ホスト経路と共有する）: `validate_softmax_launch`（`rows*cols == x.len()`・`i32` 上限）に加え `out.len() == x.len()`。`rows == 0 || cols == 0` は何も起動せず `Ok`。
- **5(f)**: 先頭 offset を `(x, x_offset)`・`(out, out_offset)` として引数で受け、`cols % 4 == 0` かつどちらかの offset が 4 の倍数でなければ `CudaError::UnsupportedLaunchLayout`（`BackendError::Unsupported` へ写像）で拒否する。staging はしない。`cols % 4 != 0` の経路は offset を問わない。`CudaError` に variant を 1 つ足した（`#[non_exhaustive]` のため呼び出し側の網羅 match は壊れない）。MHA は常に offset 0 のワークスペースを渡すので、この拒否には当たらない（当たる構成が出た場合は実装を止めて所有者へ戻す前提）。
- 経路選択（`softmax_route`）・persistent grid 導出・SMEM バイト数・引数の並びは旧コードのまま。`with_driver_call`（capture 排他参加）は呼び出し元（ホスト経路・`ops.rs`）が包む。
- `CudaGemm::launch_tiled_f32_batched_into`（新設。`unsafe` なし）: `run_tiled_f32_batched` のバッチループ本体を切り出した。バッチごとに `launch_tiled_f32_resident(a_offset = i*m*k)` を呼ぶだけで、ホスト版と同じカーネル選択・同じ累積順序になる（`k == 0` は呼び出し元が分岐する）。ホスト版は同関数を呼び、失敗時にも同期してから drop する規律を保つ。
- `CudaArg::sub_view`・`CudaArgMut::sub_view_mut`（新設。範囲外は型付きエラー。`unsafe` なし）。`CudaGemm::check_transpose_entry`（転置カーネルの有無の事前確認）、`FencedRetire::retire_f32`（スケール定数の置き換えで外した領域の退避）は safe の補助。

### 20.2 scratch の保持（承認条件 5(g)）

`mha.rs::CudaMha`（`context_cache::cached_mha`。device ごとに 1 つ）が `MhaWorkspace`（`Mutex`）を持つ。autodiff の型（`train_chain_hold` 等）は変えていない。

| 領域（`f32`） | 長さ | 用途 |
|----------------|------|------|
| `qp`・`kp`・`vp` | `B*L*E` | q・k・v 射影 |
| `qs` | `B*L*E` | `qp` × `1/sqrt(Dh)` |
| `t` | `B*L*E` | 転置の一時領域（head 分割・結合で再利用。同一ストリームの FIFO で順序が保たれる） |
| `qh`・`kt`・`vh` | `B*L*E` | `[B,H,L,Dh]` の q・v、`k^T`（`[B,H,Dh,L]`） |
| `scores`・`weights` | `B*H*L*L` | softmax の入力と出力（`__restrict__` のため別領域） |
| `attn`・`merged` | `B*L*E` | `weights @ v`、head 結合後 |
| スケール定数（`scale` のビット列 → 全要素が `scale` の領域） | 準備した最大の `B*L*E` | `qp` に掛ける定数（20.4） |

- すべて grow-only で offset 0 から使い、利用側は必要な長さの先頭ビューだけを渡す（等値検査が通るように）。拡張で外した旧領域は `scratch.rs::FencedRetire` の退避キューへ入れ、fence が完了したときだけ解放する。fence を記録できないときは `synchronize` に成功した場合だけ解放し、同期も失敗なら保持し続ける。
- ロックは確保・拡張から全起動を積み終えるまで保持する。**同期しない**（同期点は呼び出し元の `download`）。
- CUDA Graph capture 中・TF32 系精度モード（`Tf32`／`Tf32x3`）は、出力の確保より前に `Unsupported` で拒否する（黙って別精度・別経路で計算しない）。

### 20.3 部品の起動列と順序（Tape との対応）

`ops.rs::multihead_attention_forward_device_core` → `mha.rs::CudaMha::launch_forward`。同じ `CudaBackendOps` の Tape（`MultiheadAttentionVars::forward`）が呼ぶ演算と 1 対 1 に合わせる。

| 段 | Tape（CUDA・Fp32Strict） | 本実装 | 新しい `unsafe` |
|----|---------------------------|--------|-----------------|
| ① q・k・v 射影 | `matmul` → bias の `add` | `launch_tiled_bias_act_f32_resident`（bias は epilogue） | なし |
| ② スケール | `Var::mul`（スカラー） | `launch_binary_resident(Mul)` と定数バッファ（分割の前の `qp` に掛ける） | なし |
| ③ head 分割・`k^T` | `reshape`→`permute`→`contiguous` | `launch_transpose_f32_into` の合成（転置 2 段）。`k^T` はバッチごとに 1 回の転置 | なし |
| ④ scores | `gemm_batched`（`run_tiled_f32_batched`） | `launch_tiled_f32_batched_into`（m=L・n=L・k=Dh） | なし |
| ⑤ softmax | `run_softmax_f32`（`scale = log2(e)`） | CU-8（同じ `scale`・同じカーネル） | 移設（数は不変） |
| ⑥ attn | `gemm_batched` | `launch_tiled_f32_batched_into`（m=L・n=Dh・k=L） | なし |
| ⑦ head 結合 | `permute`→`contiguous`→`reshape` | 転置の合成 | なし |
| ⑧ out 射影 | ①と同じ | ①と同じ（出力は呼び出し元の `out`。ここで初めて書く） | なし |

- 転置の合成はすべて丸めのないコピーで、Tape の `contiguous` と同じ値になる。
- **bit 一致の前提（未確認の事項として明記）**: ① 射影を Tape の「`matmul` → `add`」ではなく epilogue で行う点は、段階 1 の Linear・#4541 §16.2 と同じ前提（Classic と Pipeline のカーネル選択、epilogue の `v += bias` が単一の IEEE 加算であること）に依る。今回の参考実行（20.5）では全ケースで bit 一致したが、正式な確認は #4509 が担う。
- 検査の順序・エラー型は CPU 部品（`backend-cpu::ops_train_chain_mha::check_and_load`）と同じ: device・ハンドル型 → rank 3 → head 数 → bias の all-or-none → 要素数の積（`checked_mul`。`B*H*L*L` を含む）→ 各射影の device・shape → 空形状（世代・poison を検査してから `Unsupported`）。そのあとに `i32` 上限・TF32 系精度モード・転置の grid.y 上限・転置カーネルの有無・スケール定数の準備済みかを、**出力の確保・最初の起動より前**に検査する（チェーン側は書き込み後の `Unsupported` を poison へ変換するため）。

### 20.4 N-1・N-3・N-4・N-5 と mask の結論と §8 転送予算

| 候補 | 結論 |
|------|------|
| N-1（permute コピー） | 新設しない。`launch_transpose_f32_into` の合成で head 分割・結合を行う（起動数は多い。性能は対象外） |
| N-3（`[E]` bias の加算。§6 の定義） | q・k・v 射影と ⑧ out 射影の GEMM epilogue（`launch_tiled_bias_act_f32_resident`）で吸収した。新設なし |
| mask・causal（N 番号なし） | マスクなし・非 causal のみ。新設なし。scale は N-5 の行で扱う（#4563 で、旧記載の「N-3（mask／scale）」が §6 の N-3 と名前が衝突していたのを訂正） |
| N-4（`k^T`） | 新設しない。バッチごとの転置で作る |
| N-5（スカラー乗算） | **新しい `unsafe` なしで実装した**（案 A）。スケール定数バッファを step の外で用意する |

案 A の内訳: `BackendOps::prepare_multihead_attention_device(input_shape, num_heads)`（tensor-core の内部 trait の非破壊拡張。既定は `Ok(())`）を新設し、CUDA は `1/sqrt(Dh)` で埋めた `B*L*E` 要素のバッファを 1 回だけ H2D して保持する（冪等。足りないときだけ拡張）。autodiff の 3 か所（`mha_eval.rs`・`dense_seq_eval.rs`・`mha_train.rs`）が、最初の確保・起動より前に層ごとに呼ぶ。未準備のまま forward が呼ばれたときは、step 中に転送せず、最初の確保・起動より前に `InvalidArgument` で拒否する（実機テスト `rejects_unprepared_scale_without_changing_anything`）。

- **所有者に確認してほしい事項**: 準備段の H2D（MHA 層・形状ごとに 1 回、pageable のため暗黙の待ちを伴いうる）が §12 の転送予算「待ち ≤ 1」に入るかは、#4504 の MaxPool（§17.3）と同じく確認していない。「予算内」とは書かない。step 内の H2D・D2H・待ちは 0（scratch は `alloc_zeros` の device 確保だけ。fence の `synchronize` は record_event が失敗した例外経路に限る）。
- 停止案 B（スカラー引数のカーネルの新設）には当たらなかったため、コードを止めていない。

### 20.5 REQ-8・検証と未検証

- カーネルソース（`kernels_softmax.rs`・`kernels_transpose.rs` ほか）は変更していない。手動境界検査（`if (base+3 < cols)`・グリッドストライド `row < rows`）はそのまま。
- 参考実行（このマシンの RTX 3060・sm_86。NVRTC は CUDA 13 の共有ライブラリを `LD_LIBRARY_PATH`、ヘッダを `CUDA_INCLUDE_PATH` で与えた）:
  - `backend-cuda/tests/mha_forward_device_real_device.rs` の 7 件が通った: 同一デバイスの Tape（`MultiheadAttentionVars::forward`）との bit 一致（(B,L,E,H) = (2,5,8,2)・(1,1,4,1)・(3,7,12,3)・(2,4,6,6)〈Dh=1〉・(2,9,16,1)・(4,16,32,4)・(2,5,10,2)・(1,6,9,3)、bias あり・なし）、重み・bias の連結バッファ内 offset が 4 の倍数でないビュー、NaN・±inf・-0.0・非正規化数・大きな値、形状を変えた繰り返し（ワークスペースの拡張・短いバッチ）、重みを 1 要素変えると不一致になる感度確認、未準備の拒否と準備後の成功・冪等、不正入力の型付き拒否。判定は `to_bits()` の完全一致（NaN はクラス一致）で、tolerance は使っていない。
  - 既存の softmax・log_softmax・`gemm_batched` の実機テスト（`softmax_parity`・`log_softmax_parity`・`gemm_batched_parity`・`log_softmax_backward_parity`）は移設の前後で回帰なし。
  - **これはローカルでの参考実行であり「実機検証済み」ではない**（承認条件 9。GB10 は未実測。正式な記録は #4509）。tolerance・閾値・baseline は変更していない（承認条件 8）。
- GPU なしの単体テスト: `MhaDims` の検査（head 数・空形状・overflow・`i32` 上限・転置の grid.y 上限）、`validate_row_kernel_alignment`（5(f)）、`ops.rs` の拒否テスト（device 不一致・別型ハンドル・rank・head 数・bias の混在・weight の shape・`prepare` の rank／head 数・空形状での poison 検査）、tensor-core の既定実装テスト、autodiff の mock テスト（準備が最初の forward より前に層ごとに呼ばれる）。
- 既知のリスク: autodiff 内部の `train_step_device_chain_nodes_with_loss` を直接呼ぶと、MHA → Linear の混在列で「Linear の勾配を書いたあとに MHA backward が `Unsupported`（#4508 まで）」になり、`KernelLaunchFailed`・poison へ変換される（#4541 の Conv2d forward と同じ状態）。公開経路は `fit_on` の E1（`DeviceFitCaps.multihead_attention = false`）と `layer_is_resident_unsupported` が MHA を拒否するため到達しない。どちらも変えていない。
- 未検証・範囲外: GB10 の実測、MHA backward（#4508。softmax の VJP の新設 N-2 は #4508 で承認を受ける）、`fit_on` の CUDA 解放（#4510）、Graph capture 中の MHA（拒否のまま）、Metal・ROCm の MHA 部品、転置の起動数を減らす最適化（permute カーネルの新設には別承認が要る）、中間値の保存（`_with_saved`）。
- 再監査（承認条件 2）: 実装担当エージェントによる自己点検のみ。独立した security-auditor の再監査は**未実施**で、PR のレビューで実施する必要がある（この記録は「監査済み」を意味しない）。

## 21. #4508（MultiheadAttention backward）で N-2 の新設が要ると確定した記録と承認の依頼

#4541 が §16 を、#4504 が §17 を、#4505 が §18 を、#4506 が §19 を、#4507 が §20 を使っているため、本節は §21 とした（並列の兄弟 issue が §21 を使う場合は、マージ時に番号を振り直す）。**この節はコード変更を伴わない。unsafe の増減はなく、N-2 は承認されていない。** 受入基準 1〜4 は未達で、#4508 は所有者の承認待ちのまま開いている。

（追記 2026-11-28）上の「N-2 は承認されていない」「コード変更を伴わない」は §21.1〜21.6 を書いた時点の記述である。その後の承認の記録は §21.7、#4578 の実装記録は §21.8 に書く（過去の記述の本文は書き換えない）。

### 21.1 確定事項（基準コミット `f91fb660e`）

MHA backward の実装には、softmax の VJP（§6 N-2）の新設が要る。§15 条件 1 は N-1〜N-7 を「実装 PR で新設が要ると確定した時点で個別に承認を得る」としており、N-2 の承認の記録はまだない（#4508・#4501 のコメント、§15 を確認した。#4507 の §20 も「N-2 は #4508 で承認を受ける」と書くのみ）。

| 事実 | 出典 |
|------|------|
| CUDA の Tape は softmax の VJP をホストで計算する（`Op::Softmax` → `softmax_vjp_along` → `softmax_vjp_rows`） | `crates/autodiff/src/grad.rs:386`・`:7118` |
| `softmax_vjp_rows` の数値契約: 行ごとに `term = g[idx] * y[idx]` を **f32 で丸めて**から `dot_acc: f64` へ軸の昇順に逐次加算し、`(y as f64) * (g as f64 - dot_acc)` を f64 で計算して 1 回だけ f32 へ丸める | `crates/tensor-core/src/attention_grad_ref.rs:25-` |
| 既存の CUDA `log_softmax_backward` は式が違い（`dx = g − exp(y)·Σg`。要素積がなく `expf` を使う）、起動もホスト入力専用で CU-1〜CU-9 にも入っていない。再利用も移設も承認範囲の外 | `crates/backend-cuda/src/kernels_log_softmax_backward.rs`、`log_softmax_backward.rs` |
| 既存の起動の合成（`launch_binary_resident(Mul)` と f64 の軸縮約）では dot が f32 に丸められ、第 2 段を f64 で保つ起動もないため bit 一致しない | `elementwise.rs:615`、`reduce.rs` |
| 起動ヘルパーはカーネルと起動 config を引数で受けない（承認条件 3）ため、汎用の起動へカーネルを差し替える形も取れない | §15 |
| `launch_three_buffer_resident`（private。`(a, b, out, ints.., floats..)`）は子モジュールに置けば新しい unsafe ブロックなしで 3 本バッファのカーネルを起動できるが、到達範囲が広がる | `elementwise.rs:853` |

§6 N-2 の「未確認」欄は次のとおり確定する（§6 の表自体は書き換えない）。前半は f32 の積、後半は f64 で 1 回だけ丸める。§6 の「`(y as f64)*(g as f64 - dot)`」は前半の f32 積を落とした理解だった。

### 21.2 新設するカーネルの契約（案。承認対象）

- 名前は `softmax_vjp_f32` などとする。入力 `y`・`g`、出力 `dx`。`rows`・`cols` をスカラー引数で受ける（MHA は `[B,H,L,L]` で `cols = L`）。
- **1 行を 1 スレッドが逐次に処理する**（butterfly 縮約は使わない）。積は `__fmul_rn(g, y)` で f32 に丸めて FMA への縮約を防ぎ、`double` へ広げて昇順に加算する。出力は `(float)((double)y * ((double)g - acc))`。inf・NaN の伝播はホストと同じ式の結果に任せる。
- REQ-8: `row < rows` のグリッドストライドまたは早期 return、行の起点は `long long`。ホスト側で `rows*cols == len`・`i32::MAX` 以下・`out.len() == y.len() == g.len()` を等値で検査し、`rows == 0 || cols == 0` は起動しない（条件 4）。
- `float4` は使わずスカラーのロードだけにする（§3 (f) に当たらない）。3 本のバッファは `__restrict__` で別領域を渡す（§3 (e)）。

### 21.3 承認を求める起動形（いずれも承認済みではない。選ぶのは所有者）

| 案 | 内容 | unsafe の増減 | 論点 |
|----|------|---------------|------|
| (A) | `elementwise` の子モジュールにカーネルを置き、`launch_three_buffer_resident`（`ints = [rows, cols]`）で起動する | 新しいブロック 0。到達カーネルが 1 本増える | §13 の「件数が同じでも到達範囲が広がる」に当たる。§19 (ii-a) と同じ判断事項 |
| (B) | 専用モジュール（例 `softmax_vjp.rs`）に専用の起動ブロックを 1 つ新設する | +1 | 到達範囲はこのカーネルだけに閉じる |
| 不採用 | D2H でホストの `softmax_vjp_rows` を呼ぶ | — | §8・§12 の転送予算（D2H ≤ 1・待ち ≤ 1）を超える |

### 21.4 backward の残りの起動列（見込み。静的な読みであり、実装 PR が bit 一致で確かめる）

| 段 | 見込み | 要確認 |
|----|--------|--------|
| forward の中間値の再計算 | #4507 の `launch_forward` と同じ列。ワークスペースを拡張し同じロックの中で積む | — |
| dA・dW（射影 4 本） | `launch_gemm_dw_device`・`launch_gemm_dinput_device`（§5） | CUDA の Tape の `gemm_fp32_strict` が選ぶカーネルと一致するか |
| bias 勾配 | `launch_bias_reduce`（N-7。private のため可視性変更を明記）または `launch_sum_axis_generic_into` | `bias_grad_rows_f64` との bit 一致。`B*L == 1` の直接コピー（`-0.0` を保つ） |
| batched GEMM 4 本 | `launch_tiled_f32_batched_into` | 末尾 2 軸の転置（N-4）の扱い。`gemm_batched_fp32_strict` とカーネル選択が同じか |
| scale の `mul` | `launch_binary_resident(Mul)` と準備済みスケール定数（#4507 の案 A） | — |
| `dx = ((dv + dk) + dq)` | `launch_binary_resident(Add)` を 2 回 | — |
| head の結合・分割の逆 | 転置の合成（N-1・N-4） | — |

再利用のどれかで bit 一致しないと分かった場合は、その時点で新設候補（N-4・N-7）へ移し、改めて承認を受ける。CPU 部品の順序は `crates/backend-cpu/src/ops_train_chain_mha.rs:381-`（8 本の勾配は全部計算してから書く all-or-nothing）。

### 21.5 転送予算とワークスペース

step 内の H2D・D2H・待ちは 0 の見込み。スケール定数は #4507 のものを再利用する。ワークスペースは grow-only で `FencedRetire` を使う（承認条件 5(g)）。準備段の H2D が予算に入るかは、#4507 と同じく所有者の確認待ち。

### 21.6 所有者に判断してほしい事項

- N-2 の新設を承認するか
- 起動形を (A)・(B) のどちらにするか。(A) なら `launch_three_buffer_resident` の到達範囲を広げてよいか（N-6 の判断と揃えるか）
- 2h の目安を超えるため sub-issue へ分解するか（案: カーネルと単体 parity → 部品の結線と実機 parity → autodiff の結線）

承認の記録が出るまで、#4508 の実装には着手しない。

### 21.7 所有者の承認（2026-11-28）

出典は #4508 のコメント（<https://github.com/Fandhe-AI/fandhe-ai/issues/4508#issuecomment-7237618835>）で、2026-11-28 のチャットでの所有者回答として次が記録されている。承認の範囲はこの記述を超えない。

- N-2（softmax の VJP カーネル）の新設
- 起動形 (A): `elementwise` の子モジュールにカーネルを置き、`launch_three_buffer_resident`（`ints = [rows, cols]`）で起動する。到達カーネルは 1 本増え、新しい `unsafe` ブロックは 0
- 3 分割: #4578（カーネルと単体 parity）・#4579（部品の結線と実機 parity）・#4580（autodiff の結線）

### 21.8 #4578（softmax VJP カーネルの新設）の実装記録

基準コミットは `4b2c64f7a`。部品への結線（ops.rs）・autodiff の結線・MHA backward 全体の parity は範囲外（#4579・#4580）。

1. **カーネルの契約と CPU 核との対応**（`crates/backend-cuda/src/kernels_softmax_vjp.rs`。エントリ `softmax_vjp_f32(y, g, dx, rows, cols)`・1 スレッド 1 行・ブロック幅 256）

   | CPU 核 `softmax_vjp_rows` | カーネル |
   |---|---|
   | `term = g*y`（f32 で丸め） | `__fmul_rn(g, y)` |
   | `dot_acc += term as f64`（軸の昇順） | `acc = __dadd_rn(acc, (double)term)`（昇順） |
   | `(y as f64) * (g as f64 - dot_acc)` | `__dmul_rn((double)y, __dsub_rn((double)g, acc))` |
   | `as f32`（1 回） | `__double2float_rn` |

   NVRTC は `fmad` 既定のため、非縮約 intrinsic で暗黙の FMA 縮約を防ぐ。`float4`・`atomicAdd`・`fmaf`・`#include` は使わない。
2. **`unsafe` の数**: backend-cuda crate 全体で前後とも 206（§24.1 と同じ数え方）。`elementwise.rs` は 7 のまま、新しい 2 ファイルは 0。追加行に `unsafe` を含むコード行はない。

   | `unsafe` ブロックの所属関数 | 到達カーネル | 可視性 |
   |---|---|---|
   | `launch_three_buffer_resident`（`elementwise.rs`） | `binary_*`・`ce_loss_f32`・`ce_loss_backward_f32`・`softmax_vjp_f32`（新） | private（呼び出し元は子モジュール `cross_entropy`・`softmax_vjp` のみ） |
3. **SAFETY コメントの追記**: `launch_three_buffer_resident` の doc と SAFETY コメントに softmax VJP の項（`lens = [numel; 3]`・`ints = [rows, cols]` が同じ `SoftmaxVjpPlan`〈`revalidate` 済み〉から作られること、`off + j` が `numel` 未満に収まること、起動構成、到達カーネルが 1 本増えること）を足した。コードは変えていない。
4. **REQ-8**: `r >= rows` で早期 return、`j < cols` の手動境界チェック、行起点・添字は `long long`。ホスト側は `plan_softmax_vjp`（`checked_mul`・`i32::MAX` 以下）と起動プリミティブの実長の等値検査。
5. **空形状**: `rows == 0 || cols == 0` は `plan_softmax_vjp` が `InvalidElementwiseShape` で拒否し、起動しない（起動プリミティブが長さ 0 を拒むため手前で型付きエラーにそろえた。MHA は `MhaDims::new` が `b, l > 0` を保証する）。
6. **dead code の扱い**: 本番の呼び出し元がないため、`lib.rs` の `mod kernels_softmax_vjp;` と `elementwise.rs` の `mod softmax_vjp;` を `#[cfg(test)]` にした（`#[allow(dead_code)]` は使わない）。**#4579 への申し送り**: ops.rs へ結線するときにこの 2 つの `cfg(test)` を外し、`context_cache` に `cached_softmax_vjp` と `assert_send_sync` のエントリを足す。
7. **検証**:
   - 検証済み: `cargo fmt --all --check`、`cargo clippy --workspace --all-targets --all-features -- -D warnings`、`cargo clippy -p fandhe-ai-backend-cuda --all-targets -- -D warnings`（feature 無効）、`cargo build -p fandhe-ai-backend-cuda`。`cargo test -p fandhe-ai-backend-cuda --lib softmax_vjp` は 9 件 pass・5 件 ignored。ホスト逐語モデルと CPU 核の bit 一致（一般乱数・MHA 形・NaN／±inf／`-0.0`／非正規化数／`±3e38`・相殺列）を含む。
   - **未検証**: GPU 上の `#[ignore]` 実機テスト（5 件）は、このマシン（RTX 3060 搭載）で `libnvrtc` が見つからず（`NvrtcUnavailable`）実行できなかった。したがって **カーネルの実機 parity は未検証**。GB10 での確認は #4509 の範囲。実行コマンドは `softmax_vjp_real_device_tests.rs` の冒頭にある。
   - **追記（2026-11-28・main）**: 実装時に未検証だった実機テストは、§21.9 のとおり RTX 3060 で main が回し、全件 pass した。GB10 は #4509 の範囲のまま。
8. **security-auditor の再監査**: この実装セッションでは subagent を起動できなかったため**未実施**。承認条件 2 の再監査は、PR のレビュー段階で security-auditor が静的な突合で行う必要がある（確認対象: `unsafe` 数 206・SAFETY コメントの前提と新しい呼び出し元の不変条件の対応・到達カーネルが 1 本増えたこと・境界検査と `i32` の上限・別名）。
   - **追記（2026-11-28）**: 再監査は実施済み（§21.9）。この項の「未実施」は実装時点の記述として残す。



### 21.9 再監査と実機確認（#4581・head `802c7aaeb`）

- 日付: 2026-11-28。監査者: security-auditor。方法: 静的な突合（`git diff origin/main...802c7aaeb`）。実機テストは main が別に回した（下記）。
- 判定: マージ可（P0・P1 なし、P2 2 件）。承認条件（§21.7: N-2 の新設・起動形 (A)・新しい `unsafe` 0）を満たす。
- `unsafe`: crate 全体 206 → 206（§18.1・§24.1 と同じ数え方。コメント行を除く）。`elementwise.rs` は 7 のまま、新しい 2 ファイルは 0。追加行の `unsafe` はコメントと doc のみ。
- 起動形: `launch_three_buffer_resident` は private のまま（呼び出し元は `cross_entropy`・`softmax_vjp` のみ）。到達カーネルは `softmax_vjp_f32` の 1 本増。SAFETY コメントの前提は `SoftmaxVjpPlan`（非公開フィールド・`revalidate` 済み）と対応している。
- REQ-8: `r >= rows` の return・`j < cols`・`long long` の添字、host の `checked_mul`・`i32` 上限・実長の等値検査を確認した。整数 overflow の経路はない。
- 数値: 演算順は `softmax_vjp_rows` と一致（f32 `term` → f64 昇順加算 → f64 で `y*(g-acc)` → 1 回 f32 丸め）。非縮約 intrinsic を使い、ftz 指定はない。
- OWASP: 本番経路に `unwrap`・`expect`・panic はない。入力検証は型付きエラー。依存・公開面の変更はない。
- **実機（RTX 3060・sm_86・driver 595.91.07、main が実行）**: `softmax_vjp_real_device_tests` の `#[ignore]` 5 件が全 pass（CPU 核と bit 一致。MHA 形・一般形・特殊値・offset 付き view・長さ不一致の拒否）。退行確認の `tests/mha_forward_device_real_device.rs` 7 件も全 pass。toolkit 非搭載のため、NVIDIA 公式の CUDA 13.0.88 の NVRTC と include を一時的に展開して `LD_LIBRARY_PATH`・`CUDA_INCLUDE_PATH` で渡した（コードは変えていない）。GB10 は #4509 の範囲。
- P2-1: 本節の追加に合わせ、§21.8 の 7・8 と `docs/README.md` の「未実施」を更新した。
- P2-2: `softmax_vjp_smoke_environment_adaptive` は `#[ignore]` なしで、CUDA・NVRTC がなければ skip して pass する。parity の根拠には `--ignored` の 5 件の結果だけを使う。
- 申し送り: #4579 で `cfg(test)` を外して結線するときは、`unsafe` の数と到達カーネルの数を数え直す。

### 21.10 #4579（MHA backward 部品の CUDA 結線）の実装記録

基準コミットは `81825425a`。autodiff のノード列への結線と、そこでの実機 parity は #4580、`fit_on` E1 の CUDA 解放は U8（#4510 系）、GB10 での正式な実測は #4509 の範囲。`DeviceFitCaps.multihead_attention`・`layer_is_resident_unsupported`・P5 公開入口は変えていない（公開経路は閉じたまま）。

1. **結論: 再利用した起動はすべて Tape と bit 一致した。N-4（`k^T` 系の転置）・N-7（bias 縮約）の新設は不要**（§21.4 の「要確認」の確定）。新しいカーネル・新しい `unsafe` はない。
2. **起動列**（`mha.rs::CudaMha::launch_backward`。記号: `n = B*L*E`・`ns = B*H*L*L`・`bl = B*L`。「転置」は `launch_transpose_f32_into`〈丸めのないコピー〉、「batched」は `launch_tiled_f32_batched_into`〈バッチ数 `B*H`〉、dw は `CudaGemm::launch_gemm_dw_device`）

   | 段 | Tape（CUDA・Fp32Strict） | 本実装 | (m, n, k) |
   |---|---|---|---|
   | B0 | forward の再計算 | `encode_forward_stages`（`launch_forward` と同じ関数で段①〜⑦） | — |
   | B1 | `dWo = merged^T @ g`（TN）＋ `bias_grad_rows_f64(g)`、`d_merged = g @ Wo^T`（NT） | dw(Tn。bias は同じ起動内の縮約)、dw(Nt) | (E,E,bl)・(bl,E,E) |
   | B2 | `reshape`→`permute` | `split_heads(d_merged)` | — |
   | B3 | `d_weights = d_attn @ v^T` | 転置（v の head ごと）→ batched | (L,L,Dh) |
   | B4 | `d_vh = weights^T @ d_attn` | 転置（weights の head ごと）→ batched | (L,Dh,L) |
   | B5 | `softmax_vjp_rows` | `CudaSoftmaxVjp::launch_device_f32`（#4578・起動形 (A)） | — |
   | B6 | `d_qs = d_scores @ k_t^T` | 転置（k_t の head ごと）→ batched | (L,Dh,L) |
   | B7 | `d_kt = q_scaled^T @ d_scores` | 転置（q_scaled の head ごと）→ batched | (Dh,L,L) |
   | B8 | `d_qh = d_qs * scale` | `launch_binary_resident(Mul)`（#4507 の準備済みスケール定数） | — |
   | B9 | `merge_head_grad` | `merge_heads`（q・v）、k はバッチごとに `[E,L]` を転置して `[L,E]` | — |
   | B10 | q・k・v の `project_backward` | 射影ごとに dw(Tn。bias あり)＋dw(Nt) | (E,E,bl)・(bl,E,E) |
   | B11 | `((dx_v + dx_k) + dx_q)` | `launch_binary_resident(Add)` を 2 回（`dx` は 2 回目で初めて書く） | — |
   | B12 | 全勾配の確定後にまとめて書く | ワークスペースの dW×4・db×4 を `grads` の各区間へ D2D コピー | — |

   `launch_forward` は段①〜⑦を `encode_forward_stages` へ切り出し、段⑧（out 射影）だけを残した。起動の順序・引数は変えていない（`mha_forward_device_real_device` の 7 件で回帰を確認）。
3. **ワークスペース**（承認条件 5(g)。`MhaWorkspace` に `MhaBackwardBufs` を足した。forward と同じ `Mutex`・`FencedRetire::grow_f32`・offset 0・grow-only）

   | 領域 | 長さ | 用途 |
   |---|---|---|
   | `d_merged`・`d_attn`・`vt`・`d_vh`・`kh`・`d_qs`・`qst`・`d_kt`・`d_qh`・`gq`・`gk`・`gv`・`dxq`・`dxk`・`dxv`・`dsum` | `n` | 表 B1〜B11 の各段 |
   | `wt`・`d_weights`・`d_scores` | `ns` | B3〜B5 |
   | `dw4` | `4*E*E` | q・k・v・out の dW（区間 i が射影 i） |
   | `db4` | `4*E`（bias ありのとき） | q・k・v・out の db |

   領域の再利用はしていない（1 回の起動の入力と出力は必ず別の領域。`__restrict__`）。`grads` への書き込みは `CudaStorage::view_mut` を逐次に借用する（同時に可変ビューを 2 つ作らない）。`upstream` と `grads` は Rust の借用規則上、別名にならない。
4. **ロック順**: 「MHA のワークスペース mutex → `CudaGemm` の device workspace mutex（`launch_gemm_dw_device` の内側）」の一方向だけで、逆順の経路はない。ロックは確保から B12 まで保持し、同期しない。
5. **`CudaGemm` の device workspace の拡張**（#3223 からある既存の挙動で、本 PR では変えていない）: `workspace_slot` は拡張時に旧スライスを置き換えて drop する。MHA の列の中では、`E*E` の転置のあとに `E*bl` の転置が来るため、1 回目の呼び出しの途中で拡張が起きうる。旧スライスの解放は cudarc 0.19.8 の `CudaSlice::Drop` に従う（`has_async_alloc` が真ならストリーム順序つきの `free_async`、偽なら `synchronize` のあと `free_sync`）。したがって同期が出うるのは「非 async-alloc 環境で拡張したとき」だけで、2 回目以降（定常）は確保ゼロ・同期ゼロ（項 8 の診断で確認）。
6. **挙動差・all-or-nothing の範囲**
   - 検査はすべて dx の確保・最初の起動より前: device・ハンドル型・rank・head 数・bias の all-or-none・bias offset の一致・`upstream` の shape・8 区間（`checked_add`・バッファ長以内・互いに素）・要素数の積（`checked_mul`）・`i32` の上限・`k = B*L` の上限（`validate_tiled_k_bound`）・TF32 系モード・capture 中・転置カーネルの有無・スケール定数の準備。この範囲の `Err` では `grads` も dx も 1 要素も変えない（`rejections_leave_grads_untouched` が番兵値で確認）。
   - **grid.y 上限の挙動差**: `B*L`（dW の `Tn` の転置行数）が smem 転置の grid.y 上限を超えるとき、Tape は NN fallback で計算するが、本部品は書き込み前に `Unsupported`（`MhaDims::check_backward_bounds`）。常駐チェーンは `Unsupported` をホストへ戻さないため、その形状では fit が止まる（#4563 の「scale 準備の上限」と同じ扱い）。
   - **書き込み開始後の失敗はロールバックできない**: B11 の最終加算以降（B12 の D2D コピー途中を含む）の driver 失敗では、dx と `grads` の一部が書かれたままになる。`with_driver_call` が ordinal を poison し、チェーン側の poison 検査が以降の step を止める。CPU 部品は書き込み前に全勾配を確定するが、GPU では起動の失敗が非同期に現れるため同じ保証は置けない。
7. **`unsafe` の数**: backend-cuda crate 全体（`src`・`tests`・`benches`。§18.1 と同じ数え方）で前後とも 206。追加行の `unsafe` はコメントと doc のみ。`launch_three_buffer_resident` は private のまま（呼び出し元は `elementwise.rs` 本体と子モジュール `cross_entropy`・`softmax_vjp` の計 4 か所。main の #4586 取り込み後は `embedding` の 2 か所を加えた計 6 か所）。`cfg(test)` を外したため、承認済み §21.3 (A) の `softmax_vjp_f32` 1 本が本番ビルドから到達できるようになった（新しいカーネルの追加はない）。§21.8 の 6・§21.9 の申し送りのとおり、`lib.rs` の `mod kernels_softmax_vjp;` と `elementwise.rs` の `mod softmax_vjp;` の `cfg(test)` を外し、`context_cache` に `cached_softmax_vjp` と `assert_send_sync::<CudaSoftmaxVjp>()` を足した（`#[allow(dead_code)]` は使っていない）。
8. **転送予算（AC3）**: クレートルートの兄弟 `mha_backward_transfer_diag_tests_4579.rs`（`#[ignore]`。非公開の診断カウンタへ届くため `tests/` ではなく兄弟配置）が、準備と 1 回目の呼び出しを窓の外で済ませたあとの 2 回目を計測する。実測（RTX 3060・参考）: `h2d_calls = 0`・`mem_uploads = 0`・`d2h_calls = 0`・`stream_syncs = 0`・`event_syncs = 0`・`mem_allocs = 1`（dx の出力確保のみ）。対照として upload 区間では転送が数えられる。診断カウンタは `mha.rs` が直接呼ぶ `stream.clone_htod`・`memcpy_dtoh`・`synchronize` を数えないため、`launch_backward` にそれらの呼び出しがないことをコード監査で確認した（`prepare_scale` の `clone_htod` は step の外）。
9. **REQ-8・OWASP**: shape・head 数・8 区間・要素数の積・`i32` 上限・k 上限・転置の grid.y 上限をすべて最初の確保・起動より前に型付きエラーで検査する（A03）。黙ったホスト fallback や別精度の計算はしない（TF32 系・capture 中・grid 上限超過は書き込み前に `Unsupported`。A04）。カーネル側の境界チェック（softmax VJP の `r >= rows`・`j < cols`、転置・GEMM の既存チェック）は変えていない。本番経路に `unwrap`・`expect`・panic はない。依存の追加・更新はない（A06）。
10. **検証**
    - 検証済み: `cargo fmt --all --check`、`cargo clippy -p fandhe-ai-backend-cuda --all-targets -- -D warnings`（feature 無効）、`cargo build -p fandhe-ai-backend-cuda`、`cargo test -p fandhe-ai-backend-cuda`（ホスト側の拒否テスト `mha_backward_device_rejects_before_driver`・`mha_backward_device_empty_shape_checks_poison_before_unsupported`・`MhaDims::check_backward_bounds`・`MhaGradDest::validate` を含む）。
    - 実機（RTX 3060・sm_86・参考実行。toolkit 非搭載のため CUDA 13 の NVRTC を `LD_LIBRARY_PATH`、ヘッダを `CUDA_INCLUDE_PATH` で渡した。コードは変えていない）: `tests/mha_backward_device_real_device.rs` の 6 件が全 pass。同一デバイスの Tape（`loss = Σ(y * upstream)` の `Tape::backward`）と dx・8 本の勾配が `to_bits()` で完全一致（NaN はクラス一致）。形状 10 種×bias あり／なし・連結バッファ内の 4 の倍数でない offset（pad = 1・3）・NaN／±inf／`-0.0`／非正規化数／`3e19`・形状を変えた繰り返し（ワークスペースの拡張）・感度確認・未準備スケールの拒否。勾配区間の外の要素は番兵値のまま。退行確認の `mha_forward_device_real_device` 7 件・`softmax_vjp` の実機 5 件・転送診断 1 件も pass。**tolerance・判定は緩めていない（REQ-2 統一複合判定への切り替えは不要だった）**。
    - **未検証**: GB10（DGX Spark）での実測は #4509 の範囲。本節の実機結果は RTX 3060 の参考実行であり「実機検証済み」とは扱わない。
11. **security-auditor の再監査（承認条件 2・AC4）**: **実施済み（2026-11-29・対象 head `daf285172`・静的な突合）。判定はマージ可（P0・P1 なし）**。
    - `unsafe`: crate 全体で 206 → 206（§18.1 と同じ数え方）。`elementwise.rs` は 7、`mha.rs`・`ops.rs` は 0 のままで、追加行の `unsafe` はコメントのみ。新しい起動ヘルパー・可視性の拡大・公開 API の変更はない（`tensor-core` の変更は doc コメント 1 行）。
    - 到達カーネル: 項 7 のとおり `softmax_vjp_f32` の 1 本が本番で到達可能になった（承認済みの (A)。新規追加ではない）。SAFETY の前提（実長と `lens` の検査、`plan_softmax_vjp` の `rows*cols == numel`、`MhaDims::new` の上限、カーネルの `r >= rows`）は成り立つ。
    - 境界・別名・ロック順: 項 6 の検査はすべて dx の確保と最初の起動より前にある。`E*E` が `i32` を超える形も `validate_gemm_dims`・`validate_output_len` で閉じている。別名は借用規則とワークスペースの領域分離で閉じ、ロック順は一方向。書き込み開始後の失敗は項 6 のとおり ordinal の poison で止まる。
    - 数値・OWASP: softmax VJP は f64 累積と非縮約 intrinsic で CPU 核と揃い、tolerance の変更はない。本番経路に `unwrap`・`expect`・panic はなく、依存の変更もない。実機テストは `#[ignore]` で分かれている。
    - P2（本節で対応済み）: 項 7 の到達カーネルの記述を直した。§21.8 の 7 の「検証済み」に足していた本 PR の検証を元に戻した（本 PR の検証は項 10）。本項の「未実施」を書き換えた。
    - 申し送り: trait の既定が `Unsupported` から CUDA の実実装に変わるため、autodiff 側の呼び出し経路（`mha_train.rs`）が閉じていることは #4580 の監査で確かめる。
    - **実機（RTX 3060・sm_86・driver 595.91.07、main が 2026-11-29 に再実行）**: `mha_backward_device_real_device` 6 件・転送診断 1 件・`softmax_vjp` の実機 5 件・`mha_forward_device_real_device` 7 件が全 pass（NVRTC 13.0.88 を項 10 と同じ方法で渡した）。GB10 は #4509 の範囲。

### 21.11 #4580（MHA backward の autodiff ノード列への結線）の実装記録

基準コミットは `c8986f8c6`。**autodiff のノード列のロジックは変えていない**（doc コメントの更新だけ）。`train_step_device_chain_nodes_with_loss` → `mha_train.rs` の経路は `&dyn BackendOps` 越しに部品を呼ぶだけで CPU 限定の分岐も `PART_*` ラッチもなく、#4579 で CUDA の MHA backward が既定の `Unsupported` から実実装に変わった時点で、CUDA でも MHA を含む列が流れる状態になっていた。本 issue はその経路を実機で固めた。`DeviceFitCaps` の CUDA フラグ・`layer_is_resident_unsupported`・P5 公開入口・facade の公開 API・tolerance・依存は変えていない。

1. **新しい `unsafe`・カーネル・起動ヘルパーはない**。追加は実機テスト 1 ファイル（`crates/backend-cuda/tests/mha_train_chain_real_device.rs`。すべて `#[ignore]`）と doc だけ。backend-cuda crate 全体の `unsafe` は §18.1 と同じ数え方で前後とも 206。
2. **経路が閉じていること（§21.10 項 11 の申し送りの確認）**: `fit_on_precheck.rs::device_fit_caps` の CUDA は `multihead_attention`・`transformer_encoder`・`layer_norm`・`embedding` が `false`（E1 で拒否）、P5 入口は `layer_is_resident_unsupported` が MHA を拒否する。CUDA の MHA 学習チェーンに届くのは autodiff の内部 API `resident_train_chain::train_step_device_chain_nodes_with_loss` だけで、facade の公開面からは届かない。
3. **parity の結果（RTX 3060・sm_86・参考実行）**: 同一デバイス（CUDA）の Tape 経路と、step ごとの loss・全パラメータ勾配・更新後パラメータを `to_bits()` で比べた構成 10 件（Embedding→MHA→Linear 系、MHA→Flatten→Linear(Relu)→Linear の plain・momentum・nesterov・weight_decay、LayerNorm→MHA→LayerNorm→Linear、Embedding→Linear→MHA→LayerNorm、MHA→MHA→Flatten→LayerNorm→Linear、padding_idx 付き Embedding→LayerNorm→bias なし MHA→Flatten、末尾 Linear(Relu)、MHA だけの列〈head 1・2・4・bias 有無〉、MHA→Linear(Relu)→Linear、感度確認）が**すべて bit 完全一致**した。各構成は step ごとに `(B, L)` を替える（ワークスペースの拡張を通す）。**REQ-2 統一複合判定への切り替えは不要だった**。tolerance・判定は緩めていない。
4. **契約（実機で固定）**:
   - Residual を含む列（`TransformerEncoderLayer` の内部合成）は CUDA に `residual_add_device_tracked` がなく、forward の書き込み前に `Unsupported`。store は poison せず、パラメータは bit 不変で、続く MHA だけの列の step は成功する。したがって CUDA での TEL の学習はできない（自動の fallback はなく、呼び出し側が Tape の経路を選ぶ）。
   - `B*L` が転置の grid.y 上限（`65_535 * 32 = 2_097_120`）を 1 超える形（`E=1`・`h=1`）。MHA が末尾の列は backward の `Unsupported` が書き込み前で、poison しない。MHA → Flatten → Linear の列（Linear の行数は `B` で上限内）は Linear の dW 書き込み後なので `KernelLaunchFailed` へ変換されて poison する。境界の `B*L = 2_097_120` は通る。
   - MHA の直前にある Linear の行数も `B*L` になるため、その形では Linear の GEMM が同じ上限で先に（書き込み前に）拒否する。
   - 方針: tensor-core の trait は広げず、既存契約（書き込み後の `Unsupported` は `KernelLaunchFailed` に変換して poison）のまま扱う。**書き込み前に拒否したい場合は backward 専用の prepare フックを足す案があり、所有者判断**（U8〈#4510〉への申し送り）。
5. **#4508 の受け入れ条件の突合**:
   | 条件 | 満たす根拠 |
   |---|---|
   | (1) 常駐チェーンで動く | 部品は #4579、ノード列での forward・backward・SGD は本節の項 3 |
   | (2) 同一デバイスの独立参照との bit 一致 | 部品単体は #4579（§21.10 項 10）、ノード列は本節の項 3 |
   | (3) U0a の範囲の `unsafe` と security-auditor の監査 | §21.9・§21.10 項 11・本節の項 1・2・6 |
   | (4) REQ-8 | §21.8・§21.9。本 issue ではカーネルを新設していない |
6. **security-auditor の独立再監査**: **事後に実施済み（2026-11-29。PR #4588 は自動マージ済みのため事後監査。対象はマージコミット `18ae1c650`、静的な突合）**。判定は**問題なし（P0・P1 なし）**。
   - `unsafe`: backend-cuda 206・autodiff 4 で前後同数。新しい依存・公開 API の変更はない。コード差分は doc コメントと `#[ignore]` の実機テスト 1 ファイルだけで、autodiff のノード列のロジックは変えていない。
   - 経路: `device_fit_caps` の CUDA の層フラグと `layer_is_resident_unsupported` は閉じたままで、`fit_on` の E1・P5 入口は #4510 まで開かない。CUDA の MHA 学習チェーンに届くのは autodiff の内部 API だけ。§21.10 項 11 の申し送りは満たされた。
   - 判定方式: 実機テスト 12 本はすべて `#[ignore]` で、同一デバイスの Tape 経路との `to_bits()` 完全一致。tolerance・baseline は不変。項 4 の契約（Residual 列は書き込み前の `Unsupported`、grid.y 上限超過は位置に応じて書き込み前の `Unsupported` か `KernelLaunchFailed` と poison）がテストで固定されている。
   - **実機（RTX 3060・sm_86・driver 595.91.07・NVRTC 13.0.88、main が 2026-11-29 に main `7e31f3ea2` で再実行）**: `mha_train_chain_real_device` 12 件が全 pass。退行確認の `mha_backward_device_real_device` 6 件・`mha_forward_device_real_device` 7 件・`embedding_device_real_device` 7 件・facade の `train_step_chain_embedding_tests_4388` の CUDA 5 件も全 pass。参考実行であり、GB10 の正式な記録は #4509。
   - P2（本項で対応）: 項 4 と決定記録の「Tape へ戻る」を、自動の fallback がないことが分かる書き方に直した。実機テストの `#![allow(deprecated)]` に理由（`register_resident_leaves` の比較用の旧経路）と外す条件をコメントした。実測ログを `docs/perf/logs/` に残していない点は、本記録が「参考実行」と書く範囲に留める（正式な記録は #4509）。
   - 実装時の記述（2026-11-29 時点の自己記入）: 未実施（本実装エージェントは自分の変更を静的に突合しただけ）。
7. **未検証・対象外**: GB10 での正式な実測と step 単位の転送予算の計測は #4509。`fit_on` の E1 の CUDA 解放は U8（#4510 系）。CUDA の Residual 部品と TEL の学習。Adam・AdamW と CrossEntropy の MHA 列（`mha_train` は SGD・MSE のみ）。Metal・ROCm のノード列での実機 parity。実機結果は RTX 3060 の参考実行（NVRTC 13.0.88 を `LD_LIBRARY_PATH`、ヘッダを `CUDA_INCLUDE_PATH` で渡した。コードは変えていない）であり「実機検証済み」とは扱わない。

## 22. 事後監査と所有者の追認（2026-11-28）

### 22.1 経緯

#4542（MaxPool2d）・#4543（LayerNorm）・#4545（MHA forward）は、§15 の条件 2（移設 PR ごとの security-auditor の再監査）を受けないままマージされた。各 PR の本文も「再監査は未実施」と書いていた。条件 7（unsafe のブロック一覧を PR 本文に添付する）も満たしていない。一覧は本記録の §17〜§20 にしかない。2026-11-28 に security-auditor が、この 3 件と未マージの #4541（Conv2d forward）を事後に監査した。監査は静的な突合だけで、実機と NVRTC での確認はしていない。本節はその結果と、それを受けた所有者の判断を記録する。

### 22.2 監査の結果

| PR | 判定 | unsafe の増減 | 当たる行 |
|----|------|---------------|----------|
| #4542 | P0・P1 なし（P2 のみ） | 0 | CU-9（`pooling.rs` `launch_max_pool2d_f32_into`）・CU-7（`gather_scatter.rs` `launch_scatter_f32_into`） |
| #4543 | P0・P1 なし（P2 のみ） | 0 | CU-3（`layer_norm.rs`）・CU-4・CU-5（`norm_backward.rs`） |
| #4545 | P0・P1 なし（P2 のみ） | 0 | CU-8（`softmax.rs` `launch_row_kernel_f32_into`） |
| #4541（未マージ） | 要対応（重みのステージング。§22.3） | 0 | CU-1（`im2col.rs` `launch_im2col_kernel`） |

- 未承認の新設（N-x 相当）はない。backend-cuda 全体の unsafe 数は 206 で変わっていない
- 条件 3 を満たす。起動ヘルパーはどれも、カーネルと起動 config を引数で受けない
- 条件 5 (f) を満たす。任意 offset の view を渡すカーネルに `float4`・`cp.async` はない。行カーネルは `validate_row_kernel_alignment` で、整列しない offset を起動前に `Unsupported` で拒否する
- 条件 5 (g) を満たす。scratch は backend 内のワークスペースにあり、旧 scratch を drop するのは fence の完了後か、`synchronize` の成功後に限る
- 条件 8・9 を満たす。tolerance・閾値・baseline の変更はなく、「実機検証済み」とも書いていない
- 条件 2 は、本節の事後監査で満たしたとみなす。条件 7 は、本記録 §17〜§20 の一覧と本節の表で代える
- P2 は #4563 に持ち越した（修正の記録は §23）

### 22.3 所有者の決定と追認

出典はチャットでの所有者の回答（2026-11-28）。「該当形状は Unsupported」「追認し事後監査を記録」の 2 つ。

1. **#4541 の重みのステージング（`stage_weight` による D2D コピー）は採らない**。§15 の条件 5 (f) を当てはめ、GEMM の `cp.async` の整列を満たさない重み view の offset には、起動前に `Unsupported` を返す。staging のコピーは外す。CUDA で Conv2d を使える構成は狭まりうる
2. **準備段の H2D は追認する**。対象は MaxPool2d の `prepare_max_pool2d_device` と MHA の `prepare_scale`。§8 の転送予算への算入方法は、#4509 の実測で記録する
3. **#4543 の `#[ignore]` テストの判定方式を追認する**。このテストは CE 構成だけを `Cmp::BitOrComposite` で判定する。判定の定数は変えていない。ただし根拠は RTX 3060 での実測だけなので、GB10 では #4509 で確かめる

## 23. #4563（事後監査の P2 の修正）の実装記録

### 23.1 範囲と結論

§22.2 の P2 と、#4541 の Bugbot Medium 1 件（`k_g == 0`）を直した。新設のカーネルはなく、`unsafe` ブロックの増減は 0。tolerance・閾値・baseline は変えていない。実機（RTX 3060・GB10）は触っておらず、測り直しは #4509 のままである。

| 項目 | 結論 |
|------|------|
| R1 `__restrict__` の別バッファ前提 | 実行時のポインタ比較は**入れない**。`device_ptr` は multi-stream mode（Graph capture の opt-in）で `cuStreamWaitEvent` とイベント記録を伴い、「H2D・D2H・待ちなし」の契約と §8 の転送予算を崩すため。重なりは借用規則と呼び出し元の確保方式で静的に排除されていることを、各起動ヘルパーの doc に書いた（23.2） |
| R2 offset の自己申告 | `BasedArg`／`BasedArgMut`（`memory.rs`）を新設。softmax 行カーネルとバッチ GEMM の offset を、ビューを切り出した位置と一体で保持する（23.3） |
| R3 `prepare_scale` の上限 | `check_scale_prep_len` で既存の `HOST_STAGING_CAP_BYTES`（256 MiB）を再利用して拒否（23.4） |
| R4 監査記録の訂正 | §20.1 の 206、§20.4 の N-3 と mask の区別 |
| R5 CU-5 の上書き契約 | `train_chain.rs` の mock テストで確かめた（23.5） |
| R6 `k_g == 0` | 書き込み前の `Unsupported` にした（23.6） |

### 23.2 別バッファの呼び出し元（R1）

実行時検査を入れない根拠は、安全な API でアドレスを取れるのが `device_ptr` だけであること、および `&`（入力）と `&mut`（出力）の同時借用が、同じ `CudaSlice`／`CudaStorage` から両方を作ることを許さないこと。重ならない 2 つの可変ビューを作れるのは `with_view_mut_pair` の `split_at_mut` だけ。別の確保が同じ領域を指すには、unsafe の `upgrade_device_ptr`（`pool.rs`）が要る。

| ヘルパー | 呼び出し元 | 出力の出所 |
|----------|-----------|-----------|
| `launch_row_kernel_f32_into`（CU-8） | ホスト経路 `run_row_kernel_f32_raw`、`mha.rs` | 新規のプール確保、ワークスペースの別スロット（`scores`→`weights`） |
| `launch_tiled_f32_batched_into` | ホスト版 `run_tiled_f32_batched`、`mha.rs` | 新規のプール確保、ワークスペースの別スロット |
| `launch_max_pool2d_f32_into`（CU-9） | ホスト経路、`launch_max_pool2d_forward`／`_backward` | 新規確保（`ops.rs` の `alloc_zeroed`） |
| `launch_scatter_f32_into`（CU-7） | ホスト経路 `run_scatter_f32`（`gather_scatter.rs:409`）、`pooling.rs:837`（MaxPool2d backward） | 新規確保（MaxPool2d backward は 0 初期化した別バッファ） |
| `launch_layer_norm_f32_into`（CU-3） | `layer_norm.rs:261`（ホスト経路）・`:322`（常駐 forward） | 新規確保または呼び出し元が渡す別バッファ |
| `launch_layer_norm_bwd_dx_into`・`_dwdb_into`（CU-4・CU-5） | `norm_backward.rs:595`・`:614`（ホスト経路）・`:672`・`:685`（常駐 backward） | 新規確保または呼び出し元が渡す別バッファ（dγ・dβ は勾配連結バッファの範囲で、`x`・`dy` とは別の確保） |
| `launch_im2col_f32_into`（CU-1） | `im2col.rs:805`（Conv2d forward） | ワークスペースの `col` |
| `launch_transpose_f32_into` | `im2col.rs`（Conv2d forward）・`mha.rs`・`norm_backward.rs`・`gemm.rs`（dw／dinput の device 経路） | ワークスペースの別スロット |

対象は `kernels_{pooling,gather_scatter,softmax,layer_norm,norm_backward,im2col,transpose}.rs` の `__restrict__` を持つカーネルを起動するヘルパーで、呼び出し元は `grep` で列挙した（出力が別バッファであることの個別の確認は静的な読みで、実機では確かめていない）。新しい呼び出し元を足すときは、別バッファであることを確かめる。

### 23.3 `BasedArg` と offset の型（R2）

- `BasedArg`／`BasedArgMut` は、確保そのもの（`whole`・`head`・`head_mut`・`pooled_mut`、offset 0）か、既存の based ビューの切り出し（`sub`。`base_offset + rel` を `checked_add`、範囲外は型付きエラー）からだけ作れる。任意の `CudaArg` から offset を申告して作るコンストラクタは置かない。
- 前提は、確保の先頭が 16 バイト以上に整列していること（`cuMemAlloc`／`cuMemAllocAsync`／`cuMemAllocManaged` は 256 バイト境界。プールのクラスバッファも独立した確保）。`tiled_pipeline_offset_aligned` と同じ論拠である。
- `launch_row_kernel_f32_into` の `validate_row_kernel_alignment` は判定式を変えず、型が持つ offset を渡す。
- `launch_tiled_f32_batched_into` は、バッチループの最初の起動より前に `check_batched_base_alignment` を呼ぶ。Pipeline 対象形状（`n % 4 == 0 && k % 4 == 0`）で A・B のどちらかの base offset が 4 の倍数でなければ `UnsupportedLaunchLayout`（`Unsupported` へ写像）。これは §22.3-1 の所有者決定（cp.async の整列を満たさない view の offset は起動前に `Unsupported`、staging しない）を、バッチ GEMM の B 側にも当てはめたもの。カーネル選択（`tiled_f32_kernel_kind`）は従来 `a_offset` だけを見て B は先頭を暗黙に前提としていた。
- 既存の呼び出し元（ホスト版・MHA）はすべて base 0 を渡す。カーネル選択とバッチごとの `a_offset`（`base + i*m*k`）は改修の前後で同じで、新しい拒否に当たる構成はない。
- **範囲外（#4573 で扱う）**: `launch_tiled_f32_resident`／`_resident_nt` の自己申告 `a_offset`（#1164 からの既存設計。`ops.rs` の `w.offset()`、`im2col.rs` の `weight_offset` など）は本イシューでは変えていない。同じ型へ寄せることは、所有者が 2026-11-28 のチャットでの回答で #4573 へ回すと決定した（本 PR では扱わない）。→ #4573 で対応済み（§25）。

### 23.4 `prepare_scale` の上限（R3）

`mha.rs::check_scale_prep_len` が、ロック・ホスト確保・H2D より前に、`B*L*E` 個の f32 のバイト数（`checked_mul`）を `HOST_STAGING_CAP_BYTES` と比べる。超過とバイト数の overflow は `UnsupportedLaunchLayout`（`map_mha_device_error` で `Unsupported`）で、autodiff の 3 か所は確保・起動の前に `?` で返す。ホストの `vec![scale; n]` は上限により最大 256 MiB に抑えられる（それでも確保に失敗すれば abort しうる点は変わらない）。

- **所有者決定（出典: 2026-11-28 チャットでの回答）**: 上限の導入で、CUDA の常駐 MHA の対象形状は `B*L*E <= 64Mi` 要素に狭まる。新しい数値は作らず既存の上限を再利用した。リソースの上限であって tolerance・guardrail の閾値ではない。常駐チェーン（`conv_eval.rs:28-29`・`:490`）は部品の `Unsupported` をホストへ戻さないため、超過形状では fit が止まる（Tape は処理する）。この Tape との挙動差を所有者は受け入れた。fail-closed で止まるだけで、誤った値は返さない。

### 23.5 CU-5 の上書き契約のテスト（R5）

`train_chain.rs` の `ln_backward_overwrite_contract_holds_across_reused_grad_buffer`。mock の LayerNorm backward（確保版・`_into` 版）が、呼び出し回数 `k` に対し `k + 0.5` を dγ・dβ の範囲へ**上書き**し、SGD が見た勾配バッファのスナップショットを記録する。3 step で、SGD が見た範囲が直近の書き込み値と等しいこと（前 step の値との和にならない）を、確保版・`_into` 版の両方で確かめる。`_into` 版では定常状態で勾配バッファが再利用される（新規確保が増えない）ことも確かめる。mock を `+=` に変えると失敗することを手元で確認した。数値面の裏づけは facade の `train_step_chain_layer_norm_tests_4387`（複数 step で Tape と bit 一致）で、CUDA 実機は #4509 のままである。

### 23.6 Conv2d forward の `k_g == 0`（R6）

Tape と CPU は `k_g == 0` を k=0 の GEMM（ゼロ＋bias）として動かす。常駐経路は k=0 の im2col・GEMM の起動列を持たず、`validate_im2col_launch` の `cin/groups >= 1` の拒否はホスト経路と共有し §3 (k) が引いているため、緩めない。代わりに、出力が空でなく `k_g == 0` のとき、出力の確保・最初の起動より前に `Unsupported` を返す（§22.3-1 の「該当形状は Unsupported」と同じ方針）。

- `ops.rs::conv2d_forward_device_core`: `i32` 上限の検査の直後、driver に触れる処理より前（GPU 非依存のテストあり）。出力が空なら従来どおり。
- `im2col.rs::launch_conv2d_forward`: 空出力の早期 return の後、重み整列の検査・capture 検査・ワークスペース確保・最初の起動より前に `UnsupportedLaunchLayout`（多層防御）。
- `conv_train.rs` は、最初の dW を勾配バッファへ書く前の forward の `Unsupported` を、書き込み前のフォールバック条件としてそのまま返す（poison しない）。`conv_eval.rs` も `Unsupported` をそのまま返す。
- **所有者決定（出典: 2026-11-28 チャットでの回答）**: この `Unsupported` により、常駐チェーン（`conv_eval.rs:28-29`・`:490`。部品の `Unsupported` をホストへ戻さない）では `k_g == 0` かつ出力が空でない形状の fit が止まる。Tape はゼロ＋bias を返すため挙動差になるが、所有者は受け入れた。fail-closed で止まるだけで、誤った値は返さない。

### 23.7 unsafe の数

| 項目 | 前（`7f54c1b2c`） | 後 |
|------|----|----|
| backend-cuda crate 全体（§16.5 と同じ数え方） | 206 | 206 |
| `autodiff`／`facade`／`tensor-core` | 4／28／1 | 4／28／1 |

### 23.8 検証と未検証

- `cargo test -p fandhe-ai-backend-cuda --lib`・`cargo test -p fandhe-ai-autodiff` の GPU なしの単体テスト（`based_sub_offset`・`check_batched_base_alignment`・`check_scale_prep_len`・`conv_k_g_is_zero`・上書き契約）
- **未検証**: CUDA 実機での bit 一致（#4509）。再監査の結果は本節の末尾に追記する（23.9）。

### 23.9 security-auditor の再監査

- **状態: 実施済み（2026-11-28）**。対象 head は `7187b2cceed4f5c4de0c509362f2bfd287436d0e`。静的突合のみで、実機・NVRTC での確認は含まない。
- 判定: マージ可（P0・P1 なし）。`unsafe` 数は 206 → 206（diff で `unsafe` を含む追加行はコメントのみ）。公開面の変更なし（新しい型はすべて `pub(crate)`）。依存・spec の変更なし。条件 3・4・5(f)・5(g)・8・9 は維持。
- #4563 の P2 の対応状況:

| P2 | 状況 |
|----|------|
| pooling の別バッファ前提 | 直った（7 関数に doc を追記。実行時の検査は入れない） |
| softmax の offset を型で縛る | 直った（`BasedArg`／`BasedArgMut` は offset を申告して作るコンストラクタを持たない） |
| gemm の `a_offset` | 一部。`launch_tiled_f32_batched_into` は直した。`launch_tiled_f32_resident` 系は #4573 へ持ち越し（→ #4573 で対応。§25） |
| `prepare_scale` の上限 | 直った（`mha.rs` の `check_scale_prep_len`） |
| §20.1・§20.4 の訂正 | 直った |
| CU-5 の上書き契約テスト | 一部（mock 上で構造を見るテスト。カーネル自体の確認は #4509） |
| Bugbot の zero-channel conv | 直った（`ops.rs` で driver と確保の前に `Unsupported`） |

- 再監査で出た新しい P2 と扱い:
  1. `ops.rs` の `k_g == 0` 拒否のコメントが「ホストフォールバックへ委ねる」と書いていたが、常駐チェーンはホストへ戻さない。**本 PR で直した**（コメントのみ。挙動は不変）。Tape との挙動差は 23.4・23.6 に記録した
  2. CU-5 のテストは mock 上の契約確認だけ。**#4509** で実機確認する
  3. `check_batched_base_alignment` が `tiled_pipeline.is_some()` を見ない保守的な判定。**#4573**（§25.3 で対応）
  4. `im2col.rs` の `k_g == 0` 検査が他の検査より後にある。**#4573**（§25.4 で対応）
- 所有者決定（出典: 2026-11-28 チャットでの回答）: (1) 小さな P2 は直し、残りは持ち越してマージする。(2) MHA の上限と `k_g == 0` の `Unsupported` による Tape との挙動差 2 件を受け入れ、記録に残す。(3) `launch_tiled_f32_resident` 系の offset を型で縛る件は #4573 で扱う。
- 所有者の承認を要する新設・緩和はない。tolerance・閾値・baseline に差分はない。

実装時の自己確認（静的な読み。監査の代わりではない）:
- `unsafe` の差分に追加はなく、`unsafe` ブロックの内側（SAFETY コメントの前提・引数列・起動 config）は触っていない
- 新しい拒否（バッチ GEMM の base 整列・`prepare_scale` の上限・`k_g == 0`）はいずれも最初の起動・出力確保の前にあり、`checked_mul`／`checked_add` を使って panic しない
- `BasedArg` に、任意の `CudaArg` と offset から作るコンストラクタはない
- tolerance・閾値・baseline に差分はない

## 24. #4503（Conv2d backward。CU-1・CU-2。dW・db・dX）の実装記録

承認（§15）の範囲内の移設だけを行い、N-1〜N-7 の新設はない。CU-2（col2im）は §4 の予定どおり本 PR で `launch_col2im_kernel` へ移した。並列でマージされた #4571（#4563）が先に §23 を使ったため、本節はマージ時に §23 から §24 へ振り直した。

### 24.1 `unsafe` の前後の数と、変更したブロック

数え方は §18.1 と同じ（`git grep -hE 'unsafe[[:space:]]*(\{|fn|impl|extern)' -- crates/backend-cuda` からコメント行を除く。`origin/main` `7f54c1b2c` 基準）。

| 項目 | 前 | 後 |
|------|----|----|
| crate 全体 | 206 | 206 |
| `im2col.rs` | 2 | 2 |
| `ops.rs` | 0 | 0 |
| `gemm.rs` | 28 | 28（safe の `stream()` アクセサを 1 つ足しただけ。旧記載の「29」は誤りで、`origin/main` と HEAD をコメント行除外で数えた実測は 28） |
| `reduce.rs` | 12 | 12（変更なし） |

| ブロック | 所属関数 | 到達カーネル | 可視性 | CU の行 |
|----------|----------|--------------|--------|---------|
| im2col | `CudaIm2col::launch_im2col_kernel`（#4502 で移設済み。不変） | `im2col_f32` のみ | private | CU-1 |
| col2im | `CudaIm2col::launch_col2im_kernel`（旧 `run_col2im_f32` の本体から移設。ホスト経路 `run_col2im_f32` も本関数を呼ぶ） | `col2im_f32` のみ | private | CU-2 |

- `launch_col2im_kernel` は `CudaFunction`・起動 config を引数で受けない（承認条件 3）。起動の直前に `d_col.len() == numel_col`・`out.len() == numel_out`・`numel_i == numel_out`（`i32` 検査は `as u32` より前）を等値で再検査する。
- 常駐入口 `launch_col2im_f32_into`（`pub(crate)`）は `validate_im2col_launch(input_shape, col_shape, params)` で再検査する（rank 4・`groups | cin`・`cin_g >= 1`〈CU-2 の監査条件〉・`k_g`・`N`・`P`）。ホスト経路 `run_col2im_f32` も同じ関数を通す（従来の `debug_assert` だけに頼る経路をなくした）。
- dW・db・dX の新しい起動は、既存の一般化済みヘルパー（§5 の再利用。`unsafe` は増えない）だけを使う: `launch_im2col_f32_into`（CU-1）、`launch_transpose_f32_into`（N-4 の確定・新設なし）、`launch_tiled_f32_resident`、`launch_sum_axis_generic_into`（N-7 の確定・新設なし）、`copy_from_dtod`・`zero_fill`。`launch_gemm_dw_device`／`launch_gemm_dinput_device` は、非整列 offset を黙って staging するため使わない（§16.3）。

### 24.2 N-4・N-7 の結論: 新設なし

| 候補 | 結論 |
|------|------|
| N-4（col・`g`・重みの転置） | 既存の `launch_transpose_f32_into`（丸めのない純コピー）で足りる。dW は col の `(n, g)` スライス `[K_g, P]` を `[P, K_g]` へ、db は `g` の n 番目 `[Cout, P]` を `[P, Cout]` へ（`permute([0,2,3,1])` と同じ配置）、dX は `W_g [Cout_g, K_g]` を `[K_g, Cout_g]` へ |
| N-7（f64 縮約） | 既存の `launch_sum_axis_generic_into`（`double acc = 0.0` から軸を昇順に逐次加算し 1 回だけ f32 へ丸める）で足りる。ホストの `reduce_axes_to_target_f64`・`bias_grad_rows_f64` と同じ順序。軸長 1（`N == 1`・`N·P == 1`）はホストが和を取らず `-0.0` を保つので、`copy_from_dtod` にする。db は 2 段に分けず 1 回（`axis_len = N·P`）で縮約する（丸めが 2 回にならない）。dW は `outer = 1`・`axis_len = N`・`inner = numel(W)` |

### 24.3 起動列（Tape の `Op::Conv2d` VJP との対応）

| 部品 | 起動列 |
|------|--------|
| dW | im2col（CU-1）→ `(n, g)` ごとに col スライスを転置 → `launch_tiled_f32_resident`（`m = Cout_g`・`n = K_g`・`k = P`。A は `g` の view で `a_offset` は裏のバッファ上の実際の offset）→ N 軸の縮約を `grad[dw_off..]` へ上書き |
| db（`db_offset` が `Some`） | `g` の n 番目を `rows [N·P, Cout]` へ転置 → 1 回の縮約を `grad[db_off..]` へ上書き |
| dX | 全 group の `W_g` を転置 → `(n, g)` ごとに `launch_tiled_f32_resident`（`m = K_g`・`n = P`・`k = Cout_g`。B は `g` の view）→ col2im（CU-2）。d_col はワークスペースの `col` スロットを再利用する（dX では im2col を使わない） |

- 検査（形状の連鎖・`i32` 上限・grad の範囲と重なり・世代・poison・ハンドル型・実長・view の範囲・転置の grid.y 上限・`k` 上限・転置カーネルの有無・stream の同一性・Graph capture・`g` の整列）は、すべて最初の起動より前に済ませる。`Err` のとき `grad`・出力は書かれない（driver の失敗を除く）。
- `ops.rs` は CPU 部品 `conv2d_backward_*_device_core` と同じ検査の連鎖・同じエラー型にした（grad の範囲は `InvalidArgument`、`i32` 上限は `Unsupported`、形状は `ShapeMismatch`）。ホスト（CPU）へ黙って落とさない。

### 24.4 `g` の整列（staging は採らない。所有者決定 2026-11-28 に合わせる）

`check_conv_backward_g_alignment`（driver 非接触の純関数）が、ホストが Pipeline を選ぶ形状で `g` の view の offset が 4 要素境界でない構成を、起動前に `UnsupportedLaunchLayout`（`BackendError::Unsupported`）で拒否する。dW は `P % 4 == 0 && K_g % 4 == 0`、dX は `P % 4 == 0 && Cout_g % 4 == 0`。Classic のままの形状は offset に依らずホストと一致するので通す。常駐学習チェーン（`conv_train.rs`）は `g` を常に offset 0 の view で渡すため、チェーンからは当たらない。チェーンでこの拒否に当たる構成が出たら、実装を止めて所有者へ戻す。

### 24.5 ワークスペース（承認条件 5(g)）

#4502 の `ConvDeviceWorkspace`（`CudaIm2col::conv_ws`）を広げた（同じ `Mutex` と `FencedRetire`）。追加は `dw_full`（`N·numel(W)`）と `rows`（`N·P·Cout`。db のときだけ）。`col`・`col_t`・`w_t` は forward と共有する。

- grow は最初の起動より前にすべて済ませ、確保が途中で失敗しても `finish_retire` を呼ぶ。起動を積み終えるまで `Mutex` を持つ。旧領域の解放は fence の完了後（または `synchronize` の成功後）に限る。
- 転送予算: H2D 0・D2H 0・待ち 0（`alloc_zeros` の device 確保だけ）。CUDA Graph capture 中は拒否する（forward と同じ。`CaptureExclusionRejected` → `Unsupported`）。
- 5(f): 転置・縮約・col2im のカーネルに `float4`・`cp.async` はない。tiled の GEMM だけが整列を要し、それは 23.4 で扱う。

### 24.6 空の形状

- dW・db: `N == 0` は dW・db の範囲を `zero_fill`（memset。H2D ではない）で `+0.0` にする（CPU 部品・Tape・LayerNorm backward の `rows == 0` と同じ契約。Metal #4514 は `Unsupported` にしたが、CUDA は CPU の契約に合わせた）。`Cout == 0` は書く範囲がない。いずれも世代・poison を検査してから返す。
- dX: 入力の要素数が 0、または `N == 0`・`Cout == 0` のときは、`alloc_zeroed` を返すだけで起動しない（`+0.0`。Tape の col2im(0) と bit 一致）。
- `cin_g == 0` は `validate_im2col_launch` で拒否する。

### 24.7 REQ-8・検証と未検証

- カーネルソース（`kernels_im2col.rs`・`kernels_transpose.rs`・`kernels_reduce.rs`）は変更していない。手動の境界検査はそのまま。
- GPU なしの単体テスト（CI で実行）: `check_conv_backward_g_alignment`、`derive_backward_dims`、col2im の形状再検査、`ops::tests::conv2d_backward_*`（デバイス・形状・grad の範囲・整列・poison・世代）、`conv_backward_check_sizes`。
- 参考実行（このマシンの RTX 3060・sm_86。NVRTC は CUDA 13 の共有ライブラリを `LD_LIBRARY_PATH`、ヘッダを `CUDA_INCLUDE_PATH` で与えた）:
  - `backend-cuda/tests/conv2d_backward_device_real_device.rs`（dW・db・dX を同一デバイスの Tape 合成と `to_bits()` 完全一致で比較。Pipeline・Classic、N = 1・3、groups・depthwise・1x1・stride > kernel・padding・dilation、特殊値〈±0・NaN・Inf・相殺列〉、db あり・なし、db が dW の前の配置、`g` の非整列拒否、ワークスペースの再利用、`N = 0`）の 3 件が通った。
  - facade の学習の同一デバイス比較 `cuda_conv_chain_training_matches_tape_bitwise`・`cuda_conv_flatten_linear_matches_tape_bit_exact`・`cuda_conv_pool_flatten_linear_matches_tape_bit_exact`・`cuda_conv_pool_chain_matches_tape_bit_exact`（いずれも `Cmp::BitExact`。判定は緩めていない）が通った。
  - **これはローカルでの参考実行であり、実機検証済みではない**（承認条件 9。#4509 まで未達）。GB10 は未実測で、正式な記録は #4509。tolerance・閾値・baseline は変更していない（承認条件 8）。
- 未検証・範囲外: GB10 の実測、bit 不一致が出た場合の判定方式の所有者判断（#4509）、`fit_on` の CUDA 解放（#4510）、Graph capture 中の Conv2d 常駐部品、dW を N 軸で融合する性能改善、`residual_add_device_tracked` の CUDA 実装（§12 で範囲外・未起票）。
- 再監査（承認条件 2）: 実施済み（2026-11-28）。結果は §24.8。

### 24.8 security-auditor の再監査（承認条件 2）

- **状態: 実施済み（2026-11-28）**。対象は head `bba11abd71a9598fc3201fdb54fd6f9431d5fa09`（base `origin/main` `7f54c1b2c`）。静的な突合だけで、実機・NVRTC・ビルドは実行していない。
- **判定: マージ可（P0・P1 なし）**。条件 7 の一覧を PR 本文へ転記することを条件とした（転記済み）。
- `unsafe` の数（backend-cuda crate 全体 src＋tests、コメント除外）: 206 → 206。`im2col.rs` 2 → 2、`ops.rs` 0 → 0、`gemm.rs` 28 → 28、`reduce.rs` 12 → 12。変更は `run_col2im_f32` の `unsafe` ブロック 1 つを `launch_col2im_kernel`（private。到達カーネルは `col2im_f32` のみ）へ移したことだけ。N-1〜N-7 の新設はなく、`kernels_*.rs` は無変更。`gemm.rs` の `stream()` は safe な `pub(crate)` アクセサの追加。
- 条件 1〜9: 1 充足（CU-2 のみ。N-4・N-7 は既存の `pub(crate)` ヘルパーの再利用）。2 この監査で充足。3 充足（`launch_col2im_kernel` は `func`・`LaunchConfig` を引数で受けない）。4 充足（`launch_col2im_f32_into` は `validate_im2col_launch` で再検査し、ホスト経路と共有）。5(f) 充足（拒否は起動前で staging なし）。5(g) 充足（scratch は `ConvDeviceWorkspace`。`FencedRetire` は fence 完了後に解放。H2D・D2H は 0）。6 充足。7 部分充足（一覧が §24.1 のみで PR 本文になかった。PR 本文へ転記して閉じた）。8 充足（`BitExact` のまま）。9 充足。
- P2: (1) PR 本文に条件 7 の一覧がない → 本文へ転記した。(2) §24.1 の `gemm.rs` が 29 → 28 の実測と違う → 訂正した。(3) 「独立再監査は未実施」の記述 → 本節に置き換え、README の索引も更新した。(4) RTX 3060 の実行は参考実行 → 「実機検証済みではない（#4509 まで未達）」を併記した。(5) `check_conv_backward_g_alignment` は Pipeline 選択条件と一致する（dX の B 側 offset は選択関数に渡らず、拒否はこの検査だけが担う。保守側）。(6) `scratch.rs` の `begin_call` は、退避があって fence がない異常系でだけ `synchronize` する（forward〈#4502〉から継承）。(5)(6) は対処不要。
- 未確認: Pipeline カーネル内部の B・C 側の整列要件、基底確保の 256 バイト整列、f64 縮約・GEMM の bit 一致の実機確認（#4509）。
- 所有者の承認ではなく監査の結果。所有者は小さな P2 を直し、残りを持ち越してマージする方針とした。


## 25. #4573（常駐 GEMM の `a_offset` を型で縛る・#4571 の持ち越し P2）の実装記録

### 25.1 範囲と結論

- 対象: (1) `launch_tiled_f32_resident`／`_resident_nt` の自己申告 `a_offset` を `BasedArg` へ寄せる。(2) `check_batched_base_alignment` をカーネル選択の条件と揃える。(3) `launch_conv2d_forward` の `k_g == 0` 検査を前へ寄せる。(4) Issue コメントで範囲に加えられた Cursor Bugbot（#4570、Low）の指摘: db なしの Conv2d dW が大きな `Cout` を不要に拒否する。
- 結論: 4 件とも直した。`unsafe` ブロックの内側（SAFETY コメントの前提・引数列・起動 config）は変えていない。tolerance・閾値・baseline の差分はない。公開面は変えない（新しい型・関数はすべて `pub(crate)`）。
- Issue 本文は「現行の呼び出し元はすべて offset 0」と書くが、実コードでは `w.offset()`・`weight_offset + w_lo`・`g_offset + ng*g_ng_len`・`gi * w_g_len` など非 0 になりうる。不変性は 25.2 の表で示す。

### 25.2 `BasedArg::storage` と呼び出し元ごとの offset の対応

- 新しいコンストラクタ `BasedArg::storage(&CudaStorage)` は、確保そのもの（device／managed とも 1 確保）を offset 0 で包むだけ（`CudaStorage::as_arg()` に委ねる。`unsafe` なし）。offset を引数に取るコンストラクタは置かない。`memory.rs` のテストが `pub(crate) fn` の集合を棚卸しして固定する。
- 入口の変更: `launch_tiled_f32_resident`／`_resident_nt` は A を `&BasedArg` で受け（`a_offset` を廃止）、`launch_gemm_dinput_device` は `w`・`b` を、`launch_gemm_dw_device` は `a`・`b` を `&BasedArg` で受ける（`w_offset`・`b_offset`・`direct_offset` を廃止）。`gemm.rs` のテストがこの 4 入口のシグネチャに offset 引数が戻らないことを棚卸しする。

| 呼び出し元 | 旧 offset | 新（`BasedArg` の `base_offset()`） |
|---|---|---|
| `ops.rs::gemm_resident_lhs`（A、通常・NT） | `w.offset()` | `storage(w_full).sub(w.offset(), w.numel())` = `w.offset()` |
| `ops.rs::gemm_resident_lhs_device_core`（w・b） | `w.offset()`・`b.offset()` | 同様に `sub` = それぞれ `w.offset()`・`b.offset()` |
| `ops.rs::gemm_fp32_strict_into_device_impl`（dW の a・b） | `direct_offset`（Tn: `b.offset()`、Nt: `a.offset()`） | `a`・`b` を `sub`。`launch_gemm_dw_device` が同じ側の `base_offset()` から導く |
| `im2col.rs` forward（bias なし、A = 重み） | `weight_offset + w_lo` | `storage(weight).sub(weight_offset + w_lo, w_g_len)` |
| `im2col.rs` dW（A = `g`） | `a_off = g_offset + ng*g_ng_len` | `storage(g).sub(g_offset + ng*g_ng_len, g_ng_len)` |
| `im2col.rs` dX（A = `W_gᵀ`） | `gi * w_g_len` | `whole(w_t_slot).sub(gi * w_g_len, w_g_len)` |
| `gemm.rs::launch_tiled_f32_batched_into` | `base + i*m*k` | `a.sub(i*mk, mk)` の結果をそのまま渡す（従来と同値） |

- 数値が変わるのは `launch_gemm_dw_device` の Nt で staging しない分岐だけ。旧は `0`、新は実 offset だが、この分岐は `!needs_staging(offset)`（offset が 4 の倍数）のときにしか通らず、`tiled_pipeline_offset_aligned` の結果は同じで、カーネル選択は変わらない。Tn の `a_std`・staging 側（ワークスペース先頭）は従来どおり offset 0（`BasedArg::head`）。
- ループ内の `sub(..)?` が最初の起動より後に失敗して部分書き込みを残さないこと: 範囲は最初の起動より前の既存検査（`weight_offset + numel_w <= weight.len()`、`g_offset + numel_g <= g.len()`、`w_t` は `grow_f32(numel_w)`）が保証する。ops.rs の `sub` の `Err` は、既存の `in_range`／`DeviceBufferView::new` の検査の後にある到達しない防御的な分岐で、`BackendError::InvalidArgument`（driver 呼び出しより前）へ写す。panic はしない。
- 残リスク: B 側（`b_dev`）の offset は型で縛っていない（呼び出し元の staging と `check_conv_backward_g_alignment` が保証。従来どおり）。`select_tiled_f32_kernel(0, …)` を直接呼ぶ新規確保バッファ専用の入口は範囲外。

### 25.3 `check_batched_base_alignment`

- `pipeline_available`（`self.tiled_pipeline.is_some()`）を引数に足し、拒否は `pipeline_available && tiled_pipeline_alignment_ok(n, k) && !(A・B とも整列)` のときだけにした（`tiled_f32_kernel_kind` が Pipeline を選ぶ条件と同値）。
- 挙動の変化は「pipeline カーネルが無い環境で、非整列 base のバッチ GEMM を受けるようになる」ことだけ。その環境では常に Classic（整列不要）で、ホスト版も同じ Classic を選ぶため、bit 一致の根拠は崩れない。現行の呼び出し元はすべて base 0 のため、到達する経路はない。

### 25.4 `k_g == 0` の位置

- 純関数 `check_forward_k_g_nonempty(numel_out, k_g)` に切り出し、`launch_conv2d_forward` の `numel_*` の計算の直後（長さの検査・`validate_i32_bound`・転置 grid.y・`validate_tiled_k_bound`・`check_transpose_entry` より前）で呼ぶ。条件は `numel_out != 0 && k_g == 0`、エラー型は `UnsupportedLaunchLayout` のまま、空出力は従来どおり `Ok`。`ops.rs::conv2d_forward_device_core` の事前拒否が先に効くため、いまの経路での挙動は変わらず、多層防御の整理である。位置はテストが棚卸しする。

### 25.5 db なし dW の `Cout`

- `check_backward_weight_transpose_rows(k_g, cout, has_db)` に切り出した。`cout` 行の転置は db を書くときだけ使うため、`has_db == false` では `cout` の grid.y 上限を見ない（`k_g` は常に見る）。dW の GEMM は `m = Cout_g`、縮約は `numel_w` で、`N*P*Cout` の上限は `derive_backward_dims` の `validate_i32_bound` が別に見る。エラー型・文言は変えない。`ops.rs::conv2d_backward_weight_device_core` に `Cout` の grid.y 事前検査がないことは静的に確かめた。

### 25.6 `unsafe` の数

| 範囲 | 前 | 後 |
|---|---|---|
| `crates/backend-cuda` 全体（§24.1 と同じ数え方） | 206 | 206 |
| `ops.rs`・`gemm.rs`・`im2col.rs` | 0・28・2 | 0・28・2 |

- `git diff` に `unsafe` を含む追加行はない（コメントを除く）。

### 25.7 検証と未検証

- 検証済み: `cargo fmt --all`、`cargo clippy --workspace --all-targets --all-features -- -D warnings`、`cargo test -p fandhe-ai-backend-cuda --lib`（GPU 非依存。1334 件成功）。新規テスト: `check_batched_base_alignment` の pipeline 不在、シグネチャの棚卸し、`BasedArg` のコンストラクタ棚卸し、`k_g == 0` の位置と純関数、db なし dW の `Cout`。
- 未検証: CUDA 実機（RTX 3060・GB10）での bit 一致とカーネル選択の実測（#4509 の範囲）。

### 25.8 security-auditor の再監査（承認条件 2）

- 実施日 2026-11-28。対象 head `50a6a29e12e59ebcfebe746594ebf4429890c913`。静的突合のみ（ビルド・テスト・CUDA 実機・NVRTC は未実行）。所有者の承認ではなく、監査の結果である
- 判定: マージ可（P0・P1 なし）。`unsafe` 数（backend-cuda crate 全体の src と tests、コメント除外）は 206 → 206。`crates/` の差分に `unsafe` を含む行はなく、`unsafe` ブロックの中（引数列・launch config）も変わっていない
- #4573 の 4 項目はすべて直った
  - (1) `launch_tiled_f32_resident`・`_nt`・`launch_gemm_dinput_device`・`launch_gemm_dw_device` の offset 引数は `BasedArg` に置き換わった。新しく足したのは `BasedArg::storage`（offset 0 固定）だけで、offset を申告して作れるコンストラクタはない。旧 offset と新しい `base_offset()` は、すべての呼び出し元で同じ値になる。値が変わるのは Nt で staging しない分岐だけで、この分岐は offset が 4 の倍数のときしか通らないため、カーネルの選択は変わらない
  - (2) `check_batched_base_alignment` は `pipeline_available` を見るようになった。`tiled_f32_kernel_kind` の Pipeline 選択条件と一致する（B 側の整列を別に見る分だけ厳しい）
  - (3) `k_g == 0` の検査は、形状と `weight numel` の検査の直後に移った。ほかの起動前検査より前に置かれ、エラー型は変わらない
  - (4) dW の `Cout` の転置上限は、`db` があるときだけ検査する。転置の起動と `rows` の確保も `db.is_some()` のときだけなので、検査の有無と一致する
- 条件 3・4・5(f)・5(g)・8・9 は維持されている。公開 API の変更はない（新しい型と関数は `pub(crate)` のみ）。依存・docs/spec・CI の変更もない。新しいテストは純関数とソースの棚卸しだけで、GPU を使わない
- 新しい指摘
  1. P2: `db` なしの dW では `Cout` の転置検査が外れる。そのため、`Cout_g` が極端に大きい（200 万超）と、tiled GEMM の grid.y が上限を超えるおそれがある（推測）。その場合も UB ではなく起動時エラーになり、`dw` は書かれない。実用上はほぼ到達しないので、GEMM 側の grid 上限は #4509 の実機確認で見る
  2. P3: 否定ガード `resident_gemm_entry_signatures_have_no_declared_offset_param` が探す語は `_offset: usize` だけで、別名の申告引数（例 `a_off: usize`）は検出できない。主な防御は型のコンストラクタの棚卸し（memory.rs）で、このガードは補助にとどまる。対処不要
  3. P3: docs/README.md の索引で、§25 の説明が §24 より前に入っていた。本 PR で並べ直した
- 未確認: CUDA 実機でのカーネル選択と bit 一致、基底確保の 256 バイト整列、GEMM の grid.y 上限の挙動（#4509）

## 26. #4510（U8。`fit_on` の E1 を CUDA で段階 2・3 の層について開く）の実装記録

### 26.1 範囲と結論

- facade の能力表（`DeviceFitCaps`）の CUDA の層フラグ（`cnn_layers`・`layer_norm`・`embedding`・`multihead_attention`）を true にし、Adam 系を閉じる専用フラグ `node_chain_adam` と `check_device_optimizer` を足した。backend-cuda と autodiff の実装（`unsafe`・起動・検査）は変えていない（autodiff・backend-cuda の差分は doc コメントのみ）。
- **`unsafe` の前後**: backend-cuda 206 → 206、autodiff 4 → 4。facade は 0 増。数え方は §15 条件 7・§18.1 と同じ（`git grep -hE 'unsafe[[:space:]]*(\{|fn|impl|extern)'` からコメント行を除く）。差分の追加行に `unsafe` を含む行は 0 件。新設も移設もない。

### 26.2 開いた範囲と閉じたままの範囲

- 開いた: Conv2d・MaxPool2d・Flatten（CNN 経路）と、Embedding・LayerNorm・MHA（ノード経路）の SGD の学習・検証（`fit_on(Device::Cuda)`）。
- 閉じたまま: TransformerEncoder（`residual_add_device_tracked` が CUDA にない）・Mean（`mean_seq_*_device_tracked` が CUDA にない）。CNN・ノード経路の Adam・AdamW（A2 の承認まで）。P5 の公開入口（`init_device_param_store` ほか。`contains_resident_unsupported_layer` は変えていない）。Metal・ROCm。
- 暗黙の CPU・Tape フォールバックはない（§6）。E1 は store 生成前に拒否する。

### 26.3 §21.11 項 4（書き込み前に拒否する backward 専用 prepare フック）

本 issue では採らない。tensor-core の trait 変更が要り所有者判断事項であるため。grid.y 上限超過（`B*L <= 2_097_120`）などの形状依存の制約は、これまでどおり実行時の型付きエラー（書き込み前の `Unsupported`、書き込み後は `KernelLaunchFailed` と poison。E2 でホストの重みは戻る）で、E1 へ写していない（定数の二重管理がドリフトするため）。

### 26.4 検証と未検証

- RTX 3060 の参考実行で、CNN と系列の `fit_on` が同一デバイス Tape 参照と bit 一致または REQ-2 統一複合判定（CE を含む構成のみ。最大絶対差 4.77e-7）に収まった。表は `docs/compat-gpu-fit-entry-decision.md` §17 の #4510 の節。
- GB10（`cuda:NVIDIA GB10:sm_121`、main 0d1732afa、2026-11-29）で `fit_on_cuda_seq_tests_4510`（7 件）・`fit_on_cnn_tests_4494::cuda`（7 件）・`fit_on_parity_tests_4378::cuda`（4 件）が pass した。これで CE の BitOrComposite の根拠が RTX 3060 だけという点は解消した（P2 解消）。`fit_on_parity_tests_4523::cuda` の CE 2 構成は bit 不一致・REQ-2 全量合格で、登録の経緯は `docs/compat-gpu-fit-entry-decision.md` の #4523 節。
- 未確認: #4592。

### 26.5 security-auditor の監査

#4595（77a653c51）は security-auditor が事後に監査した（2026-11-29。判定は P0 0・P1 0・P2 3）。
- `unsafe`（`git grep -hE 'unsafe (\{|fn|impl|extern)'`）は 77a653c51^→77a653c51 で backend-cuda/src 184→184・backend-metal/src 193→193・facade 32→32・autodiff 6→6（増減 0。docs の 206 とは数え方が違う）。依存・workflow・秘密情報の変更なし。
- 開いた層は cnn_layers・layer_norm・embedding・multihead_attention。backend-cuda の core（`ops.rs:481`・`3791`・`3931`・`4087` ほか）が、起動前に形状・numel・i32 上限・K_g==0 を検査する。embedding カーネルは `emb_decode_id` の手動境界チェックを保つ（REQ-8）。TransformerEncoder・Mean・CNN/ノード経路の Adam は、E1 で store 生成前に拒否する（`fit_on_precheck.rs:529-578`、`training.rs:3747`）。
- 本番経路に unwrap/expect/panic の追加なし。
- P2 の内訳: (1) CE の根拠が RTX 3060 だけだった（上の GB10 実測で解消）。(2) 形状に依存する制約を E1 へ写さない既知の残リスク（fail-closed）。(3) 監査が事後であること。

実装エージェントの自己確認（上の監査より前の記述）:
本実装（facade の能力表・optimizer ガード・テストだけ。`unsafe` なし）の観点。
- `unsafe` の増減なし・P5 入口が不変・暗黙のフォールバックなし・E1 が store 生成前に拒否・判定式と tolerance が不変・CUDA の TEL・Mean・Adam が黙って開かない（純関数テストと実機テストで固定）。

## 27. #4592（bias なし Conv2d dW の GEMM grid.y 上限）の確認記録

### 27.1 範囲

- テストの追加だけ。製品コード・`unsafe`（backend-cuda 206 → 206）・依存・tolerance・`docs/spec` は変えていない。
- 追加: `src/im2col.rs` の GPU を使わない閾値の固定テスト `dw_gemm_grid_y_limit_constants_4592`、`tests/conv2d_backward_device_real_device.rs` の `#[ignore]` 実機テスト 8 件（A・B・C は Classic と Pipeline 64×64 の各 2 件、D は 1 件）。

### 27.2 閾値の整理（§25.8 P2 の訂正）

| 軸 | 式 | 上限 |
|---|---|---|
| dW の GEMM（tiled。Classic・Pipeline 64×64。BM = 64） | `Cout_g.div_ceil(64) <= 65_535` | `Cout_g <= 4_194_240` |
| 転置（tile 32。db があるときだけ起動前に検査） | `Cout.div_ceil(32) <= 65_535` | `Cout <= 2_097_120` |
| Pipeline 128×64 | `n, k >= 1024` のときだけ選ばれ、`m * k <= i32::MAX` により m が上限に届かない | 到達不能 |

§25.8 の「`Cout_g` が 200 万超なら GEMM の grid.y が超えるおそれ」は、転置の上限（2_097_120）と取り違えていた。GEMM の上限は約 419 万。bias なしの `Cout_g = 2_097_121` は正常に通る（下の A）。

### 27.3 RTX 3060 の観測（参考実行）

- 環境: RTX 3060・sm_86・driver 595.91.07・main 4dc1b5eef・2026-11-30。toolkit 非搭載のため CUDA 13.0.88 の NVRTC と include を `LD_LIBRARY_PATH`・`CUDA_INCLUDE_PATH` で渡した（コードは変えていない）。
- 実行: 追加 8 件と既存 (a)〜(c) の計 10 件が全 pass。

| ケース | Cout | bias | 観測 |
|---|---|---|---|
| A（転置の上限 +1）Classic・Pipeline | 2_097_121 | なし | `Ok`。dW は期待値と bit 一致。番兵は不変 |
| B（GEMM の上限ちょうど）Classic・Pipeline | 4_194_240 | なし | `Ok`。同上 |
| C（GEMM の上限 +1）Classic・Pipeline | 4_194_241 | なし | `Err(TransferFailed("DriverError(CUDA_ERROR_INVALID_VALUE, \"invalid argument\")"))`。**起動前の型付き検査ではなく、`cuLaunchKernel` の起動時エラー**。grad 全体（dW 領域と番兵）は bit 不変で、続く小さいケースが通った（context は poison されない） |
| D（対照）bias あり | 2_097_121 | あり | 起動前に `Err(KernelLaunchFailed("invalid kernel template config: conv2d backward weight: transpose rows cout=2097121 exceed grid.y limit"))`。grad 不変。続く小さいケースが通った |

C の `dw` は書かれない（最初の GEMM 起動で失敗し、dW の縮約・コピーに届かない）。UB・誤書き込みはない。

### 27.4 未検証と所有者に戻す論点

- **GB10 は未実測**（実機担当・所有者）。`cargo test -p fandhe-ai-backend-cuda --release --test conv2d_backward_device_real_device -- --ignored --nocapture --test-threads=1`。この参考実行は「実機検証済み」ではない。
- 所有者判断はまだ得ていない。論点: (i) `launch_tiled_f32_resident`（または dW の起動前検査）に grid.y の起動前検査を足し、`Unsupported` 等の型付きエラーで止めるか。C は書き込み前に失敗し poison もしないため、現状のまま受け入れる選択もある。(ii) driver の起動時エラーが `TransferFailed` に写る variant の扱い（起動失敗に合わない名前。D の `KernelLaunchFailed` とも不統一）。(iii) 到達には `Cout_g` が約 419 万超の形状が要り、実用上ほぼ到達しない。
