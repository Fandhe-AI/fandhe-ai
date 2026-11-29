# 軸入れ替え層・系列方向の平均プーリング・`fit` の進捗表示の公開形（設計判断記録）

イシュー #4400（親ツリー #4399・phase:4）の設計記録である。書式は `docs/decision-record-template.md` に従う。本書はコードを変えない設計のみの記録である。

## 位置づけ・承認根拠・境界・推奨

- **位置づけ**: 2026-11-21 のハンズオン検証（crates.io の `fandhe-ai =0.15.0`・facade の公開面のみで MNIST・Transformer を構成）で見つかった 3 件の不足の公開形を決める。流れは 設計 #4400 → 所有者承認 #4401（owner:human）→ 実装 #4402（#4403・#4404）・#4405（#4406・#4407）・#4408
  1. `[B,T,D] → [B,D]` の系列平均に使える層がない（`add_global_pool`・`add_adaptive_avg_pool1d` は channels-first の `[N,C,L]` を仮定して最後の軸を縮約するため、`[B,T,D]` では T ではなく D が平均される。`add_global_pool(_, false)` は最後の軸を除いて `[B,T]`、`add_adaptive_avg_pool1d(1)` は最後の軸を長さ 1 で残して `[B,T,1]` になる）
  2. 軸を入れ替える層（permute／transpose）が `Sequential::add_*` にない
  3. `fit` に進捗表示がなく `LambdaCallback` で自作するしかない
- **承認根拠**: **取得済み（2026-11-22）**。所有者が #4401 で推奨形を変更なしで承認した（<https://github.com/Fandhe-AI/fandhe-ai/issues/4401#issuecomment-7080885474>。詳細は §13 末尾の「承認結果」）。`docs/compat-api-scope.md` §5 に公開形の記録を残した。公開状態は未公開
- **別ファイルとした理由**: 同じハンズオン由来の `docs/facade-handson-usability-decision.md`（親 #4347・承認 #4350）は別ツリー・別承認で、本書の base には存在しない。追記先にせず新設した。#4352 が `FitConfig` に `Default` を入れる場合の相互作用は §13 に書く（承認は #4350 とは別で、いずれも 2026-11-22 に承認済み）
- **境界**: 公開名の追加のみ。tolerance・baseline・ガードレール閾値・依存・`docs/spec`・CI は変えない。新しい Op・カーネルは作らない
- **推奨（要約）**: 公開形は 5 つ。`Sequential::add_permute`・`add_transpose`・`add_mean`、`compat::Verbosity`、`FitConfig::verbose`。ONNX export は permute／transpose のみ実装、mean は対象外。進捗は既定 `Silent`・出力先 stderr

## 調査で確定した事実（origin/main = `dff68772e`）

- **既存の部品**: `fandhe_ai::Var` は autodiff の `Var` の再エクスポートで、`Var::permute(&[usize])`・`Var::transpose(dim0, dim1)`・`Var::mean(Option<usize>)`・`Var::mean_dims(&[usize], keepdim)` が公開済み。`Op::Permute`／`Op::Transpose`／`Op::Mean` と VJP も既存で、新しい Op は要らない
- **`Sequential` の層**: autodiff の `nn::*` 型を `Box<dyn Module>` で積み、構成を `LayerSpec`（`pub(super)`）へ記録する。パラメータを持たない層の先例は `Flatten`・`Unflatten`・`Identity`・`ChannelShuffle`・`GlobalPool`。`is_pooling()` が `true` の層は常駐経路で fail-closed に拒否される。配列引数の先例は `Vec<usize>`（`add_unflatten`・`add_upsample`）
- **`FunctionalBuilder`** は `apply(block: Sequential, ..)` で `Sequential` を部品に使う。新しい `add_*` は Functional からそのまま使え、層ごとのミラーは要らない。保存も `spec_kind` を共有する（`docs/compat-new-layers-io-export-decision.md` §10 R10）
- **model_io**: `FORMAT_VERSION = 2`、`MAX_OBJECT_KEYS = 16`（`crates/facade/src/compat/model_io.rs`）。Unflatten は `size_len` と `size_0..size_7` で 1..=8 軸を持ち、上限超えは保存時に `UnsupportedModel`。文字列 `"mean"` は `EmbeddingBagMode` の wire 値として既に使われるが、kind とは別の名前空間で衝突しない
- **ONNX export**: `export_nn::graph_from_layers` は autodiff `Module` の `as_*` フックで層を判別し、対応は 7 種（Linear・ReLU・Softmax・LayerNorm・GELU・Conv2d・Sigmoid）。`SUPPORTED_OP_TYPES`（26 op）に `Transpose` はあり（`ExportOp::Transpose`）、`ReduceMean` は allowlist 外（`crates/onnx-interop/src/onnx/export_ops.rs` 冒頭）。Embedding・MultiheadAttention・TransformerEncoder は `UnsupportedLayer` のため、Transformer モデルは新しい層の扱いに関わらず export できない
- **fit**: `FitConfig`（`crates/facade/src/compat/training.rs`）は `Debug, Clone, Copy, PartialEq, Eq` で、フィールドは `pub(super)`。正ガード `fit_config_keeps_copy_eq_for_0_9_0_compat` が `Copy + Eq` を固定する。`api_surface.rs` には `FitOptions` 型の不在・`prefetch` 等の否定ガードがある。`fit` 系は `Sequential::run_fit` に集まり、epoch の順は LR 同期 → バッチ → validation → epoch 末 callbacks。`FunctionalModel::fit` も `FitConfig` を取り、`prepare_fit` が `accumulate_steps != 1`・`validation_split` を fail-closed で拒否する先例を持つ。`CsvLogger` の列集合は `logger_io::columns(has_validation, metrics)` で固定。facade の本番コードは現在 stdout／stderr に何も書かない

## 10. 軸入れ替え層（#4402 → #4403・#4404）

| 案 | 内容 | 利点 | 欠点・影響 |
|----|------|------|-----------|
| A（推奨） | `add_permute(dims: Vec<usize>)` と `add_transpose(dim0: usize, dim1: usize)` の 2 本。いずれも `-> Result<Self, AutodiffError>` | PyTorch と同じ 0 始まり・バッチ軸込みの添字。`add_flatten(start_dim, end_dim)` と同じ規約 | 公開名が 2 つ増える |
| B | `add_permute` のみ | 公開面が最小 | 2 軸入れ替えでも全軸を書く必要がある |
| C | Keras 式（1 始まり・バッチ軸除く） | Keras 利用者に馴染む | 既存の規約と食い違う |

**対応表**

| 操作（`[B,T,D]→[B,D,T]`） | 表記 |
|---|---|
| Keras | `Permute((2, 1))` |
| 本案 | `add_permute(vec![0, 2, 1])` ／ `add_transpose(1, 2)` |
| PyTorch | `x.permute(0, 2, 1)` ／ `x.transpose(1, 2)` |
| ONNX | `Transpose(perm=[0,2,1])` |

- **構築時の検査**（`AutodiffError::InvalidArgument`）: `dims` が空でない。`0..dims.len()` の順列である。**`dims[0] == 0`（バッチ軸を固定）**。`fit`・`predict_batches` は軸 0 でバッチを分けるため、バッチ軸を動かすとサンプルが混ざる。`add_transpose` は `dim0 >= 1 && dim1 >= 1`（`dim0 == dim1` は恒等として許す）
- **forward 時の検査**: rank 不一致・軸の範囲外は `Var::permute`／`transpose` の `Shape` エラーに委ねる
- **層の型**: autodiff に `nn/permute.rs`（`Permute`・`Transpose`）を置く。facade は型を再エクスポートせず `add_*` だけを公開する。`forward` は `Var::permute`／`transpose`、`forward_host` は `Tensor::permute`／`transpose`（純粋なデータ移動なので tape 経路と bit 一致。テストで固定）。`is_pooling() = false`。勾配は既存 VJP を使う。**常駐 API の扱い（使える入口と拒否される入口）**: `forward_from_flat_leaves` を使う入口（`predict_resident` など）は軸入れ替え層を含むモデルを通す。一方 `predict_resident_input` と `train_step_resident` は `build_device_chain_steps` が `Linear` と直後の `ReLU` しか受理しないため、軸入れ替え層を含むモデルを `Unsupported` で拒否する。この境界を `add_permute`／`add_transpose` の rustdoc に明記し、拒否側の入口には `Unsupported` を返す負のテストを置く（Flatten を含むモデルと同様の拒否であり、本決定で新しい拒否経路は増やさない）
- **model_io**（`compat-new-layers-io-export-decision.md` の規則に従う）: kind `permute` は R2 の既存規則（配列は `_d/_h/_w` か `size_len`／`size_i` に平坦化）に合わせ、`dims` 引数であっても Unflatten と同じ `size_len`／`size_0..size_7`（不足分 `null`）を使う。保存側と読み込み側が共有するキー集合は `size_len`・`size_0`〜`size_7` の 9 キーで固定する（R2 の改訂・例外は不要）。`dims_len`／`dim_i` へ改める案は R2 の例外または改訂が必要になるため、§13 の論点 8 で別承認の選択肢とする。8 軸超は保存時に `UnsupportedModel`。kind `transpose` は `dim0`・`dim1`。意味の検査は load 時の `add_*` に任せエラーは `Autodiff`。buffer を持たないため v1 も受理し、`format_version` は 2 のまま
- **ONNX export**: 推奨は**実装する**。`Transpose` は allowlist 内で interp も対応し、純粋なデータ移動で数値契約の論点がない。autodiff `Module` に既定 `None` の `as_permute`／`as_transpose` フックを足し、`export_nn` に `ExportOp::Transpose { perm }` の腕を足す（facade の公開面は変わらない）。確認がないときは `UnsupportedLayer` のまま
- **`add_permute` の構築時・export 時のランク照合**: 構築時は入力ランクが未知のため、入力ランクとの照合だけを forward まで延期する（構築時の条件は上記「構築時の検査」〈`dims` が非空・順列・`dims[0] == 0`〉を正とし、ここでは繰り返さない）。forward は `Var::permute` の `RankMismatch` に委ねる。export は入力ランクが確定できる場合（下記）に `dims.len()` と照合し、不一致なら `perm` をそのまま出力せず型付きエラー（`OnnxError::UnsupportedLayer`）で拒否する。ランクが確定できない場合は `dims` が自己完結した順列であることだけを根拠に出力する（ONNX 側の形状検査に委ねる）
- **`add_transpose` のランク依存（ONNX の `perm` は全軸の順列）**: `add_transpose(1, 2)` はランク 3 では `[0,2,1]`、ランク 4 では `[0,2,1,3]` となり、`as_transpose` フックが `(dim0, dim1)` を返すだけでは `perm` が決まらない。現状の `graph_from_layers(layers: &[Box<dyn Module>])` と `OnnxModel::from_sequential` は層列しか受け取らず、入力 shape も層ごとの形状追跡も持たない。このため本決定は **既存シグネチャを維持したまま、層列だけから入力ランクを確定できる構成に限って対応する**ことを範囲とする: 先頭から数えて、ランクを確定する層（本書では `Conv2d`〈入力・出力ともランク 4〉・`Linear`〈同ランク 2〉・`add_permute`〈同 `dims.len()`〉を根拠とする）が `Transpose` より前にある場合。`Linear` は入力・出力ともランク 2 を要求する（`LinearVars::forward`・`gemm_out_shape` の制約）ため、ランクを確定する層に数える（`Linear → add_transpose(1, 1)` はランク 2 の `perm = [0,1]` で export できる）。`LayerNorm`・活性化等は入力のランクを保持する層であり、単独では出力ランクを確定しない（`LayerNorm → add_transpose(1, 2)` はランク 3 とランク 4 の両方を受理しうる）。これらは先行層で確定済みのランクを引き継ぐ層として扱い、先行する層からランクが確定しない場合は推測せず `OnnxError::UnsupportedLayer` を返す。`add_permute` も `dims.len()` が入力ランクと出力ランクの両方を確定する層として扱う（forward は全軸の順列で、ランクが違えば `Var::permute` が `Shape` エラーにする）。したがって `add_permute(vec![0, 2, 1]) → add_transpose(1, 2)` はランク 3 の `perm = [0,2,1]` で往復でき、ランク 3 を確定する根拠は `add_permute` の順列長とする（この根拠を承認対象に含める。含めない場合、ランク 3 は常にランク不確定の拒否ケースとして扱う）。**ランクの伝播と矛盾検出**: export は層列を先頭から走査して現在のランクを持ち、(i) `Linear` は入力・出力ともランク 2 の層として扱い（`gemm_out_shape` の制約）、(ii) `Conv2d` は入力・出力ランク 4、(iii) `add_permute` は入力・出力ランク `perm.len()` として、現在のランクが確定済みで食い違えばいずれも型付きエラー（`OnnxError::UnsupportedLayer`）で拒否する。出力側のランクも次の層へ伝播するため、先頭の `add_permute`（ランク 3）の後にランク 4 を要求する `Conv2d` が続く構成は export 時点で拒否し、実行時の `Shape` エラーまで持ち越さない。先頭が `add_transpose` のとき、および直前までにランクを確定できる層がない場合は推測せず `OnnxError::UnsupportedLayer` を返す。入力ランクを明示して渡す入口（例: `from_sequential_with_input_shape`）の新設は公開面の追加であり、本決定の範囲外として別途の承認対象に分ける。`dim0`／`dim1` がそのランク以上の場合も `UnsupportedLayer`。`add_permute` は `dims` が全軸の順列で自己完結するため、ランクの要求は上記の照合のみ

## 11. 系列方向の平均プーリング（#4405 → #4406・#4407）

| 案 | 内容 | 利点 | 欠点・影響 |
|----|------|------|-----------|
| A（推奨） | `add_mean(dim: usize, keepdim: bool) -> Result<Self, AutodiffError>` | 軸を明示するので channels-first／last の曖昧さがない。PyTorch `mean(dim, keepdim)`・ONNX `ReduceMean` と 1 対 1。`Var::mean_dims` の再利用で新 Op 不要 | 名前に pool が入らず見つけにくい（rustdoc の相互参照で補う） |
| B | `add_global_average_pooling1d()`（`[B,T,D]` の軸 1 固定） | Keras の名前そのまま | 既存 `add_global_pool` が channels-first で Keras 名を名乗っており、同名で 2 つの意味ができる |
| C | `add_global_pool_channels_last(mode, keepdims)` | Max も扱える | 名前が長く rank 3／4 の扱いが複雑 |
| D | `add_global_pool` に引数を足す | — | 破壊的変更のため不採用 |

**対応表**: Keras `GlobalAveragePooling1D()`（channels_last。`[B,T,D]→[B,D]`）= `add_mean(1, false)`、`keepdims=True` = `add_mean(1, true)`。PyTorch `x.mean(dim=1)`。ONNX `ReduceMean(axes=[1], keepdims=0)`

- **検査**: 構築時に `dim == 0` を `InvalidArgument` で拒否する（バッチ方向の平均はサンプルが混ざる）。軸の範囲は forward 時の `Shape(AxisOutOfRange)`。縮約軸の長さ 0 は `Var::mean` の `InvalidArgument`（PyTorch の NaN と違い、値が定義されない縮約は拒否する）
- **制約として明記**: padding マスクには対応しない（padding トークンも平均に入る。Keras の `mask` は対象外）。系列方向の最大値（`GlobalMaxPooling1D`）も対象外
- **層の型**: autodiff に `nn/reduce_mean.rs`（型名 `Mean`）。`forward` は `Var::mean_dims(&[dim], keepdim)`。`forward_host` は `Var::mean` と同じ共有関数（`sum` の後に `n as f32` で 1 回割る処理を切り出す）を呼んで bit 一致させ、判定を食い違わせない。切り出せない場合は `supports_forward_host() = false` で tape 経路に倒す。`is_pooling() = true` として常駐経路は fail-closed（`GlobalPool` と同じ）
- **rustdoc**: `add_global_pool`・`add_adaptive_avg_pool1d` に「`[B,T,D]` の系列平均は `add_mean(1, false)`」の相互参照を足す（#4406）
- **model_io**: kind `mean`、`params` は `dim`・`keepdim`。v1 も受理
- **ONNX export**: 推奨は**対象外**（`UnsupportedLayer`）。`ReduceMean` が allowlist になく `ExportOp` の追加が要ること、主用途の Transformer がそもそも export できないことが理由。#4407 は型付きエラーのテストで固定する

## 12. `fit` の進捗表示（#4408）

| 案 | 内容 | 利点 | 欠点・影響 |
|----|------|------|-----------|
| A（推奨） | `#[non_exhaustive] #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)] pub enum Verbosity { #[default] Silent, Epoch }` を `fandhe_ai::compat::Verbosity` に置き、`FitConfig::verbose(self, Verbosity) -> Self` を足す | `FitConfig: Copy + Eq` を保てる。素の `fit` で使える。variant 追加で拡張可能 | 出力先を差し替える公開手段はない |
| B | `verbose(bool)` | 最小 | 拡張時に別メソッドが要る |
| C | `Callback::Progress(ProgressLogger)` | 出力先を差し替えられる | callbacks なしの `fit` で使えない |
| D | Keras 式 `u8` | 馴染む | 型が意味を表さない |

- **既定は `Silent`**。`FitConfig::new` も `Silent`。既存 `fit` の挙動・戻り値・RNG 消費は不変
- **出力先は stderr**。利用者の stdout（パイプで流すデータ）を汚さないため（Keras は stdout のため所有者論点）。`eprintln!` は書き込み失敗で panic するので使わず、`std::io::stderr()` へ書く（書き込み手順は下記のロックの契約に従う）。**ロックの契約**: `stderr().lock()` で得たガードを `run_fit` へ渡して学習全体で保持してはならない（`LambdaCallback` が別スレッドから stderr へ書き、その終了を待つ構成でデッドロックしうる）。各行の書き込み直前にロックを取り（行全体〈末尾の改行を含む〉を先に `String` へ組み立て、`stderr().lock()` を保持したまま `write_all` で 1 回で書き切って解放する。`writeln!` は本文と改行が別々の `write` になり、他スレッドの出力が間に挟まりうるため使わない）、直後に解放する。`run_fit` へ渡す出力先は「書き込みごとにロックを取る writer」（例: 内部で都度 `stderr().lock()` し、渡された行を `write_all` で書き切る小さな型）とし、ロックしたままのハンドルは渡さない。**書き込みエラーは無視する**（表示は補助で、EPIPE 等で学習結果を失わないため。永続化を担う `CsvLogger` がエラーを伝播するのとは役割が違う）
- **出す位置**: 各 epoch の validation 後、epoch 末 callbacks の前に 1 行。callback のエラーや `EarlyStopping` で止まる epoch でも行は出る。バッチ途中のエラーで History が揃わない epoch では出さない
- **書式**（固定 ASCII ラベル。利用者由来の文字列は出さない）: `Epoch {e+1}/{epochs} - {elapsed:.3}s - loss: {v} - lr: {v}[ - val_loss: {v}][ - val_accuracy: {v}]...`。列の集合と順序は `logger_io::columns` を再利用し、値は `CsvLogger` と同じ `f32` の `to_string()`。epoch は fit 呼び出し内のローカル番号（History と同じ）+1。所要時間はその epoch の最初のバッチの前（`Sequential` では LR 同期の前）から行を組み立てる直前（validation があればその後）までを計り、行の書き込みと epoch 末 callbacks は含めない（fit 開始からの累積ではない。`Sequential`・`FunctionalModel` で共通）。`Silent` のときは `Instant::now()` も呼ばず、History にも入れない
- **テストでの扱い**: 1 行の整形を純関数（例 `format_epoch_line(...) -> String`、`pub(super)`）に切り出し、固定 `Duration` で完全一致検証。`run_fit` は crate 内で出力先（`&mut dyn Write`）を受け取り、公開入口が stderr を渡す。crate 内テストで `Vec<u8>` に差し替えて行数・内容を検証。結合テストで verbose ON／OFF の `History` と `state_dict` の bit 一致を固定
- **`FunctionalModel::fit`**: 推奨は同じ整形で表示（loss・lr のみ）。黙って無視は禁止。代替は `accumulate_steps` と同じ fail-closed 拒否
- **対象外**: `evaluate`／`predict` の verbose、バッチごとの進捗バー、epoch の通し番号表示
- **`api_surface.rs`（#4408 が更新）**: `Verbosity` の variant 集合の完全一致と `#[non_exhaustive]`、`FitConfig` の impl 面に `verbose` があること、`fn verbose` の定義元をちょうど 1 件にすること。`fit_config_keeps_copy_eq_for_0_9_0_compat` と既存の否定ガード（`FitOptions` 不在・`prefetch` 不在）には抵触しない

## 13. 所有者へ戻す論点（#4401）

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|----|--------|------|----------------------|
| 1 | 軸入れ替え: permute と transpose の 2 本／permute のみ | 2 本 | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 2 | バッチ軸を動かす permute／transpose と軸 0 の mean を構築時に拒否／許す | 拒否 | 同上 |
| 3 | 系列平均の名前: `add_mean(dim, keepdim)`／`add_global_average_pooling1d`／`add_global_pool_channels_last` | `add_mean` | 同上 |
| 4 | ONNX export: permute／transpose は実装し mean は `UnsupportedLayer`／すべて `UnsupportedLayer` | 前者 | 同上（`UnsupportedLayer` のまま） |
| 5 | verbose の型: `Verbosity` enum／`bool`／Callback | enum | 同上 |
| 6 | 出力先: stderr／stdout | stderr | 同上 |
| 7 | 書き込みエラー: 無視／`fit` を `Err` にする | 無視 | 同上 |
| 8 | permute の保存キー: 既存 R2 の `size_len`／`size_i` に合わせる（本案）／`dims_len`／`dim_i` とし R2 の改訂または例外を承認する | 既存 R2 に合わせる | 同上（実装へ進めない） |
| 9 | transpose の ONNX export の範囲: 層列から入力ランクが確定できる構成（ランクを確定する層は `Conv2d`〈4〉・`Linear`〈2〉・`add_permute`〈順列長 `dims.len()`〉。承認対象に順列長を含める。含めない場合 `add_permute` 後のランクは不確定として拒否）に限る（本案）／入力ランクを渡す入口を新設 | 本案 | 同上（`UnsupportedLayer` のまま） |
| 10 | `FunctionalModel::fit`: 表示する／fail-closed で拒否する | 表示する | 同上 |
| 11 | 新しい層は `Sequential` の `add_*` のみ（Functional は `apply` 経由）／Functional に専用メソッドも足す | `add_*` のみ | 同上 |

#4352（#4415 系）が `FitConfig` に `Default` を入れた場合、#4408 は `Default` に `verbose: Silent` を含める。

**承認結果（2026-11-22）**

- 承認: <https://github.com/Fandhe-AI/fandhe-ai/issues/4401#issuecomment-7080885474>・2026-11-22
- 承認者: 所有者（チャットでの明示指示。原文「承認します」）。論点 1〜11 は推奨どおりで、変更はない
- 承認前に #4401 へ持ち越した確認項目（PR #4419 の Codex P2）は、承認した形を変えない記述の補足として §5（数値契約）へ反映した（平均プーリングの VJP は `mean_vjp` に従い `1/n` で割ってからブロードキャストする）
- 実装は #4402（#4403・#4404）・#4405（#4406・#4407）・#4408

## 保守・運用チェックリスト（必須 9 節）

### 1. 公開形

- シグネチャ案: §10〜§12 の `add_permute`・`add_transpose`・`add_mean`・`Verbosity`・`FitConfig::verbose`
- facade 内の配置: `fandhe_ai::compat::Sequential` のメソッド、`fandhe_ai::compat::Verbosity`、`fandhe_ai::compat::FitConfig` のメソッド。層の型は再エクスポートしない
- 否定ガード: 反転する既存の否定ガードはない。実装 PR が正ガードを新設し、`FitOptions`・`prefetch` の否定ガードは維持する

### 2. rustdoc と doctest の例

- 各 `add_*` に役割要約・Keras／PyTorch 対応・doctest（`[2,3,4]` 入力で形と値を確認）。`Verbosity`・`verbose` にも要約と例
- 失敗系は `compile_fail` に頼らず `is_err` と正のプローブ＋インベントリで確かめる

### 3. エラー型

- 新しい variant はない（`AutodiffError::{InvalidArgument, Shape}`、`ModelIoError::{UnsupportedModel, Manifest, Autodiff}`、`OnnxError::UnsupportedLayer`）
- 検証順: 非信頼 manifest は固定スキーマ → 正準表記 → 上限（`size_len` は 1..=8）の順に確保より前に検証し、意味の検査は `add_*` に寄せる（`compat-new-layers-io-export-decision.md` §3）

### 4. テスト計画

全項目 CI（ubuntu-latest・ホスト CPU）。実機列は新しい Op・カーネルがなく既存の `Op::Permute`／`Transpose`／`Mean` に依拠するため、いずれも未実測。

| 受け入れ基準 | テスト | 区分 | `<cuda-node>` | `<metal-node>` | `<rocm-node>` |
|---|---|---|---|---|---|
| 数値・gradcheck | #4403・#4406 | CI | 未実測 | 未実測 | 未実測 |
| tape と host 経路の bit 一致 | #4403・#4406 | CI | 未実測 | 未実測 | 未実測 |
| 構築時の拒否 | #4403・#4406 | CI | 未実測 | 未実測 | 未実測 |
| 保存の往復・非信頼 manifest の表駆動 | #4404・#4407 | CI | 未実測 | 未実測 | 未実測 |
| ONNX 往復（permute・transpose。ランク 3（`add_permute` 後の `add_transpose`）／4（`Conv2d` 後）の `perm` 差、ランク不確定時・先行層と後続層のランク矛盾〈ランク 3 の `add_permute` 後の `Conv2d`。軸入れ替え層を含む層列だけ走査全体で照合し、含まない層列の矛盾と Softmax の `dim` は拒否しない〉の `UnsupportedLayer` を含む）と `UnsupportedLayer` 固定（mean・Transformer） | #4404・#4407 | CI | 未実測 | 未実測 | 未実測 |
| Transformer→`add_mean`→linear の `fit`・保存の結合 | #4407 | CI | 未実測 | 未実測 | 未実測 |
| verbose の整形・出力先・ON／OFF の bit 一致 | #4408 | CI | 未実測 | 未実測 | 未実測 |

### 5. 数値契約

- REQ-2 の統一複合判定は不変。FMA 契約・f64 長軸縮約の契約への影響なし（mean は既存 `Var::mean`）。平均プーリング（`add_mean`）の VJP は既存の `Op::Mean` と同じ `mean_vjp`（`crates/autodiff/src/grad.rs`）に従い、上流勾配を縮約要素数 `n`（縮約軸の長さ。系列長が 3 なら各位置の勾配は上流の 1/3）で割ってから入力形状へブロードキャストする。`1/n` の係数を掛けずに上流勾配をそのまま複製する実装は誤りで、gradcheck（#4406）はこの係数を独立に求めた期待値で確かめる
- baseline の追加・更新: なし

### 6. 互換への影響

**追加のみ**。`FitConfig` は非公開フィールドの追加で `Copy + Eq` を維持する。`Verbosity` は新しい型。kind を 3 つ足し `format_version` は 2 のまま。旧リーダーは新しい kind を `UnsupportedModel` で拒否する（前方互換なし。先例どおり）。

### 7. 適用記録・索引・追跡表

- 適用記録の文案: `**適用記録（イシュー #4402・#4405・#4408・親 #4399。承認: <#4401 の所有者コメント URL>）**: <公開した名前・公開状態>`。公開形の記録は承認済み（2026-11-22）として `docs/compat-api-scope.md` §5 に追加済みで、適用記録は各実装 PR が同 §5 へ追記する
- [ ] `docs/compat-api-scope.md` に適用記録を追記した（承認済み・各実装 PR が実施）
- [x] `docs/README.md` の索引を更新した（本 PR）
- 追跡表 `docs/compat-matrix-ari-tracker.md`: 該当なし（追跡する 29 項目の対象外）

### 8. ベンチと性能への影響

既定経路への影響なし。新しい層は追加しなければ通らず、`Silent` では `Instant` も書き込みも行わない。前後比較は不要。

### 9. 依存の追加の有無

- 依存追加: なし（std のみ）
- 許容 12 区分・禁止リストとの照合: 追加なしのため抵触なし
- 新規 `unsafe`: なし

## セキュリティ観点

- A03: 非信頼 manifest は固定スキーマ → 正準表記 → 上限の順に確保前に検証。進捗の行は固定 ASCII のラベルと数値だけでログインジェクションの余地がない
- A04／A08: バッチ軸の入れ替え・バッチ方向の平均を構築時に拒否する。host 経路は共有関数で判定を食い違わせない。未知の kind を黙って読み飛ばさない
- A05: stdout を汚さず、表示は既定で OFF
- A06: 依存追加なし。秘密情報・実機ホスト名を書かない

## スコープ外

padding マスク付き平均、系列方向の max、`ReduceMean` の export、`evaluate` の verbose、進捗バー。本書では新しい issue を起票しない（必要なら所有者の承認後）。`Closes` は #4400 のみ。#4399・#4401・#4402・#4405・#4408 は `Refs` に留める。

## 実装記録（#4403。軸入れ替え層の forward／backward）

- 公開: `Sequential::add_permute`・`add_transpose`（承認形のまま）。層型は autodiff の `nn/permute.rs`（`Permute`・`Transpose`。読み取りアクセサ `dims()`／`dim0()`／`dim1()` は #4404 の `as_permute`／`as_transpose` が使う）
- 構築時の検査順（固定）: `Permute` は空 → 範囲外 → 重複 → `dims[0] != 0`、`Transpose` は `dim0 == 0 || dim1 == 0`。ランク照合は forward まで延期し `Var`／`Tensor` の `ShapeError` に委ねる
- 保存・export は #4404 で対応した（下記「実装記録（#4404）」）。#4403 時点では `LayerSpec::Unsupported { kind }` を積み、`save_model` は `UnsupportedModel`、ONNX export は `UnsupportedLayer` だった
- 常駐経路: `predict_resident` は通り、`predict_resident_input`／`train_step_resident` は `Unsupported`（`build_device_chain_steps` が Linear 系以外を扱わないため）
- **非 contiguous の事実**: 層は `Var::permute`／`Tensor::permute` の view をそのまま返す（承認記録の文面どおり）。実際に非 contiguous な出力（長さ 1 の軸の stride は `is_contiguous` が無視するため `[2,1,4]` への `add_transpose(1,2)` は連続）の直後に `add_flatten`（reshape）を置くと、tape 経路・host 経路とも同じ `NonContiguousReshape` になる。活性化自体が必要なら間に ReLU を挟めば通る（負の要素は 0 になり値が変わる）。値を保つならモデルを分けて出力を `contiguous()` で連続化してから reshape する（対応する形状で畳み込みが必要なら Conv1d も使えるが、ランク 3 入力が必要で値と形状も変わる）。層内で `contiguous()` するかは本実装では変えておらず、変えるなら別判断（所有者へ戻す論点）
- 検証: CPU の bit 一致（素朴な添字ループ参照・ランク 2〜5・非対称な順列）、backward（逆順列の勾配と bit 一致）、`gradcheck`（承認済みの閾値組。`checked_elements` も検査）。GPU 実機は新しい Op・カーネルがないため追加せず未実測

## 実装記録（#4406・親 #4405）

- **公開形**: §11 の承認形（承認: <https://github.com/Fandhe-AI/fandhe-ai/issues/4401#issuecomment-7080885474>）のとおり `Sequential::add_mean(dim: usize, keepdim: bool) -> Result<Self, AutodiffError>` を追加した。層型 `nn::Mean`（autodiff の `nn/reduce_mean.rs`）は facade から再エクスポートしない。公開状態は未公開（次の版で公開予定）
- **共有関数**: 値計算 `mean_value`（`ops.sum` の後に `n as f32` で 1 回割る。`crates/autodiff/src/reduce_dims.rs`）は `Var::mean`・`Op::Mean` の checkpoint 再計算・`nn::Mean::forward_host` の 3 経路が共有する。入力検査 `mean_reduced_len`（軸範囲 → 縮約長 0 の検査順）も同じ 3 経路が共有する。checkpoint 再計算（`crates/autodiff/src/tape.rs`）も `ops.sum` の前に `mean_reduced_len` を呼び、軸範囲外と縮約長 0 を型付きエラーとして伝播してから値計算を `mean_value` に委譲する。`Var::mean` の挙動・エラー・値の bit は不変（既存の `reduce_dims` テストが無変更で通る）。tape と host で variant・判定順が一致する
- **新規なし**: `Op`・カーネル・VJP・`unsafe`・依存は追加していない。backward は既存 `Op::Mean` の `mean_vjp`（上流勾配を縮約軸長 `n` で割ってからブロードキャスト）。`1/n` の独立検証として `dx[b,t,d]` が `g[b,d] / T` と bit 一致することを T=3・T=4 で固定した（`crates/autodiff/tests/nn_reduce_mean.rs`）
- **常駐経路**（#4499 後も P5 は不変。`fit_on` だけ CPU の MHA 系列に限り対応）: `is_pooling() = true` のため、`init_device_param_store`・`init_device_param_store_with_param_groups`・`forward_resident`・`predict_resident`・`predict_resident_input`・`train_step_resident` はいずれも `Unsupported`（`GlobalPool` と同じ fail-closed。`crates/facade/tests/compat_sequential_mean.rs`）。**#4499 で、`fit_on` は MultiheadAttention・TransformerEncoder を含む列の `add_mean(1, false)` に限り CPU で対応した**（P5 の公開入口と `contains_resident_unsupported_layer` は変えていない。`docs/compat-gpu-fit-entry-decision.md` §17 の #4499 の節）
- **保存・ONNX**: `LayerSpec::Unsupported { kind: "mean" }` を積むため、`save_model` は `ModelIoError::UnsupportedModel`、`OnnxModel::from_sequential` は `OnnxError::UnsupportedLayer`（現行挙動をテストで固定）。**kind `mean`（`params`: `dim`・`keepdim`。v1 も受理・`format_version` 2 のまま）の実装は §11 の承認形として #4407 で行う**（#4407 は test 種別の表題だが、承認済みの実装が残る）。拒否テストは #4407 で往復テストへ反転する
- **rustdoc**: `add_global_pool`・`add_adaptive_avg_pool1d` に「`[B,T,D]` の系列平均は `add_mean(1, false)`」の相互参照を追加した
- **検証**: CPU の数値・bit 一致・backward・gradcheck（承認済みの閾値組 `eps=1e-3`・`atol=1e-3`・`rtol=1e-2`・`tau=1e-4` のみ）、`api_surface.rs` の #4406 節（シグネチャ正ガードと自己テスト・定義元インベントリ・層型の再エクスポート否定ガード〈検出範囲は同節冒頭に契約として記載〉）。GPU（CUDA／Metal／ROCm）実機は新しい `Op`・カーネルがないため追加せず**未実測**
- **不変**: `docs/spec`・CI・`Cargo.toml`・tolerance／baseline・`CLAUDE.md`・`model_io.rs` は変更していない

## 実装記録（#4404。軸入れ替え層の保存と ONNX export）

- 保存（`model_io`）: kind `permute`（params は `size_len` と `size_0`〜`size_7` の 9 キー固定。`size_i` は `i < size_len` なら整数、それ以外は `null`。`Unflatten` と同型）と kind `transpose`（`dim0`・`dim1`）。`format_version` は 2 のまま。buffer を持たないので v1 manifest でも受理する。旧リーダーは新 kind を `UnsupportedModel` で拒否する（前方互換なし）
- 検証順（非信頼 manifest）: 固定キー集合（余分・欠落を拒否）→ 正準な整数表記 → 上限（`size_len` は 1..=8。`Vec::with_capacity` より先）→ 順列・次元の意味検査は `add_permute`／`add_transpose` に任せる（`ModelIoError::Autodiff`）。保存時は 9 軸以上の permute を `UnsupportedModel` で拒否する（保存先は作らない）
- kind 数: 82 → 85 に確定（`permute`・`transpose`・`mean`。#4404 と #4407 の合算）；旧記録 82 → 84（`permute`・`transpose`。`mean` kind の #4407 とは別に加算。#4407 が先にマージされた場合は合算値へ更新する）
- ONNX export: autodiff `Module` に既定 `None` の内部フック `as_permute`／`as_transpose` を追加（`as_sigmoid` と同型。facade の公開面は不変）。`export_nn` が層を先頭から走査して入力ランクを追跡する（`Linear`=2・`Conv2d`=4・`Permute`=`dims` の長さで確定。`ReLU`／`Sigmoid`／`Softmax`／`LayerNorm`／`GELU` はランクを保つ）。`Transpose` はランクが確定している場合だけ、恒等順列の 2 軸入れ替えを明示 `perm` で出力する（`perm: None` は使わない）
- 拒否する構成（`OnnxError::UnsupportedLayer`。拒否した層の `index` と具体名を報告）: ランク不確定の `Transpose`、`dim0`／`dim1` がランク以上、軸入れ替え層を含む層列での、走査全体のランク矛盾（`Linear`／`Conv2d`／`Permute`。例: ランク 3 の `add_permute` の後の `Conv2d`）
- 互換への影響: なし（既存の層の挙動は main と同じ）。ランクの整合検査は 2 段で行う: 先に層列が `Permute`／`Transpose` を含むかを判定し、含む層列だけ走査全体で `Linear`（2）・`Conv2d`（4）・`Permute`（`dims` の長さ）のランクがそろうかを検査して矛盾を `UnsupportedLayer` で拒否する（ランクを確定しない層を挟んでも引き継ぐ。途中で状態を消さない。例: `Permute([0,1]) → Linear → Conv2d`、`Conv2d → Linear → Transpose(1,1)`）。含まない層列は検査せず、`Conv2d → Linear` 等の矛盾も従来どおり export が `Ok` になる（実行時に必要なランクは `Linear`=2・`Conv2d`=4・`Softmax` の `dim` は入力ランクの範囲内で、検証は実行時の Shape エラーに委ねる）。`Softmax` の `dim` はランクと照合しない（所有者判断 2026-11-26〈PR #4465 レビュー P1〉）。§10 が許す拒否は `Permute`／`Transpose` 関連だけ
- 数値契約: 軸入れ替え（`Permute`／`Transpose`）自体は純粋なデータ移動で、値のビットを保つ。モデル全体の bit 一致は別の条件に依存する。`Linear`／`ReLU`／軸入れ替えだけのモデルで ONNX roundtrip が `predict` と bit 一致するのは、ReLU 入力に NaN がなく、±0.0 の符号が結果に影響しない場合に限る（CPU の `ReLU` は `x.max(0.0)` で NaN に 0 を返し、ONNX 側は NaN を伝播する。`Permute → ReLU` のように GEMM を含まない構成でもこの差は出る）。`Conv2d` 等を含む場合は REQ-2 統一複合判定
- GPU 実機は未実測（新しい Op・カーネルがなく既存の `Op::Permute`／`Transpose` に依拠）。依存・tolerance・baseline・spec・CI は不変
- テスト: `crates/facade/tests/compat_sequential_permute_transpose.rs`（保存往復・9 軸・v1・非信頼 manifest・Functional・ONNX 往復・拒否）、`crates/onnx-interop/tests/onnx_export_nn.rs`（`perm` 値とランク伝播）、`crates/facade/tests/api_surface.rs`（#4404 正ガード）、`crates/facade/src/compat/model_io.rs` 内部テスト（全 kind 往復・スキーマ違反の表）

## 実装記録（#4407・親 #4405）

- **kind `mean`**: §11 の承認形（承認: <https://github.com/Fandhe-AI/fandhe-ai/issues/4401#issuecomment-7080885474>）のとおり `LayerSpec::Mean { dim, keepdim }` を追加し、`save_model`／`load_model`／`save_functional_model`／`load_functional_model` が kind `mean`（`params`: `dim`・`keepdim` の固定 2 キー）で往復する。buffer を持たないため、Sequential（`save_model`／`load_model`）は `format_version` 2 のまま書き出して mean を含む v1 manifest も受理する。Functional（`save_functional_model`／`load_functional_model`）は独自形式の `FUNCTIONAL_FORMAT_VERSION` 1 で書き出し・読込のみを受理し、mean に対応する（旧リーダーは未知 kind として `UnsupportedModel`）。#4406 の記録にある「拒否テストは #4407 で往復テストへ反転する」は反転済み
- **検証順**: 固定キー集合（余分・欠落は `Manifest`）→ 正準表記の整数・真偽値（型違いは `Manifest`）→ 意味検査。`dim == 0`（バッチ軸平均）は構築時と同じ `add_mean` の検査で `ModelIoError::Autodiff` になり、load 経路が検査を迂回しない。manifest の整数から確保は行わない
- **kind 数**: 82 → 83（#4404 の PR〈軸入れ替え層の保存・export〉が先にマージされた場合は、合算して rebase 側で揃える）
- **Transformer 結合テスト**（`crates/facade/tests/compat_sequential_mean.rs`）: `embedding → transformer_encoder → add_mean(1, false) → linear` で、`predict` の形状 `[B, C]`、`Loss::Mse`＋SGD の `fit`（損失が有限・先頭の embedding weight が更新される＝勾配が linear → mean → Transformer を通って届く）、学習後の `save_model`／`load_model` の bit 一致、読込モデルが復元された optimizer と loss のまま（再 `compile` せず）直接 `fit` して学習を再開できることを確かめた
- **ONNX**: 承認記録（§11・論点 4）のとおり `ReduceMean` の export は対象外で、`UnsupportedLayer` を型付きエラーのテストで固定した。Transformer モデルは先頭の embedding が index 0 で拒否される（mean の拒否は別テストで index 1 として固定）
- **GPU 実機**: 新しい `Op`・カーネルがないため未実測
- **不変**: 依存・`unsafe`・tolerance／baseline・`docs/spec`・CI・`CLAUDE.md`・公開名（`api_surface.rs`）は変更していない

## 実装記録（#4408・親 #4399）

- **公開形**: §12 の承認形（承認: <https://github.com/Fandhe-AI/fandhe-ai/issues/4401#issuecomment-7080885474>）のとおり、`compat::Verbosity`（`#[non_exhaustive]`・`Debug, Clone, Copy, PartialEq, Eq, Hash, Default`・`Silent`〈既定〉／`Epoch`）と `FitConfig::verbose(self, Verbosity) -> Self` を追加した。`FitConfig` の derive は不変（`Copy + Eq` を保ち `Hash` は足さない）。既定は `Silent` で、既存 `fit` の挙動・戻り値・RNG 消費は変えない。公開状態は未公開（次の版で公開予定）
- **出力**: 整形・出力先は非公開の `compat/progress.rs` に置く。`Sequential` の fit 6 入口は共通の `run_fit` で、`FunctionalModel::fit` は同じ整形で `loss`・`lr` の 2 列を表示する（黙って無視しない）。行は `Epoch {k}/{n} - {秒:.3}s - loss: .. - lr: ..[ - val_loss: ..][ - val_accuracy: ..]...`。列の集合と順序は `logger_io::columns`、値は `collect_values` と `f32::to_string()` を再利用する（`CsvLogger` と同じ）
- **ロックの契約**: `StderrLineWriter` は `write_all` を上書きして行ごとに `stderr().lock()` を 1 回だけ取り書き切る。学習全体ではロックを持たない。`eprintln!`／`writeln!` は使わず、書き込みエラーは無視する（`fit` を `Err` にしない）
- **出す位置と所要時間**: validation の後・epoch 末 callbacks の前に 1 行。callback の `Err` や `EarlyStopping` で止まる epoch でも出る。バッチ途中のエラー・validation のエラー・`count == 0` の epoch では出ない。所要時間は epoch 先頭（LR 同期の前）から行の組み立て直前までで、`Silent` では `Instant::now()` を呼ばない
- **決定記録にない判断（安全側）**: `collect_values` が `Err`（内部契約違反）の epoch は、行を出さずに `fit` を続ける（panic も `Err` にもしない）
- **検証**: 純関数・出力先を `Vec<u8>` に差し替えた crate 内テスト（EarlyStopping・callback `Err`・全バッチ落ち・書き込み常時失敗）、公開 API の結合テスト `compat_fit_verbose.rs`（ON／OFF で `History` とパラメータが bit 一致。Sequential・Functional・validation／metrics・`shuffle`）、`api_surface.rs` の #4408 節（`Verbosity` の variant・属性・`#[default]`・`fn verbose` の定義元 1 件・再エクスポート・到達性）。§4 の verbose の行は CI のまま。GPU 実機は新しい `Op`・カーネルがないため未実測
- **不変**: 依存・`unsafe`・tolerance／baseline・`docs/spec`・CI・`CLAUDE.md` は変更していない。対象外（`evaluate`／`predict` の verbose・進捗バー・通し番号・出力先を差し替える公開手段）は実装していない
