# ハンズオン検証で見つかった使い勝手の公開形（決定記録）

## 1. 位置づけ・承認根拠・境界

- 横断位置: 親 #4347。本記録は #4348 として 3 件（#4351 safetensors のパス引数・#4352 `FitConfig` の `Default`・#4353 `EarlyStopping` の停止 epoch）の公開形を書く。残る 2 件（#4354 `DeviceParamStore` の `Tape` 型整合・#4355 `OnnxModel` の入出力名）は #4349 が §10（#4354）・§11（#4355）・§12（チェックリスト）・§13（セキュリティ観点）へ追記した
- 出典: 2026-11-21 のハンズオン検証（crates.io の `fandhe-ai =0.15.0` だけを使う外部プロジェクトで学習・保存の流れを書いて見つけた使い勝手の問題）
- **承認: 取得済み（2026-11-22）**。所有者が #4350 で推奨形を変更なしで承認した（根拠: <https://github.com/Fandhe-AI/fandhe-ai/issues/4350#issuecomment-7080885230>。詳細は §6 末尾の「承認結果」）。`docs/compat-api-scope.md` §5 に公開形の記録を残した。公開状態は未公開で、実装は #4351〜#4355（#4356 は結合テスト）
- 境界: コード・テスト・CI の変更なし。シンボルは名前で引用し、行番号は書かない（§3〜§9 の基準 sha は `1961434db`、§10 以降の基準 sha は `3d157775d`）

## 2. 横断の前提

- 互換判定は `docs/api-compat-0.14.0-decision.md` §8 の手順に従い、「追加のみ／破壊的で承認要／該当なし」の 3 区分で書く
- 次の版は workspace の lockstep で 0.16.0 の見込み。`docs/migration/0.16.0.md` は、公開 API を追加する場合、破壊的変更を採る場合、または §7.6 の「挙動の変化の一覧」のいずれかを採る場合に要る（未作成。作成と `api-compat-0.14.0-decision.md` §5 の該当欄〈「追加した API」等〉の更新は各実装 issue。「挙動のみの変更」欄に何をどの条件で載せるかは §7.6 の一覧を正とし、ここでは書かない）
- facade が唯一のサポートされる公開面（`compat-api-scope.md` §0）。`onnx-interop` は内部クレートだが crates.io 公開済みのため、既存シグネチャは同じ扱いで凍結する

## 3. #4351 safetensors の `impl AsRef<Path>`

### 3.1 現状

- 4 関数が `&Path` を固定で受ける: `load_safetensors_f32`・`load_safetensors_typed`（`crates/onnx-interop/src/st_load.rs`）、`save_safetensors_f32`・`save_safetensors_typed`（`st_save.rs`）
- facade の `crates/facade/src/interop/safetensors.rs` は `pub use` だけのモジュール。`api_surface.rs` の `interop_safetensors_module_is_pure_reexport` が facade 独自の定義を禁じ、`interop_safetensors_reexports_exactly_expected_surface` が識別子 14 件の完全一致を固定している。よって新しい入口は onnx-interop に置き、facade は再エクスポートする
- `interop_safetensors_types_are_reachable_via_facade` は `fn(&std::path::Path) -> …` への関数ポインタ型強制でシグネチャを固定しているが、対象は `load_safetensors_typed`・`save_safetensors_typed`（保存側はマップ参照も受ける）の 2 本だけで、f32 版 2 本は固定されていない（#4351 で f32 版の `&Path` プローブを足す。§3.3）。typed 版をその場でジェネリック化すると、このプローブ自体が壊れる
- 先例: `api-compat-0.14.0-decision.md` §4 は safetensors の入口を「ジェネリック化は不可。別名の入口を足す」とし、`facade-safetensors-exposure-decision.md` §13 も dtype 拡張で別名の入口（`*_typed`）を採って既存を凍結した。`impl AsRef<Path>` の先例は `compat::save_model`／`load_model`・`OnnxModel::from_path`／`to_path`

### 3.2 案

| 案 | 内容 | 利点 | 欠点・影響 |
|----|------|------|-----------|
| A | 既存 4 関数をその場で `path: impl AsRef<Path>` へ変える | 既存の名前で `&str`・`String`・`PathBuf` を受けられる | 既存シグネチャの変更で破壊的（api-compat §8）。関数ポインタ `fn(&Path) -> …` への型強制、`x.as_ref()` を渡す呼び出しの型推論、独自 `Deref<Target = Path>` 型の deref 強制が壊れうる（未実測。#4351 で確認）。§4 の「ジェネリック化は不可」と衝突し、移行ノートが要る |
| B（推奨） | 既存 4 関数は変えず、別名の入口 4 本を onnx-interop に足し facade で再エクスポート: `load_safetensors_f32_from_path`・`load_safetensors_typed_from_path`・`save_safetensors_f32_to_path`・`save_safetensors_typed_to_path`。`path: impl AsRef<Path>` を受け、既存関数へ `path.as_ref()` で委譲する | 追加のみ。既存の `*_from_bytes`／`*_to_bytes`・`OnnxModel::from_path`／`to_path` と命名が揃う。挙動は既存と同一 | 同機能の名前が 2 つになる。既存名に `&str` を渡したときのエラーは残るため、既存関数の rustdoc から新名を案内する |
| C | 対象外（rustdoc に `Path::new` と `&PathBuf` の渡し方を書く） | 公開面が増えない | 他の保存 API との作法の不一致が残る |

### 3.3 推奨・SemVer・`api_surface.rs`

- 推奨: **実装する（案 B）**。先例の方針と api-compat §8 の判定に合い、追加のみで済み、命名が既存と対称になるため。既存関数に `#[deprecated]` は付けない（既存利用者への警告という挙動変化になるため）
- SemVer: 案 B は追加のみ。案 A は破壊的で承認要（`BREAKING CHANGE:`・0.16.0 移行ノート）。案 C は該当なし
- `api_surface.rs`（案 B）: 識別子の期待集合を 14 件から 18 件にする。既存の関数ポインタプローブ（`interop_safetensors_types_are_reachable_via_facade`）が `&Path` で固定するのは `load_safetensors_typed`・`save_safetensors_typed` の 2 本だけで、f32 版 2 本（`load_safetensors_f32`・`save_safetensors_f32`）は固定されていない。既存プローブは変えず、この 2 本の範囲の凍結の証拠として残す。4 本すべてのシグネチャを固定するため、f32 版 2 本の `&Path` 関数ポインタプローブも #4351 の実装計画に含める。新 4 本には `&str`・`String`・`PathBuf`・`&Path` を渡す呼び出しのコンパイル可否プローブを足す（ジェネリック関数は高階関数ポインタへ強制できないため、関数本体内の呼び出しで確かめる）。純再エクスポート検査・接頭辞 allowlist・`pub use` 1 文 1 行の規約は維持する。スキャナの自己テスト（alias／swap 系）へ新名を足すかは #4351 で判断する

## 4. #4352 `FitConfig` の `Default`

### 4.1 現状

- `compat/training.rs` の `FitConfig` は `#[derive(Debug, Clone, Copy, PartialEq, Eq)]`・`#[non_exhaustive]` なし。フィールドはすべて `pub(super)`
- 入口は `FitConfig::new(epochs, batch_size)` とビルダー `shuffle`・`drop_last`・`accumulate_steps`・`validation_split` だけ。`epochs`・`batch_size` を設定するビルダーはない
- フィールドが非公開のため、`Default` を足しても構造体更新構文 `FitConfig { shuffle: true, ..Default::default() }` は下流でコンパイルできない
- `#[derive(Default)]` は `epochs = 0`・`batch_size = 0` となり、fit 呼び出しで `InvalidArgument` として拒否される値になる
- `api-compat-0.14.0-decision.md` §4 は `FitConfig` の `Copy`／`Eq` 維持を方針にしている。`api_surface.rs` の EMA／SWA 保留ガードが禁じるのは `use_ema` 等の名前のみで、`epochs`／`batch_size` は禁じられていない（inherent メソッド集合の完全一致固定がないかは #4352 で再確認する）

### 4.2 案

| 案 | 内容 | 利点 | 欠点・影響 |
|----|------|------|-----------|
| A（推奨） | 手書きの `impl Default` を足し `FitConfig::new(1, 32)` と等しくする（Keras `fit` の既定 `epochs=1`・`batch_size=32`）。あわせてビルダー `epochs(self, usize) -> Self`・`batch_size(self, usize) -> Self` を足す | `FitConfig::default().epochs(10).batch_size(64)` と既存ビルダーの作法で書ける。追加のみ。`Copy`／`Eq` を維持 | inherent メソッドが 2 本増える |
| B | `Default` だけ足す | 変更が最小 | `epochs=1`・`batch_size=32` 固定のため、作法を揃える目的をほぼ果たさない |
| C | `#[derive(Default)]` | 実装が最小 | 0／0 は拒否される値のため不採用 |
| D | 対象外（rustdoc に、構造体更新構文は使えず `new` が正の入口と書く） | 公開面が増えない | ハンズオンの不一致が残る |
| E | フィールドを `pub` にする | `..Default::default()` が成立（フィールドの公開に加えて手書き `impl Default` の追加も要る） | 以後のフィールド追加がすべて破壊的になり、`validation_split_bits` の内部表現も露出する。不採用 |

### 4.3 推奨・SemVer・`api_surface.rs`

- 推奨: **実装する（案 A）**。フィールドを非公開に保つ案（A〜D）では構造体更新構文は成立せず、ビルダーなしの `Default` では目的を果たせないため。構造体更新構文が成立する条件は §4.2 案 E のとおりで、案 E は採らない。案 A の `Default` は他フィールドの既定も `FitConfig::new(1, 32)` と同じ値を引き継ぐ。rustdoc に既定値一覧と `FitConfig::default() == FitConfig::new(1, 32)` の doctest を書く
- SemVer: 追加のみ（trait impl と inherent メソッドの追加。derive 集合と既存メソッドは不変）
- `api_surface.rs`: `fit_types_are_reachable_via_facade_only` の近くに正のプローブを足す（`Default + Copy + Eq` の境界の具体化、`FitConfig::default() == FitConfig::new(1, 32)`、`epochs`／`batch_size` の `fn(FitConfig, usize) -> FitConfig` 型）

## 5. #4353 `EarlyStopping` の停止 epoch

### 5.1 現状（issue の前提の訂正を含む）

- `Sequential::fit_with_callbacks` は `callbacks: &mut [Callback]` を受けるため、所有権は呼び出し側に残る。fit の後に `let Callback::EarlyStopping(es) = &cbs[i] else { … }; es.stopped_epoch()` で今でも読める（`crates/facade/tests/compat_sequential_fit_swa_wiring.rs`・`compat_sequential_fit_ema.rs` が同形で読む。`docs/compat-callbacks-design.md` §4.2 も意図した設計として記録）。課題は「取得できない」ではなく「見つけにくい」である
- `History` は `#[non_exhaustive]` で pub フィールドは `loss`・`val_loss`・`lr`・`val_metrics` の 4 つ。下流は構築できないためフィールド追加は追加のみ。構築箇所は `compat/training.rs` の fit 本体、`compat/functional/train.rs`、`compat/callbacks.rs` の単体テストの 3 つ
- 学習を打ち切るのは `Callback::EarlyStopping` だけで、epoch 末に他の callback を処理してから `break` する。既存の `fit_with_callbacks` は、停止要求後でも後続の callback（`LambdaCallback`・`ModelCheckpoint` 等）が失敗すれば callback 処理を打ち切って `Err` を返す。この契約は変えない。`EarlyStopping::stopped_epoch()` は fit ローカルの 0 始まりで、完走時は `None`。最終 epoch で停止しても `Some` なので `history.loss.len() < epochs` では判定できない

### 5.2 案

| 案 | 内容 | 利点 | 欠点・影響 |
|----|------|------|-----------|
| A（推奨） | `History` に `pub stopped_epoch: Option<usize>` を足す（`EarlyStopping::stopped_epoch()` と同じ意味）。既存の `&cbs[i]` で読む方法を rustdoc の例にも書く | fit の戻り値だけで判定できる。最終 epoch の停止も区別できる | 構築箇所 3 つを直す。`PartialEq` の比較対象が増える |
| B | 対象外（`fit_with_callbacks`・`EarlyStopping::stopped_epoch` の rustdoc に例を書くだけ） | 公開面が増えない | 見つけやすさは doc 頼み |
| C | `Callback::as_early_stopping(&self) -> Option<&EarlyStopping>` 等のアクセサ | パターンマッチより短い | variant ごとに同種が欲しくなり公開面が増える |

### 5.3 推奨・意味・SemVer・`api_surface.rs`

- 推奨: **実装する（案 A。案 B の rustdoc も併せて書く）**
- 等値比較への影響: `History` は `PartialEq` を derive しているため、案 A では停止 epoch が異なれば既存 4 フィールドが等しくても `==` の結果が変わる。推奨は停止 epoch を等値比較に含める（derive のまま。停止の有無も学習結果の差として扱う）。既存の `History` 同士の比較テストは構築箇所で `stopped_epoch: None` を与えれば結果が変わらない。この点は所有者への論点 7 とする
- 確定タイミングと観測契約: 停止 epoch は、その epoch 末の全 callback（`LambdaCallback` を含む）の処理が終わった後に確定し、fit の戻り値の `History` で公開する。callback 処理中に渡される `&History` には当該 epoch の停止要求が反映されない（`stopped_epoch` は `None` のまま。EarlyStopping の登録順に依存した値を callback に見せない）。callback が停止を知る方法は fit の戻り値と `EarlyStopping::stopped_epoch()` のみとする。停止 epoch を記録するのは、全 callback が正常に完了し fit が `Ok(History)` を返す場合に限る。停止要求後に callback が失敗して `Err` を返す場合は既存どおり `Err` のままで、戻り値の `History` は存在しない。呼び出し側の `EarlyStopping::stopped_epoch()` の値は下の定義に従う（既存挙動。検証がどちら側かは実装に従い、本記録では列挙しない）
- `EarlyStopping::stopped_epoch()` の呼び出し後の値の定義（既存挙動。1 回の fit 呼び出しが「`reset_for_fit()` に到達したか」×「その呼び出しで停止要求が出たか」で決まる。他の節はここを参照し、言い換えない）
  - `reset_for_fit()` に到達する前に `Err` で拒否された → 前回の値のまま
  - 到達した後、停止要求が出る前に `Err`（ローダー構築での `batch_size == 0` の拒否、停止要求前の epoch での失敗等）→ `None`
  - 停止要求が出た後（後続 callback の失敗による `Err` を含む）→ その呼び出しの `Some(epoch_local)`
- 意味: `EarlyStopping` が複数あっても 1 epoch で全 callback を処理してから抜けるため値は 1 つ。callback を受ける全入口（`fit_with_callbacks`・`fit_with_metrics`・`fit_with_prefetch`・`fit_with_train_step`・`fit_with_weights`）が共通の内部学習経路（`fit_with_callbacks_named`。`reset_for_fit()` もここで 1 回呼ぶ）を通って同じ `History` を返すため、どの入口で停止しても同じ契約で `Some(epoch_local)` を返す（上記の確定タイミング・`Err` 時・リセットの契約も全入口に同じく適用される。既存の公開形の適用範囲の明記であり、新しい保証ではない）。fit を複数回呼ぶ場合はその呼び出しのローカル番号。callback を受けない入口（`fit`〈空の callback で同じ経路を通る〉・`FunctionalModel` の学習）は常に `None`
- SemVer（公開面の区分）: 追加のみ（`History` は `#[non_exhaustive]`。公開名の増減で決める）。挙動の変化（`==`・`{:?}`）は区分に重ねず §7.6 の一覧に記録する
- `api_surface.rs`: `assert_is_history_type` 付近に `let _: &Option<usize> = &h.stopped_epoch;` 型のフィールドプローブを足す。停止／完走のテストは #4353 の範囲

## 6. 所有者へ戻す論点（8〜13 は #4349 が足した）

| 点 | 選択肢 | 推奨 | 確認がないときの扱い |
|----|--------|------|----------------------|
| 1 | safetensors: A（置換・破壊的）／B（別名の入口 4 本）／C（rustdoc のみ） | B | 確認があるまで実装へ進めない（保留のまま保護ガードを維持） |
| 2 | 別名の入口の名前（`*_from_path`／`*_to_path`） | 左記 | 同上 |
| 3 | 既存 4 関数に `#[deprecated]` を付けるか | 付けない | 同上 |
| 4 | `FitConfig::default()` の既定値（`epochs=1`・`batch_size=32`） | 左記 | 同上 |
| 5 | ビルダー `epochs`／`batch_size` を足すか（案 A／B） | 足す（A） | 同上 |
| 6 | `History::stopped_epoch` を足すか、rustdoc のみか（案 A／B） | A（B の doc も併記） | 同上 |
| 7 | `History` の等値比較（`PartialEq`）に停止 epoch を含めるか | 含める（derive のまま） | 同上 |
| 8 | #4354: A（facade 独自 newtype・破壊的）／B（rustdoc とプローブ）／C（ジェネリック化） | B | 同上 |
| 9 | #4354 の受入基準 3 の範囲（facade 自身が定義するシグネチャに限るか。字義どおりなら A が要る） | facade 自身のシグネチャに限る | 同上 |
| 10 | #4354 で facade に入口がない 3 メソッド（`register_resident_leaves`・`snapshot_resident_leaves`・`linear_forward`）の扱い | 入口を足さず rustdoc で未サポートと書く | 同上 |
| 11 | #4355: A（名前だけ）／B（情報型と `TypeProto` の decode）／C（全グラフ入力）／D（doc のみ） | A | 同上 |
| 12 | #4355 のメソッド名と戻り値型（`input_names`／`output_names`・`Vec<&str>`） | 左記 | 同上 |
| 13 | #4355 `input_names` の範囲（必須 feed だけ／initializer と同名の入力も含める） | 必須 feed だけ | 同上 |

**承認結果（2026-11-22）**

- 承認: <https://github.com/Fandhe-AI/fandhe-ai/issues/4350#issuecomment-7080885230>・2026-11-22
- 承認者: 所有者（チャットでの明示指示。原文「承認します」）。論点 1〜13 は推奨どおりで、変更はない
- 承認前に #4350 へ持ち越した確認項目（PR #4415・#4422 の Codex P2）は、承認した形を変えないテスト計画の補足として §7.4・§12.4 へ反映した（#4353 の停止 epoch のエラー検証を 3 区分の独立ケースに分ける・複数 `EarlyStopping` の後ろだけが停止するケース・#4355 の入出力宣言順の順序付き検証）
- 実装は #4351〜#4355。#4354・#4355 も承認済みで着手してよい

## 7. 保守・運用チェックリスト（イシュー #4348）

### 7.1 公開形

- シグネチャ案・配置: §3〜§5。`fandhe_ai::interop::safetensors::*`・`fandhe_ai::compat::{FitConfig, History}`
- 正ガードへ反転する対象 / 否定プローブを残す対象: 新規公開名の正のプローブを足す。否定ガードの反転対象はなし（EMA／SWA 保留ガードは不変）

### 7.2 rustdoc と doctest の例

- 計画: 新 4 関数・`FitConfig::default`／`epochs`／`batch_size`・`History::stopped_epoch` に役割要約と例。既存 safetensors 関数の rustdoc から新名を案内する
- 失敗系: `compile_fail` に頼らず正のプローブで確かめる

### 7.3 エラー型

- variant の追加なし。safetensors は既存の `LoadError`／`SaveError` を返す委譲のみで、外部入力の検証順は既存の `st_load` のまま

### 7.4 テスト計画

すべて CI（ubuntu-latest）で動く。実機の列は該当なし（ホスト処理のみ）。

| 受け入れ基準 | テスト | 区分 |
|--------------|--------|------|
| #4351 別名の入口の追加 | `api_surface.rs` の期待集合 18 件・パス型 4 種のコンパイル可否プローブ・新しい入口（`AsRef<Path>` 版）が既存関数への委譲と等価であることの検査。同じ入力に対して既存関数と同じ結果になること（成功時は保存したファイルを読み戻した値、失敗時は `Err` の種別）を、保存・読み込みのそれぞれで成功ケースと失敗ケースについて比べる。比較の両辺は状態と出力先を共有させず独立にする（保存では新旧 API にそれぞれ別の未作成パスを渡し、各呼び出しが指定したパスから読み戻した値どうしを比べる。呼び出し前に保存先が存在しないことと、読み戻した値が保存した入力と一致することを基準側で先に確かめる。同じ保存先だと、新 API が何も書かず `Ok(())` を返しても、既存 API が書いたファイルを読み戻して通ってしまうため）。パス型 4 種（`&str`・`String`・`PathBuf`・`&Path`）は成功ケースで確かめる。失敗ケースは、読み込みでは存在しないファイル、保存では親ディレクトリが存在しないパスを使う（親ディレクトリが存在すれば未作成の保存先に新規ファイルを作れるのは既存関数の挙動で、新しい入口も同じ。期待値は独自に決めず「既存関数と同じ」を基準にする）。パスを無視する実装では通らない | CI |
| #4352 `Default` とビルダー | 正のプローブ（型・境界）・doctest（`default() == new(1, 32)`）に加え、各ビルダーメソッド（新設の `epochs`・`batch_size` と既存ビルダー）は、変更対象以外の全フィールドを `default()` と異なる値（各フィールドの有効な範囲内）にし、変更対象フィールドには現在値と異なる値を渡して呼ぶ（bool のフィールドは false から true、true から false の両方向を、それぞれその値から始めて確かめる）。結果は、変更対象だけがその値になり他の全フィールドが保持されることを、独立に構築した期待値との `==` で確かめる（`default()` の値の確認とは別の検査）。型プローブだけでは入力を無視する実装を見逃すため | CI |
| #4353 停止 epoch | フィールド型プローブ・停止時 `Some`／完走時 `None` の統合テスト（値で確かめ、型プローブだけに頼らない）・callback を受ける 5 入口（`fit_with_callbacks`・`fit_with_metrics`・`fit_with_prefetch`・`fit_with_train_step`・`fit_with_weights`）のそれぞれで、`fit_with_callbacks` と同じ停止条件・同じ入力のとき停止 epoch が `fit_with_callbacks` と一致すること。各比較で基準側（`fit_with_callbacks`）は予定の最終 epoch より前に停止する条件とし、その戻り値が具体的な 0 始まりの停止 epoch（`Some(k)`・`k < epochs - 1`）と一致することを先に確かめ、`None == None` や常に `Some(epochs - 1)` を返す実装で通らないようにする（共通経路との等価性で比べ、入口ごとに独自の期待値を置かない。両辺は入力・モデル・callback をそれぞれ別に新しく用意して独立にする。fit は学習で状態を更新するため、同じモデルや callback を使い回すと、片側が何もしなくても一致しうる）・`fit`（callback なし）と `FunctionalModel` の学習では `None` のままであること・最終 epoch で停止し履歴長が予定 epoch 数に等しくても `Some(epochs - 1)` となるケース（`history.loss.len() < epochs` からの推定実装を見逃さないため）・停止 epoch だけが異なる 2 つの `History` の `==` テスト（論点 7 の結論で期待値を切り替える。期待値は §7.6 の `==` の行に従う）・実際に停止を要求する `EarlyStopping` の後ろ（スライス順で後）に `LambdaCallback` を置き、停止 epoch 中に `LambdaCallback` が観測する `History` の `stopped_epoch` が `None` で、同じ fit の戻り値には `Some(停止 epoch)` が入ること（`LambdaCallback` が先に呼ばれる配置では、停止要求直後に書き込む実装を見逃すため）・`fit_with_callbacks` が `Err` を返す場合（`History` は返らない）、呼び出し後の `EarlyStopping::stopped_epoch()` は §5.3 の 3 区分の定義どおりになること（3 つの場合をそれぞれ独立したテストケースとし、1 ケースに束ねない。手順の例: (1) リセット前の拒否は、`fit_with_metrics` で `Monitor::ValMetric` を監視する `EarlyStopping` を停止させた後、同じ callback で `metrics` から監視対象を外して再呼び出しし、前回の `Some` が残ること。(2) リセット後・停止要求前の失敗は `None` になること。事前に同じ callback を 1 度停止させて `Some` にしておき、リセットが欠落した実装（前回の値が残る）を検出できるようにする。(3) 停止要求後に後続 callback（`LambdaCallback` 等）が失敗して `Err` になる場合は、今回の `Some(epoch_local)` が残ること）・複数の `EarlyStopping` を登録し、先頭の `stopped_epoch()` が `None` のまま後ろの 1 つだけが停止を要求するケースで、`History::stopped_epoch` が後者の `Some(epoch_local)` と一致すること（先頭だけを読む実装を検出する） | CI |

### 7.5 数値契約

- 該当なし（数値経路・tolerance・baseline に変更なし）

### 7.6 互換への影響

- 公開面の区分は各案の節（§3.3・§4.3・§5.3・§10.3・§11.3）を正とする（推奨案は §10.3 の案 B〔DeviceParamStore。doc とテストだけ〕を除き「追加のみ」。案 B は「該当なし」）
- 区分の考え方: `docs/api-compat-0.14.0-decision.md` §12.2 (c) に従い、区分は公開名の増減で決め、挙動の変化は区分を付けず別に記録する。下の一覧が、承認対象（論点 7 を含む）であり、移行ノート `docs/migration/0.16.0.md`（「挙動のみの変更」欄）に載せる事項を定義する唯一の場所である
- 挙動の変化の一覧（区分は付けず、承認対象・移行ノートの記載事項。案 A 採用時、`{:?}` の変化は常に載せ、`==` の変化は論点 7 の結論が「含める」のときだけ載せる。型の derive／impl は `crates/facade/src/compat/training.rs` の現行定義で確かめた。変わらないものは書かない）
  - `History`（§5.3 案 A。現行の derive は `Debug`・`Clone`・`PartialEq` で、`Default`・serde 系・手書きの trait impl はない）
    - `==` の判定: 論点 7 が「含める」（推奨。derive のまま）なら、停止 epoch が異なれば既存 4 フィールドが等しくても不一致になる。「含めない」（`PartialEq` を手書きして除外）なら変化しない
    - `{:?}` の出力: derive を維持すると、`stopped_epoch` が `None` でも出力にフィールドが加わり、既存のログ・デバッグ出力のスナップショットが変わる。論点 7 の結論に依らず発生し、案 A を採用すれば移行ノートに載る（`Debug` を手書きして除外する案は採らない。新しい公開形を足さないため）
  - `FitConfig`（§4.3 案 A）: 観測できる挙動の変化なし（`Default` の追加と inherent メソッド 2 本のみ。derive 集合・フィールド・既存メソッドの出力は不変）
  - safetensors（§3.3 案 B）: 観測できる挙動の変化なし（関数の追加のみ）。案 A を採る場合の呼び出し側のコンパイル可否の変化は §3.2 に記載済みで、破壊的として扱う
  - `DeviceParamStore`（§10.3 案 B）: 観測できる挙動の変化なし（doc とテストだけ）。案 A（newtype）を採る場合は、型の同一性・`{:?}` 出力の型名（`Debug` の書き方による）・`Send`／`Sync`（未実測）・内部型と混用するコードのコンパイル可否が変わる。いずれも破壊的として扱う
  - `OnnxModel`（§11.3 案 A）: 観測できる挙動の変化なし（inherent メソッド 2 本の追加だけ。フィールドと derive は不変なので `Debug` 出力・auto trait も不変）

### 7.7 適用記録・索引・追跡表

- `docs/README.md` は更新済み。`docs/compat-api-scope.md` §5 に公開形の記録を追加済み（承認済み・2026-11-22）。適用記録は各実装 issue（#4351〜#4355）が追記する。追跡表は対象外。公開状態: 未公開
- 適用記録: #4351 は記入済み（`docs/compat-api-scope.md` §5・`docs/migration/0.16.0.md`）。スキャナの自己テストには新名の別名すり替え・削除の検出を足した（§3.3 の判断は「足す」）

### 7.8 ベンチと性能

- 既定経路への影響なし（委譲 1 段・trait impl・`Option` フィールド 1 つ）。前後比較は不要

### 7.9 依存の追加

- 依存追加なし。許容 12 区分・禁止リストに影響しない。新規 `unsafe` なし

## 8. セキュリティ観点

- A03: 推奨の safetensors 入口はパスを `AsRef<Path>` のまま既存関数へ渡し、文字列連結・シェル展開をしない。一時ファイル＋`rename` の書き込み契約と読み込み時の先行検証は不変
- 本記録に秘密情報・実機ホスト名・個人のパスを書かない

## 9. スコープ外・Closes／Refs

- 実装は #4351〜#4355（#4354・#4355 の追記は #4349 で済み）。承認は #4350（2026-11-22 に承認済み）。#4354・#4355 の実装も着手してよい
- #4348 の PR は #4348 だけを、#4349 の PR は #4349 だけを `Closes` し、#4347・#4350〜#4355 は `Refs` のみ

## 10. #4354 `DeviceParamStore` の `Tape` 型整合

### 10.1 現状

- `fandhe_ai::DeviceParamStore`（`ResidentLeaf`・`SgdConfig`・`Var`・`Gradients` も）は `fandhe_ai_autodiff` の純再エクスポートである。一方 `fandhe_ai::Tape` は `pub struct Tape(pub(crate) fandhe_ai_autodiff::Tape)` の newtype で、REQ-12 により `new_with_ops` 等へ到達させないため、内部の `Tape` を facade から得る経路はない
- そのため `crates/autodiff/src/optim/device_store.rs`（と `device_store/{amp,train_chain}.rs`）にある、`&Tape` を取る inherent `pub fn` は、facade だけを使うコードからは呼べない（公開の `fandhe_ai::Tape` を渡すと E0308）。docs.rs の fandhe-ai では引数 `tape: &Tape` が同名で表示され、別の型であることが読み取れない
- `&Tape` を取るメソッドと facade 側の入口の対応
  - 1 対 1 の委譲がある（`impl Tape`）: `step`→`Tape::step_device_param_store`、`step_adam`／`step_adamw`／`step_rmsprop`／`step_adagrad`／`step_lamb`→`Tape::step_device_param_store_*`、`step_amp`→`Tape::step_device_param_store_amp`、`step_adam_amp`→`Tape::step_device_param_store_adam_amp`、`step_adamw_amp`→`Tape::step_device_param_store_adamw_amp`、`backward`→`Tape::backward_device_param_store`、`sync_to_host`→`Tape::sync_device_param_store_to_host`、`resident_grads_to_host`／`param_grads_to_host`→同名の `Tape::*`、`upload_resident_input`→`Tape::upload_resident`、`wait_device`→`Tape::wait_device_param_store`、`read_train_step_loss`→`ResidentLoss::read`
  - `Sequential` 経由の間接入口だけがある: `new`（`Sequential::init_device_param_store*`）、`register_resident_params`・`snapshot_resident_params`・`linear_forward_with_activation`・`predict_device_chain*`・`validate_train_step_device_chain`・`download_resident_input`・`record_host_train_step_loss`・`train_step_device_chain`
    - 上の対応は「モデル全体の操作を提供する公開メソッド」と「それが内部で消費するストア操作」に分かれる。いずれのストア操作も facade からは単独で呼べる入口ではない（単独入口はない）。rustdoc の案内先は、ストア操作名ではなく次の公開メソッド名と、そのメソッドが行うモデル全体の操作で書く
      - `new` → `Sequential::init_device_param_store`／`init_device_param_store_with_param_groups`（store の構築そのもの）
      - `register_resident_params`（forward 用の常駐葉の登録。pending 状態へ入る）→ `Sequential::forward_resident`（登録した葉を内部で消費してモデル全体の forward を行う）
      - `snapshot_resident_params`（読み取り専用の葉の取得）→ `Sequential::predict_resident`・`predict_resident_input`・`train_step_resident`（取得したスナップショットを内部で消費する推論・学習ステップ）。`train_step_resident` はフォールバック時に `forward_resident` 経由で `register_resident_params` も使う
      - `linear_forward_with_activation` → 公開メソッドではなく private の `forward_from_flat_leaves` が層構成から引数を決めて呼ぶ。利用者の入口は `Sequential::forward_resident` と、フォールバック時に同処理を使う `Sequential::predict_resident`。学習側では `Sequential::train_step_resident` も、チェーンが `Unsupported` を返したときの `train_step_via_tape_path`（private）から `forward_resident` を呼ぶため、間接的に `forward_from_flat_leaves` へ到達する（`Unsupported` 以外のエラーや事前検証のエラーでは到達しない）。`predict_resident_input` は `predict_device_chain_resident` を呼び、チェーンを組めないと `Unsupported` を返すだけで `forward_from_flat_leaves` へは到達しないため案内先に含めない
      - `predict_device_chain*` → `Sequential::predict_resident`（ホスト入力のため入力のアップロードと出力のダウンロードを含む推論全体）・`Sequential::predict_resident_input`（事前に `Tape::upload_resident` でアップロードした `ResidentTensor` を受け取るため、呼び出し中の転送は出力のダウンロードだけ）
      - `train_step_device_chain`・`validate_train_step_device_chain`・`download_resident_input`・`record_host_train_step_loss` → `Sequential::train_step_resident`（事前検証・内部フォールバック・loss 記録を含む学習ステップ全体）。任意の常駐入力をホストへ戻す・呼び出し側が計算した loss を記録する・事前検証だけを行う代替入口にはならない
      - 上記の単独呼び出しができない旨（ストア操作の単独入口はない）を rustdoc に明記する。rustdoc の案内先がこの対応と矛盾しないことを #4354 で確認する
  - facade の入口がない: `register_resident_leaves`・`snapshot_resident_leaves`・`linear_forward`（facade の `src`／`tests` に呼び出しがないことを grep で確認した）
- `&Tape` を取らない `device`・`len`・`is_empty`・`abandon_pending_forward` は facade から直接呼べる。`Debug` を derive している。`Send`／`Sync` は未実測（#4354 で確認）
- 同名メソッドの拡張 trait は成立しない。`store.step_adam(&tape, …)` は inherent メソッドが先に解決されるため、E0308 は消えない
- 内部の `Tape` と混用している箇所は 2 系統ある。(1) 実機診断系（`infer_device_chain_metal.rs`・`cpu_predict_resident_fixedcost_diag.rs`・`metal_infer_*_diag.rs`・`cuda_*_diag*.rs` 等）は、facade が構築した store に内部の `fandhe_ai_autodiff::Tape` を渡している。(2) 逆向きの混用として、CPU の受け入れテスト `device_param_store_param_groups_train.rs` は、内部 `Tape` で構築した store（`cpu_store`・`empty_groups_equal_plain_store_bits` 等）を facade の `forward_resident`・`step_device_param_store_adam` へ渡している。案 A で型の同一性が変わるとこの CPU テストも書き換え対象になる（実機診断系とは別に数える）。framework-compare の bench-fandhe は crates.io の `fandhe-ai =0.15.0` 固定のため直ちには影響しない
- autodiff は crates.io 公開済みで、既存シグネチャは §2 のとおり凍結の扱いになる
- 課題は「呼べない」ことではなく、描画されるシグネチャが誤誘導し正しい入口が見つけにくいことである。ただし入口がない 3 メソッドは別の論点（論点 10）

### 10.2 案

| 案 | 内容 | 利点 | 欠点・影響 |
|----|------|------|-----------|
| A | facade 独自の newtype `DeviceParamStore` を置く。`pub(crate)` で autodiff 型を包み、`&fandhe_ai::Tape` を受ける inherent メソッドを持つ。既存の `Tape::*_device_param_store*` は維持 | E0308 自体が消え受入基準 3 を字義どおり満たす（`Tape`・`ResidentTensor` の newtype と同じ先例） | 型の同一性が変わる。`&Tape` を取らない 4 メソッドと `Debug` の再委譲が要り、`Send`／`Sync` の維持確認も要る（未実測）。内部型と混用する facade 内テストの書き換えが要る。api-compat §8 では破壊的 |
| B（推奨） | 型とシグネチャは変えず、rustdoc とプローブで補う。autodiff 側の `DeviceParamStore` の型 doc に「facade（`fandhe_ai`）からの呼び方」節（§10.1 の対応表）を置き、`&Tape` を取る各メソッドの doc に「この `Tape` は内部クレートの型で `fandhe_ai::Tape` とは別」と書いたうえで、案内先は §10.1 の分類に従いメソッドごとに指定する（一律に `fandhe_ai::Tape::…` とは書かない）。1 対 1 の委譲があるものは対応する `Tape::*`、`read_train_step_loss` は `ResidentLoss::read`、`new` は `Sequential::init_device_param_store*`、`Sequential` 経由の間接入口だけのものはその `Sequential` のメソッド、入口がないもの（論点 10）は「facade では未サポート」と書く | 該当なし（doc とテストだけ。api-compat §12.2 (c) に従い公開名は増減しない。§10.3）。型の同一性を保つ。再エクスポートは inline 表示されるため docs.rs の fandhe-ai にも出る見込み（未実測。#4354 で `cargo doc` で確認） | 公開シグネチャ上の `&Tape` は残る（受入基準 3 は字義どおりには満たせない。§10.3） |
| C | autodiff の `tape` 引数を、facade が実装できる公開 trait でジェネリック化 | 型は 1 つのまま | 不採用。内部 trait が公開シグネチャに残り受入基準 3 に逆行する。crate をまたぐと seal できない。既存シグネチャの変更（関数ポインタへの強制・型推論）になる |
| D | 同名メソッドの拡張 trait | なし | 不成立（§10.1） |
| E | `fandhe_ai::Tape` に `Deref<Target = 内部 Tape>` を実装 | 型が通る | 不採用。内部 `Tape` の全メソッドが facade の型から到達可能になり、REQ-12 の newtype の目的を壊す |

### 10.3 推奨・SemVer・`api_surface.rs`

- 推奨: **案 B**。api-compat §3.1／§8 の「追加のみに寄せられない設計は実装せず所有者へ戻す」に従う。facade だけを使う利用者には既存の委譲で常駐更新経路がすべて使える（受入基準 1 は既存の入口で満たされる）
- 受入基準 3 は案 B では字義どおりには満たせない。案 B で固定できるのは facade 自身が定義する公開シグネチャ（`impl Tape` の委譲群・`Sequential::init_device_param_store*`・`ResidentLoss::read`・`distributed::step_*`）であり、再エクスポート型のメソッドに内部 `Tape` が現れることは既知の制限として残る。完全な除去には案 A が要る。この範囲の解釈が論点 9
- 入口がない 3 メソッド（論点 10）は、新しい入口を足さず、facade からは未サポートと rustdoc に書くことを推奨する
- SemVer: 案 B は該当なし（doc とテストだけ）。案 A は破壊的で承認要（`BREAKING CHANGE:`・0.16.0 移行ノート）
- `api_surface.rs`（案 B）
  - 正のプローブ: facade のパスだけを使い、各 `Tape::*_device_param_store*` 委譲を関数ポインタへ強制する。`fn(&fandhe_ai::Tape, &mut fandhe_ai::DeviceParamStore, &fandhe_ai::Gradients, …) -> Result<…>` の型例は optimizer の step 系にのみ当てはまり、ほかの委譲は個別の引数・戻り値シグネチャを固定する（例: `backward_device_param_store` は `&Var<'_>` と `&DeviceParamStore` を取り、`sync_device_param_store_to_host` は `&DeviceParamStore` のみを取る。実際の型は #4354 で実装から確認して委譲ごとに書く）
  - facade `src` の `pub fn` シグネチャに `fandhe_ai_autodiff::Tape`（別名経由を含む）が現れないことをソース走査で固定する。既存の `facade_does_not_reexport_tape_or_backend_ops` の範囲を #4354 で確認し、足りなければ拡張する。スキャナには検出例・非検出例の自己テストを付ける
  - rustdoc の doctest で正しい呼び方を示す（CPU）。実行可能な例は facade 側（`Sequential::init_device_param_store` など facade 自身が定義する公開入口の rustdoc）に置く。autodiff は facade に依存しないため、autodiff 側の型 doc に書いた例は autodiff 側でコンパイルされ `fandhe_ai::Tape` を使えない。autodiff 側の型 doc は文章で案内し、facade 側の例へのリンクだけを置く。`init_device_param_store`→forward→`backward_device_param_store`→`step_device_param_store_adam`→`sync_device_param_store_to_host` を行い、同期で取得した重みの個数・形状・値を、同じ既知の入力から独立に（ストアや委譲を経由せず手計算または別実装で）求めた期待値と比較して assert する。固定値を返す同期を検出するため、同じストアについて更新前（初期値の同期）と Adam 1 ステップ後の両方の同期結果を、それぞれ独立に求めた期待値と比較する（更新前と更新後で期待値が異なること、および更新後の値が入力に依存することを示すため、期待値の異なる入力をもう 1 組使った例も添える。初期値と異なるだけの検査や、1 組の入力の更新後の結果だけの比較では、同期が固定テンソルや空の `Vec` を返しても通るため使わない）

## 11. #4355 `OnnxModel` の入出力名

### 11.1 現状

- `OnnxModel` は private の `graph: Graph` を持ち、`#[derive(Debug)]` だけ。公開メソッドは `from_bytes`・`from_path`・`from_path_with_limits`・`from_sequential`・`run`・`to_bytes`・`to_path`・`bind_autograd` で、入出力名を調べる手段がない
- 内部の `Graph`（`crates/onnx-interop/src/onnx/graph.rs`）は `inputs: Vec<String>`・`outputs: Vec<String>` を `GraphProto.input`／`output` の宣言順のまま持つ。持つのは名前だけで shape・dtype は持たない
- `ValueInfoProto`（`proto.rs`）は `name` だけを decode し、`TypeProto` は意図的に未定義。export（`export.rs`）もグラフ入出力を名前だけの `ValueInfoProto` で書き、`value_info` は常に空。よって `from_sequential` で作ったモデルや re-import したモデルには shape／dtype の情報がそもそもなく、外部ファイルの情報も現状は捨てている。issue の「分かる範囲で」は、現状の decode では名前以外は何も分からないことを意味する
- `from_sequential` の入出力名は `"input"`／`"output"`
- `run`（`interp.rs::run_impl`）の feed 検査: 同名の initializer を持たない `graph.inputs` は必須で、欠けると `MissingFeed`。`inputs` にも initializer にもない名前は `UnknownFeed`。pre-IR-4 のモデルでは `graph.inputs` に initializer 名が含まれうる。それは上書き可能な任意の feed になる
- `api_surface.rs` の `scan_unapproved_onnx_pub_items` は名前ベースの `ALLOWED_PUB_ITEMS`（20 件）で公開面を固定し、正例テスト `approved_onnx_surface_yields_no_offenses` が 20 件を確かめる。`FORBIDDEN_INTERNAL_TYPE_SUBSTRINGS` は `onnx::graph::Graph` 等のシグネチャ混入を検出する

### 11.2 案

| 案 | 内容 | 利点 | 欠点・影響 |
|----|------|------|-----------|
| A（推奨） | 名前だけを返す 2 メソッドを足す: `OnnxModel::input_names(&self) -> Vec<&str>`（`run` が必須とする feed、すなわち同名の initializer を持たないグラフ入力を `GraphProto.input` の宣言順で返す）・`OnnxModel::output_names(&self) -> Vec<&str>`（`GraphProto.output` の宣言順。`run` の戻り値のキー集合と一致） | 追加のみ。新しいパースを足さない。`run` に渡す feed を名前だけで組める | shape／dtype は出さない |
| A' | 戻り値を `&[String]` にする | 出力側はゼロコピー | 不採用。入力側は initializer を除外するため借用スライスで返せず、内部の保持形が公開面に固定される |
| B | 情報型 `#[non_exhaustive] struct OnnxIoInfo`（名前・`Option` の shape／dtype）を返す `inputs()`／`outputs()` | 将来の拡張に向く | `TypeProto`（`elem_type`・`shape.dim` の `dim_value`／`dim_param`）の decode が要り、長さ・ネスト・`dim` 数の上限と先行検証が要る（A03）。`from_sequential` と re-import では常に `None`。別名の入口として後から追加のみで足せるため今は採らない |
| C | 全グラフ入力（initializer と同名のものを含む）を返す | 実装が単純 | pre-IR-4 のモデルで必須でない名前が混ざる。上書き可能な initializer の列挙が要るなら別メソッドにする（今回は足さない） |
| D | 対象外（rustdoc に `from_sequential` の固定名を書くだけ） | 公開面が増えない | 外部 ONNX ファイルの名前を調べる手段が残らない |

参考: ONNX Runtime も必須入力と上書き可能な initializer を分けている（#4355 では公式ドキュメントでの確認を行っておらず、未確認のまま。本決定は ORT の挙動に依存しない）。

### 11.3 推奨・意味・SemVer・`api_surface.rs`

- 推奨: **案 A**。名前だけにし、shape／dtype は今回出さない。将来 B を別名で足しても破壊的にならない
- 意味の契約: 返す順は宣言順で保証する。名前は decode 時のまま返す（正規化しない）。空の出力が許されるかは `build_graph` の検証に従う（#4355 で確認: 出力 0 個のモデルは受理され、`output_names` は空の `Vec`。`tests/interop_onnx_io_names.rs` の t8 で固定）。`bind_autograd`／`OnnxAutogradGraph` には適用しない
- SemVer: 追加のみ（inherent メソッド 2 本。フィールドと derive は不変）
- `api_surface.rs`: `("fn", "input_names")`・`("fn", "output_names")` は `OnnxModel` の inherent impl の中だけで許可して承認範囲を 20 件から 22 件にし（別の型の impl やモジュール直下の同名 `pub fn` は拒否する負例テストを足す）、正例テスト `approved_onnx_surface_yields_no_offenses` の合成ソースと doc コメントの件数を更新する。新名が `FORBIDDEN_INTERNAL_TYPE_SUBSTRINGS` と衝突しないことを確かめ、`fn(&OnnxModel) -> Vec<&str>` 型の関数ポインタでシグネチャをプローブする
- rustdoc: #4345 の compat モジュールの流れの doc に、入出力名の取得を追記する（#4355 の受入基準）

## 12. 保守・運用チェックリスト（イシュー #4349。#4354・#4355 分）

### 12.1 公開形

- §10・§11 を参照する。配置は `fandhe_ai::DeviceParamStore`（autodiff 側の doc）と `fandhe_ai::interop::onnx::OnnxModel`。否定ガードの反転対象はなし

### 12.2 rustdoc と doctest の例

- #4354: §10.3 の doctest。#4355: `from_sequential`→`to_bytes`→`from_bytes`→名前で feed を組んで `run` する例を、#4345 の流れの doc に追記する。`compile_fail` に頼らない

### 12.3 エラー型

- variant の追加なし

### 12.4 テスト計画

すべて CI（ubuntu-latest）で動く。実機の列は該当なし。期待値は実装から独立に導き、何もしない実装で落ちるケースを含める。

| 受け入れ基準 | テスト | 区分 |
|--------------|--------|------|
| #4354（案 B） | facade のパスだけを使った委譲の関数ポインタ型プローブ。facade `src` の公開シグネチャに内部 `Tape` が現れないことのソース走査と、その自己テスト（違反を含む合成ソースで検出し、別名 `use` 経由も検出する）。doctest で、同期で取得した重みの個数・形状・値を、更新前と更新後の両方で、また期待値の異なる入力 2 組で、既知の入力から独立に求めた期待値と比較する（固定テンソル・空の `Vec`・何もしない委譲のいずれでも落ちる） | CI |
| #4355 名前の取得 | `from_sequential` のモデルで `input_names() == ["input"]`・`output_names() == ["output"]`（期待値は export の既知の名前から独立に置く）。`crates/onnx-interop/tests/fixtures/` の既存 ONNX で、名前が fixture の manifest か生成スクリプトに記録された名前と一致すること（記録がなければ独立した手段で得た期待値を #4355 が置く）。返した名前だけで feed を組んだ `run` が成功し、戻り値のキー集合が `output_names()` と一致すること（空を返す実装や順序を逆にする実装で落ちる）。initializer と同名のグラフ入力を持つモデルで、その名前が facade の `OnnxModel::input_names` に含まれず宣言順が保たれること（onnx-interop 単体テストでは facade のメソッドを検証できないため、既存 fixture がなければ該当のテスト用 ONNX を生成または追加し、facade 側のテストで読み込んで確認する）（全入力を返す実装で落ちる）。複数の入力・出力を持つモデルで宣言順どおりであること。出力の宣言順は順序付きで検証する: 辞書順と異なる順で複数の出力を宣言し、かつ initializer を除いた後も辞書順と異なる順の必須入力が複数残るモデル（辞書順に宣言した fixture だけでは、誤って並べ替える実装が通るため）を使い、`output_names()` と `input_names()` の戻り値を、それぞれ宣言順とは独立に書いた期待配列と順序付きで比べる（`run` の戻り値のキー集合の比較は出力名の集合の整合確認に使い、順序の検証には使わない。集合比較だけでは逆順の `output_names()` も通るため） | CI |

### 12.5 数値契約

- 該当なし

### 12.6 互換への影響

- §7.6 に追記済み。0.16.0 の移行ノートは、#4355 案 A を採れば「追加した API」欄に載る。#4354 案 B で載せるものはない

### 12.7 適用記録・索引・追跡表

- `docs/README.md` は更新済み。`docs/compat-api-scope.md` §5 に公開形の記録を追加済み（承認済み・2026-11-22）。適用記録は各実装 issue が追記する。公開状態: 未公開
- #4354 は記入済み（`docs/compat-api-scope.md` §5）。§10.1 の対応表と autodiff 側 rustdoc の案内先にずれはなかった。§10.1 で未実測としていた 2 点の実測結果（base `b559fd513`）: `fandhe_ai::DeviceParamStore` は `Send` でも `Sync` でもない（`Cell`／`RefCell` と `dyn BufferHandle` を含むため。案 A の判断材料としての記録で、auto trait の assert は足していない）。`cargo doc -p fandhe-ai --no-deps` の `struct.DeviceParamStore.html` に、再エクスポートが inline 表示され、型 doc の新しい節と各メソッドの注記が含まれることを確認した
- #4354 の走査の契約（承認: PR #4438 の縮小方針の所有者承認、2026-11-23）: 別名は同一ファイルに直接書かれた `use` 別名（`use fandhe_ai_autodiff::Tape as X;`・波括弧の形・別名なしの import）まで検出し、その他（再インポート・モジュール別名・cfg で分かれた宣言・マクロ生成・ローカル項目など）は走査の契約の対象外でレビューで担保する。§10.3・§12.4 の文面は元の決定のまま
- #4356 での走査の契約の変更: ブロックコメント・raw string の中の例は無視する（既存の `strip_comments_and_literals` を通す）。直前がちょうど `crate::` の `Tape` は公開 newtype に一意に決まるため検出しない。パス・`use` 途中の空白・改行（rustfmt が直すため CI を通ったソースには現れない）と const ジェネリックの波括弧より後ろはレビューで担保し、別スコープの import と同名の無修飾・`super::` 修飾の `Tape` は過検出しうる（fail-closed）と契約に明記した。結合テストは `crates/facade/tests/handson_usability_flow.rs`。
- 適用記録（#4355）: 記入済み（`docs/compat-api-scope.md` §5・`docs/migration/0.16.0.md`）。スキャナは `OnnxModel` の inherent impl 限定の許可（22 件）を追加し、負例（別型の impl・モジュール直下・trait impl）を足した

### 12.8 ベンチと性能

- 既定経路への影響なし。`input_names`／`output_names` は呼ばれたときだけ確保する。前後比較は不要

### 12.9 依存の追加

- 依存追加なし。新規 `unsafe` なし

## 13. セキュリティ観点（#4354・#4355）

- A03: #4355 の推奨案は新しい protobuf decode を足さない。名前は既存の decode と検証を経た文字列を借用で返すだけで、連結もシェル展開もしない。案 B の `TypeProto` decode は上限と先行検証が要る別判断であり、今回採らない理由の 1 つである
- A04／REQ-12: #4354 の推奨案は `fandhe_ai::Tape` の newtype 境界（内部 `Tape` を出さない）を維持する。案 E（`Deref`）を採らない理由でもある
- 本節の内容に秘密情報・実機ホスト名・個人のパスを書かない
