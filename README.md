# fandhe-ai

Rust 製 AI/ML ライブラリです。Burn 等の既存フレームワークに依存せず、テンソル・
autodiff・演算グラフ／カーネル融合機構・計算カーネル・バックエンド抽象層を
**完全自作コア**として実装しています。

*A from-scratch Rust AI/ML library — no Burn/candle/tch dependency. See the
[Getting Started](#最小コード例) section below for install & a minimal example.*

## ドキュメント

利用者向けドキュメントサイト（GitHub Pages）は公開済みです。

- https://fandhe-ai.github.io/fandhe-ai/

ローカルでビルドして確認する場合は次のコマンドを実行してください。

```bash
cargo run -p docs-site -- --out dist/
```

生成物は `dist/index.html` から閲覧できます。ビルドには内部リンク検証（linkcheck）が
内蔵されており、リンク切れを検出した場合は非 0 終了します。コンテンツの正は
`site/` 配下、サイト構成は `site/nav.toml` です。

## インストール

本ライブラリは Rust の `stable` チャンネルを前提としています（リポジトリ直下の
[`rust-toolchain.toml`](./rust-toolchain.toml) が単一真実源です）。crates.io（v0.18.0・
2026-12-11 公開済み）から利用できます。

```toml
[dependencies]
fandhe-ai = "0.18.0"
```

公開ドキュメントは以下のとおりです。

- https://docs.rs/fandhe-ai

開発版（main）を試す場合は、submodule なしで clone して path 依存で参照します。

```bash
# --recurse-submodules は付けない（docs/spec は非公開 submodule のため不要）
git clone https://github.com/Fandhe-AI/fandhe-ai.git
```

```toml
[dependencies]
fandhe-ai = { path = "<clone 先>/crates/facade" }
```

> **注意**: `fandhe-ai = { git = "https://github.com/Fandhe-AI/fandhe-ai" }` は使えません。
> cargo は git 依存の submodule も再帰取得し、非公開の `docs/spec` を取得できない環境では
> `failed to update submodule docs/spec` で依存解決に失敗します。
>
> main の `Cargo.toml` の版は次の公開まで直前の公開版（現在 0.18.0）のままです。cargo の出力が
> `fandhe-ai v0.18.0` でも crates.io の 0.18.0 とは中身が異なり、main には
> 公開版にない API が含まれることがあります。

利用者が直接依存すべきクレートは `fandhe-ai` だけです。`fandhe-ai-tensor-core`・
`fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・`fandhe-ai-backend-cuda`・
`fandhe-ai-backend-metal` は内部クレートであり、直接の依存・利用はサポート対象外
です（下記「クレート構成」参照）。

## 最小コード例

`compat::array`（numpy `np.array` 慣習のテンソル生成）と `compat::Sequential`
（Keras `Sequential` 慣習のレイヤー積み上げ）を使うと、数行でモデルを組み立てて
推論できます。以下は
[`crates/facade/examples/getting_started.rs`](crates/facade/examples/getting_started.rs)
（`cargo run -p fandhe-ai --example getting_started` で実行確認済み）と同一のコードです。

```rust
use fandhe_ai::compat::{Sequential, array};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = array(vec![
        vec![0.1_f32, 0.2, 0.3, 0.4],
        vec![0.5_f32, 0.6, 0.7, 0.8],
    ])?;

    let model = Sequential::new()
        .add_linear(4, 8, /* seed = */ 42)?
        .add_relu()
        .add_linear(8, 2, /* seed = */ 43)?;

    let output = model.predict(&input)?;

    println!("output shape: {:?}", output.shape());
    Ok(())
}
```

実行コマンドと期待出力:

```bash
cargo run -p fandhe-ai --example getting_started
# => output shape: [2, 2]
```

学習ループ（`compile` → `fit` → `evaluate` → `predict`）を通す MNIST 形式の example もあります。
既定では 784 次元・10 クラスの**合成データ**を使うため、データのネットワーク取得は不要です
（[`crates/facade/examples/mnist_mlp.rs`](crates/facade/examples/mnist_mlp.rs)）。
学習後に保存先ディレクトリへ `save_model` → `load_model` し、保存前後の `predict` 出力が bit 一致することまで確認します。

```bash
cargo run -p fandhe-ai --example mnist_mlp --release
```

保存先は `--save-dir <DIR>` で指定し、省略時はカレントディレクトリ直下の `mnist_mlp_model` です。
保存先は**まだ存在しないパス**に限り、example は最終成分だけを新規作成します（親ディレクトリは作りません）。
既に何かがある場合（空のディレクトリ・ファイル・シンボリックリンクを含む）は、既存のファイルへ書かず何も削除せずに非 0 終了します。
保存したモデルは終了後も残るため、同じ保存先で再実行するときは削除するか別の `--save-dir` を指定してください（保存・読み込みが途中で失敗した場合も、作成した保存先は残ります）。
保存先とその祖先は、IDX ディレクトリと同じく利用者が管理する信頼できるローカルのものを前提とします。他ユーザーが書き込める共有ディレクトリ（`/tmp` 等）やその配下は指定せず、既定値を使う場合もそうしたディレクトリをカレントにして実行しないでください（保存中の別プロセスによる差し替えは防ぎません）。

```bash
cargo run -p fandhe-ai --example mnist_mlp --release -- --save-dir '/path/to/new-model-dir'   # まだ存在しないパスに置換する（親は既存であること）
```

展開済みの MNIST の IDX ファイルを置いたディレクトリを引数に渡すと、実データで学習できます（`--save-dir` と併用できます）
（取得・sha256 照合・`gunzip` での展開は利用者側の責務です。詳細は example 冒頭のコメント）。
入力ディレクトリは利用者が管理する信頼できるローカルのものを前提とします（通常ファイル以外や不正な IDX は入力エラーで非 0 終了しますが、読み込み中の別プロセスによる差し替えは防ぎません）。入力が正しくても、
テスト精度が 0.5 以下、または最終 epoch の loss が初回より低くない場合は、学習結果の健全性検査で非 0 終了します。

```bash
cargo run -p fandhe-ai --example mnist_mlp --release -- '/path/to/mnist-idx'   # 実際の IDX ディレクトリのパスに置換する（引用符で囲む）
```

終了コード 0 になるのは、`load_model` の対応環境（Linux x86_64／aarch64 と macOS）で学習・保存・読み込み・出力一致の確認がすべて成功した場合に限ります。それ以外の環境では起動直後（データ読み込み・学習・保存先の作成の前）に非 0 終了します。

## クレート構成とサポート境界

内部は複数のクレートに分かれていますが、利用者が直接触れるのは `fandhe-ai`
クレートだけです。

| クレート | 役割 |
|---|---|
| `fandhe-ai` | **唯一のサポートされる公開 API 面**。composition root（`tape()`／`tape_for(Device)`）・compat 公開面（`compat::array`／`compat::Sequential`）・`optim`（`Sgd`／`AdamW` 等）・デバイス常駐更新経路（`DeviceParamStore`／`Tape::step_device_param_store`）・デバイスメモリプールの明示解放・統計（`release_cached_memory(Device)`／`memory_pool_stats(Device)`）の 5 つを確定入口として提供します（[`docs/compat-api-scope.md`](docs/compat-api-scope.md) §0） |
| `fandhe-ai-tensor-core`・`fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・`fandhe-ai-backend-cuda`・`fandhe-ai-backend-metal` | 内部クレート。直接利用はサポート対象外です |

上記 6 クレートと、下記の `fandhe-ai-onnx-interop`・`fandhe-ai-hf-hub`・`fandhe-ai-backend-rocm` の計 9 クレートを crates.io に公開しています（[`docs/crates-io-naming-decision.md`](docs/crates-io-naming-decision.md)）。
`fandhe-ai-hf-hub`・`fandhe-ai-backend-rocm` は v0.14.0（2026-11-05）で初回公開しました。
ディレクトリ名（`crates/tensor-core` 等）はリネーム前のまま維持しており、
`[package] name`（crates.io 公開名）のみ `fandhe-ai` prefix 付きへ変更しています。
相互運用（ONNX／safetensors）を担う `fandhe-ai-onnx-interop`（`crates/onnx-interop`）は
v0.10.0（2026-10-03）から 7 クレート目として crates.io に公開しています。
ONNX import／export は `fandhe_ai::interop::onnx`（`OnnxModel`／
`OnnxValue`／`OnnxError`・`OnnxModel::{from_bytes, from_path, run,
to_bytes, to_path, from_sequential}`・`OnnxExportOptions`）として
`fandhe-ai` から公開済みです。export には、import したモデルの書き出しと、
`compat::Sequential` からの書き出し（`from_sequential` でモデルを作り、`to_bytes`／`to_path` で
書き出す。対応層は 9 種。`Transpose` はランクが先行層から確定する場合のみ）の
2 つがあります。export した ONNX は、中間値の `value_info` が空で、グラフの入出力の `ValueInfoProto` にも名前だけで `TypeProto`（型・形状）を持たないため、`onnx.checker` 等の外部ツールによる厳密な妥当性検証は保証しません。また `OnnxExportOptions` の opset 指定は宣言値の設定だけでバージョン変換は行わず、ノードの入力・属性はそのまま複製します（例: `axes` 属性を持つ opset 12 の `Unsqueeze` を既定設定で書き出すと、opset 17 宣言と旧形式ノードが混在します）。指定先の opset の仕様に既存ノードが適合している必要があります。import したモデルの再エクスポートは、元の `opset_import`／`ir_version` を保持せず `OnnxExportOptions`（既定 `opset_version=17`）の値で出力するため、元の opset に合わせたい場合は明示指定してください。safetensors の save／load も
`fandhe_ai::interop::safetensors`（`save_safetensors_f32`／
`load_safetensors_f32` とその `_to_bytes`／`_from_bytes` 版、多 dtype 版の
`*_typed`、`LoadError`／`SaveError` など）から使えます。
`compat::Sequential::state_dict`／`load_state_dict` と組み合わせると、f32 の
save／load 往復に限り bit 完全一致で往復できます（`docs/facade-safetensors-exposure-decision.md` §11）。
BF16 等の型変換を伴う保存・読み込み経路は丸めで元の f32 ビット列が変わり得るため、
この保証の対象外です。

このほか、自己修復ループ（`guardrail`・`self-repair`）・ベンチ計測（`bench-harness`）・
ドキュメントサイト生成（`docs-site`）や HF Hub 連携の補助（`hf-hub`。v0.14.0 で crates.io へ初回公開）・ROCm バックエンドの雛形（`backend-rocm`。HIP を実行時に動的ロードする。v0.14.0 で crates.io へ初回公開。ROCm 実機 parity は未実測のまま所有者判断で公開）を担う内部クレートがあります。
compat API のサポート境界の詳細は [`docs/compat-api-scope.md`](docs/compat-api-scope.md) を参照してください。

## バックエンド

バックエンド切替は feature フラグを使わない **cfg ベース**です。CPU は常に利用
可能な既定バックエンドで、CUDA・Metal は実行時にデバイスの存在を検証し、利用
できない場合はエラーを返します（自動フォールバックはしません）。バックエンド
間の数値一致は「相対誤差 1e-3 未満または絶対誤差 1e-5 未満」の複合判定で担保
します（詳細 → [`docs/backend-switching-design.md`](docs/backend-switching-design.md)）。

Metal バインディングは `objc2-metal` 直接（`wgpu` 不採用: 直接比 約 2.3 倍実測・
PoC-v2-4。詳細 → [`docs/backend-metal-wgpu-decision.md`](docs/backend-metal-wgpu-decision.md)）。

## ステータス

- **crates.io 公開済み**: 初回公開 v0.3.0（6 クレート: `fandhe-ai`・
  `fandhe-ai-tensor-core`・`fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・
  `fandhe-ai-backend-cuda`・`fandhe-ai-backend-metal`）を 2026-08-23 に、
  最新 v0.18.0（9 クレート）を 2026-12-12 に、v0.14.0（`fandhe-ai-hf-hub`・`fandhe-ai-backend-rocm` は初回公開）を 2026-11-05 に公開済み（公開履歴の正は [`docs/crates-io-publishing-order.md`](docs/crates-io-publishing-order.md) §10）
- **ドキュメントサイト公開済み**: https://fandhe-ai.github.io/fandhe-ai/
- **実装の進行状況**: コア（テンソル・autodiff・演算グラフ／カーネル融合機構）・
  3 バックエンド（CPU／CUDA／Metal）の実装と性能実測を継続中

## 開発（コントリビュータ向け）

以下はライブラリを clone してコントリビュートする開発者向けの情報です（利用者は上記の
「インストール」「最小コード例」だけで十分です）。

- 依存は許容 12 区分のみを `=x.y.z` 完全固定で管理する。本体 workspace の直接依存として許容するのは第 1〜8 区分・第 10〜12 区分の 11 区分で、うち第 1〜8 区分（`cudarc`／`objc2` 系／`safetensors`／`prost`／`serde` 系／`rayon`／`half`／`criterion`）は本体 workspace ルート `Cargo.toml` の `[workspace.dependencies]` に一元定義済み。第 10 区分の `libc`〈`cfg(unix)` 限定〉は本体 workspace の直接依存として追加する場合も同じくルート `Cargo.toml` で完全固定する（実追加は PR #2348。用途は facade のキャッシュ書き込みへも拡張〈#3124〉）。第 11 区分の `ureq`〈`native-tls`＋`vendored`・`cfg(unix)` 限定・HTTPS 取得用途限定。#3124〉もルート `Cargo.toml` で完全固定する。第 12 区分の `libloading`〈HIP／HIPRTC の動的ロード用途限定・`backend-rocm` のみ・無条件依存。#3154〉もルート `Cargo.toml` で完全固定する。第 9 区分（`matrixmultiply`／`gemm`。OSS GEMM ベンチ比較対象）は `scripts/bench/oss-gemm-compare/`（独立 Cargo プロジェクト）限定で本体 workspace への混入を禁止する（詳細 → [`.claude/rules/deps-policy.md`](.claude/rules/deps-policy.md)）
- 依存禁止リスト（`burn` 系一式・`cubecl`・`candle`・`tch`・`ndarray`）を CI で機械検査

### 依存追加・更新フロー

依存の追加・更新は必ずユーザー承認を経て行う（`.claude/rules/deps-policy.md`）。承認後の実施手順:

1. **判断理由の記録**: 許容依存 12 区分（`.claude/rules/deps-policy.md`）に列挙されていないクレートを追加する場合（新しい区分を設ける場合を含む）、および既存区分へ新たなクレートを加える場合のいずれも、判断軸 a〜e（数値意味論か境界層か／AI 保守ガードレール対象か／自作コスト対差別化価値／unsafe・FFI 面積／ライセンス適合。`docs/spec/01-brainstorm.md` の「v2 自作範囲の境界定義」節）に基づく判断理由を PR 本文・コミットメッセージに記録する
2. **バージョン固定**: `Cargo.toml` で `=x.y.z` 完全固定とし、`Cargo.lock` を同一コミットでコミットする
3. **`docs/license-matrix.md` の同時更新**: 新規・更新する依存のライセンスを確認し、`docs/license-matrix.md`（未作成の場合は同一 PR で作成）を更新する。MPL-2.0 等コピーレフトの推移的混入は推定で記述せず、有効化しうる feature 組合せごとの `cargo tree` 実測で個別に適合確認する
4. **CI 検査の確認**: `deps-forbidden` ジョブ（禁止リストの `Cargo.lock` 機械検査）・`deny` ジョブ（`deny.toml` によるライセンス監査）が green であることを確認する

## 開発環境セットアップ

### ビルド要件（Linux）

`ureq`（`native-tls`＋`vendored`。#3124）が OpenSSL をソースから静的に同梱するため、Linux では `perl`・`make`・C ツールチェーンが必要です（`libssl-dev` は不要。debug ビルドで +21〜42 秒）。macOS は `security-framework` 経路でこの要件はなく、Windows の依存ツリーには入りません。開発コンテナ（`Dockerfile`）は導入済みです。

### クローンと初期化

仕様書が `docs/spec/` にサブモジュールとして取り込まれているため、
クローン時に `--recurse-submodules` を指定してください。

```bash
git clone --recurse-submodules git@github.com:Fandhe-AI/fandhe-ai.git
cd fandhe-ai
```

既存クローンがある場合は以下で初期化してください。

```bash
git submodule update --init
```

### 最短セットアップ

ローカル開発環境の構築は `make setup` で行います。サブモジュール取得 → rustup（`stable` の導入。rustfmt / clippy は `rust-toolchain.toml` の components で同期）→ lefthook（git hooks）の順に一括構築します。

```bash
make setup
```

その後、以下で基本的なチェック（ビルド・テスト・整形・lint）を実行できます。

```bash
cargo build --workspace
make test
make fmt
make lint
```

全ターゲット一覧は `make help` で確認してください。

仕様書 submodule は private リポジトリのため、アクセス権のない環境では submodule 取得ステップが失敗します。この場合も `docs/spec` 抜き（空ディレクトリ）で `cargo build --workspace`・`cargo test --workspace`（`#[ignore]` を除く通常テスト）は成立することを実測確認済みです（#463）。docs/spec 配下のファイル読み取りに依存するテストは 3 件のみで、いずれも `#[ignore]` により通常実行から分離されています（`crates/autodiff/tests/poc_v2_2_parity.rs`・`crates/backend-cpu/tests/gemm_parity.rs`・`crates/tensor-core/tests/poc_v2_1_parity.rs`）。submodule 未取得の環境でこれら 3 件を `--ignored` 指定で実行すると、evidence ファイルを読めない旨のエラーで失敗することを実測確認済みです。

ビルド成果物（`target/`）は数十 GB に膨らみやすいため、ルート `Cargo.toml` の `[profile.dev.package."*"]` で依存クレート（workspace 外）のデバッグ情報を行番号のみにしています（`dev`・`test` に効き、本リポのクレートは full debuginfo のままです。panic 位置・バックトレースの行番号は残り、デバッガで依存の変数・型を見られなくなるだけです）。溜まった古い成果物は `cargo install cargo-sweep` のうえ `cargo sweep --time 14`（14 日以上使われていない成果物を削除）や `cargo sweep --installed`（rustup に現存しないツールチェーンでビルドした成果物を削除）で消せます。

### Make ターゲット

Makefile は薄い入口で、処理の定義は `scripts/*.sh` にあります（Make を使わない場合の同等コマンドは `scripts/help.sh`）。ターゲットの追加・変更時の手順は [`.claude/rules/makefile.md`](.claude/rules/makefile.md)、設計指針は make skill（`.claude/skills/make`）を参照してください。

| ターゲット | 内容 |
|-----------|------|
| `make setup` | 開発環境の一括構築（submodule・rustup・lefthook） |
| `make fmt` / `make fmt-check` | 整形 / 整形差分の検出 |
| `make lint` | `cargo clippy -D warnings` |
| `make test` | `cargo test`（実機依存の `#[ignore]` テストは除く） |
| `make test-ignored` | 実機（Metal / CUDA）専用の `#[ignore]` 分離テスト |
| `make test-ignored-cuda` | CUDA 実機専用: `backend-cuda` の `#[ignore]` 分離テストのみ実行（TASK-1.7e・#36） |
| `make test-ignored-metal` | Metal 実機専用: `backend-metal` の `#[ignore]` 分離テストのみ実行・release（TASK-1.8e・#42） |
| `make test-ignored-metal-facade` | Metal 実機専用: facade（`fandhe-ai`）の `DeviceParamStore` 契約 `#[ignore]` テストのみ実行・release（イシュー #1898） |
| `make deny` | `cargo deny --locked check advisories bans licenses sources`（依存の脆弱性・重複・ライセンス・取得元監査〈#353〉。`cargo-deny` 未導入なら自動導入） |
| `make deps-forbidden` | 依存禁止リスト（burn 系等）の混入検査・テスト fixture の `Cargo.lock` の版ずれ検査 |
| `make ci` | CI（`.github/workflows/ci.yml`）と同一チェックの一括実行 |

`Cargo.toml`（TASK-1.1）・`deny.toml`（TASK-1.3）はいずれも追加済みのため cargo 系ターゲットは deny を含め全て実行されます。detect ガード（`HAS_CARGO`／`HAS_DENY` 判定）は、CI の detect ステップと同一の冪等セルフヒール方針（`.claude/rules/ci.md`）のフェイルセーフとして残置しています。`cargo-deny` サブコマンドは `make setup` の対象外ですが、`make deny`（`make ci` 経由も含む）実行時に未導入なら `cargo install cargo-deny --locked` で自動導入するため（CI の `deny` ジョブと同一の冪等セルフヒール方針）、クリーンなホスト環境でも追加手順なしで実行できます。開発コンテナ（後述）にはビルド時に導入済みです。

## Docker 開発環境

ホスト環境（macOS / Linux・aarch64 / amd64）に依存せずビルド・テスト・lint を実行できます。

```bash
make docker-build   # 開発コンテナイメージをビルド
make docker-shell   # 開発コンテナのシェルに入る
make docker-ci      # コンテナ内で make ci を実行（環境非依存の検証）
```

コンテナ内で使えるのは CPU（rayon）バックエンドのみです。Metal はホスト macOS 直接実行、CUDA は実機（DGX Spark GB10 等）で実行します（`cudarc` の動的ロード方式のため、CUDA バックエンドの「ビルド」は CUDA toolkit 無しのコンテナでも成立します）。

## 実機テスト（CUDA / Metal）

### CUDA 実機での `#[ignore]` テスト実行

`backend-cuda` の実機依存テスト（形状網羅・K=4096 ストレス・性能比較・デバイスメタデータ肯定的検証等）は通常 CI（GitHub ホステッド `ubuntu-latest`・CUDA toolkit 非搭載。方針は [`.claude/rules/ci.md`](.claude/rules/ci.md)）では `#[ignore]` により除外されます。CUDA ドライバ搭載の実機（DGX Spark GB10 等）で以下を実行してください（TASK-1.7e・#36）。

```bash
make test-ignored-cuda   # backend-cuda に限定した #[ignore] テスト実行（release）
# 相当コマンド:
cargo test -p fandhe-ai-backend-cuda --release -- --ignored --nocapture
```

`backend-cuda` 以外を含む全 `#[ignore]` テスト（Metal 実機分も含む）をまとめて実行したい場合は `make test-ignored`（`cargo test --workspace -- --ignored --nocapture`）を使ってください。

Tensor Core（WMMA TF32／f16）経路の TFLOPS 実測・複合判定通過の記録手順・記録テンプレートは [`docs/perf/cuda-tensor-core-measurement.md`](docs/perf/cuda-tensor-core-measurement.md) を参照してください（TASK-11.1e・#64）。

### Metal 実機での `#[ignore]` テスト実行

`backend-metal` の実機依存テスト（デバイス・バッファ基盤・naive/tiled/simdgroup GEMM の CPU 参照実装との数値一致・CPU-Metal ペア回帰等）は通常 CI（GitHub ホステッド・Linux）では `cfg(target_os = "macos")` と `#[ignore]` の二重分離により除外されます。Apple Silicon 実機で以下を実行してください（TASK-1.8e・#42。詳細手順・テスト一覧は [`docs/backend-metal-real-device-testing.md`](docs/backend-metal-real-device-testing.md) を参照）。

```bash
make test-ignored-metal   # backend-metal に限定した #[ignore] テスト実行（release）
# 相当コマンド:
cargo test -p fandhe-ai-backend-metal --release -- --ignored --nocapture
```

`make test-ignored-metal` は `backend-metal` クレート単体限定です。`crates/facade/tests/
device_param_store_backend_parity.rs`・`device_param_store_metal_mixed_shape_grad.rs`
（facade クレート `fandhe-ai` 配下の `DeviceParamStore` 契約テスト）は対象外のため、
別途 `make test-ignored-metal-facade` を使ってください（同一テストバイナリに CUDA 実機
必須の `cuda_*` テストが混在するため `-p fandhe-ai --tests -- --ignored` は Mac 上で
必ず一部 FAIL します。イシュー #1898）。`make test-ignored`（workspace 全体）はこの
facade バイナリも含みます。

**実測状況**（Metal 実機検証・ベンチ計測トラッキングツリー、親 #379。2026-08-10 完了）: 上記
`#[ignore]` テスト 52 件は Apple Silicon 実機（M4 Max・macOS 26.6）で green を実測確認済み（#380）。
続けて f32 GEMM 4 段（naive/tiled/simdgroup/dynamic-tile）・境界形状 TFLOPS・f16 GEMM 対 PyTorch MPS
f16・起動コスト・ピークメモリのベンチ実測を完了し（#381〜#385）、REQ-8「Metal f16 初期リリース」の
性能下限を 15% に確定した（#386・人間承認済み）。詳細出典は
[`docs/backend-metal-real-device-testing.md`](docs/backend-metal-real-device-testing.md)・
[`docs/performance-targets.md`](docs/performance-targets.md) を参照。

### 実通信でのモデル取得確認（opt-in）

`ModelRegistry::download_with` の実ネットワーク・実 TLS での確認は `#[ignore]` テスト（`crates/facade/tests/model_download_real_network.rs`、unix 限定）で行います。通常 CI（外部へ通信しない）では実行されず、ループバック HTTP モックのテストが代わりに CI で動きます。URL と SHA-256 は環境変数だけで渡してください（値をリポジトリ・CI へ書かない）。

```bash
FANDHE_AI_DOWNLOAD_TEST_URL=<https の safetensors URL> \
FANDHE_AI_DOWNLOAD_TEST_SHA256=<64 桁 16 進> \
FANDHE_AI_DOWNLOAD_TEST_BAD_TLS_URL=<証明書不正のホスト URL。任意> \
FANDHE_AI_DOWNLOAD_TEST_BLACKHOLE_URL=<応答しない到達不能 IP の https URL。任意。接続タイムアウトの確認> \
cargo test -p fandhe-ai --test model_download_real_network -- --ignored --nocapture
```

URL と SHA-256 は両方設定するか両方未設定にします（両方未設定なら skip 表示で成功し、`make test-ignored` を落としません。片方だけは設定ミスで失敗します）。GB10・macOS 実機での実行手順・事前登録・結果は `docs/perf/logs/https-download-3173/` と `docs/model-download-design.md` §22（#3173）に記録します。

## CI

- CI ランナー方針は GitHub ホステッド（`ubuntu-latest`）既定へ移行済み（public 区分。例外は ai-review の review ジョブ〈codex ほか〉の専用 runner と、軽量ランナー `gha-light-public`〈ai-review の gate / preflight / post_feedback は承認済み 2026-12-09、条件を満たす軽量の job の `runs-on` は 2026-12-10。条件は Fandhe-AI/actions の `docs/runner-policy.md` §3〉のみ。#457 Phase 1〜3 完了。逆戻り防止は `runner-policy` ジョブ〈#472〉が fail-closed で検知。詳細 → [`.claude/rules/ci.md`](.claude/rules/ci.md)）
- `ci.yml`: `rust-ci`（fmt / clippy / test / deny の reusable workflow 呼び出し）＋固有ジョブ（build / build-no-cuda-toolkit / deps-forbidden / runner-policy / guardrail-regression / verification-gates）＋集約ジョブ `ci-complete`（fail-closed 集約の核。branch protection の required status check の詳細は `.claude/rules/ci.md`「ワークフロー設計」節を参照。二重管理を避けるため本節では書き写さない）
- `update-external.yml`: `docs/spec` サブモジュールと `.claude/skills` の自動追従（毎日 11:07 JST。PR label: `dependencies`・`automated`）。`docs/spec` は private リポジトリのため、org secret `SUBMODULE_PAT`（visibility=all）を優先参照して取得します（`GITHUB_TOKEN` はフォールバックのみで、public 化後も private submodule は取得できません。#463）
- `main-red-notify.yml`: main への push の `ci.yml` の run が success 以外で終わったら Issue（ラベル `main-red:<workflow_id>`）で知らせ、success に戻ったら close します（`workflow_run`。必須チェックではありません。詳細 → [`.claude/rules/ci.md`](.claude/rules/ci.md)「main-red-notify.yml」節）

## 仕様

仕様書（ブレスト〜PoC〜要件定義〜タスク分解〜ロードマップ）は [Fandhe-AI/fandhe-ai-spec](https://github.com/Fandhe-AI/fandhe-ai-spec) で管理し、`docs/spec/` にサブモジュールとして取り込んでいます。本リポジトリでは編集しません。

| ドキュメント | 内容 |
|-------------|------|
| `docs/spec/04-behavior/` | 優先度付きビヘイビア（前提・操作・期待）。旧要件定義は `docs/spec/archive/` に保存 |
| `docs/spec/05-tasks.md` | タスク分解（依存関係・工数） |
| `docs/spec/06-roadmap.md` | マイルストーン M0〜M5・着手判定 |

## 開発の進め方

### ロードマップ・タスク

`docs/spec/06-roadmap.md` のマイルストーン（M0〜M5）と `docs/spec/05-tasks.md` のタスク（4h 粒度）に従って実装します。M0（workspace・CI・依存監査ベースライン）は完了し、コア・3 バックエンドの実装と性能実測、crates.io 公開（最新 v0.18.0）・ドキュメントサイト公開まで到達しています（「ステータス」節参照）。未着手・進行中の作業は GitHub Issues で追跡しています。

### Conventional Commits と git hooks

本プロジェクトは Conventional Commits を採用しています（型・スコープの詳細は [`.claude/rules/conventional-commits.md`](.claude/rules/conventional-commits.md) を参照）。

```
feat(scope): 日本語説明
fix(scope): バグ修正の説明
test(scope): テスト追加・修正
...
```

git hooks は [lefthook](https://lefthook.dev/)（`lefthook.yml`）で管理し、commit 時に以下が自動実行されます（いずれも 1 秒未満）。

- staged の `.rs` に対する `rustfmt --check`（整形ガード）
- 秘密情報ファイル（サブディレクトリを含む `.env`・`.env.*`、`*.pem`・`*.key`・`id_rsa` 等。`.env.example` 等の雛形と `*.pub` は許可）の stage 拒否
- Conventional Commits 形式検証

clippy・test など GitHub Actions が PR ごとに実行するチェックは、開発速度を優先してローカルフック（pre-push）では実行しません。push 前に手元で確認したい場合は下記の `make ci` を使ってください。フックを追加・変更する際の方針（時間予算・CI との役割分担）は [`.claude/rules/git-hooks.md`](.claude/rules/git-hooks.md) を参照してください。

`--no-verify` による bypass は [`.claude/rules/conventional-commits.md`](.claude/rules/conventional-commits.md) で禁止されています。

### CI の実行

`make ci` で本リポジトリの CI（`.github/workflows/ci.yml`）と同一チェック（fmt / clippy / test / deny / deps-forbidden ほか）の一括実行ができます。

```bash
make ci
```

### Claude Code による開発体制

`.claude/` に Claude Code の運用体系（Agents・Rules・Skills・hooks）を整備しています。概要は [CLAUDE.md](./CLAUDE.md) を参照してください。

## ライセンス

本プロジェクトは [MIT ライセンス](./LICENSE-MIT) と [Apache License 2.0](./LICENSE-APACHE) の
デュアルライセンスで提供されます。あなたが本プロジェクトへ提出する Contribution は、明示的な
別段の定めがない限り、上記デュアルライセンスの下で提供されるものとみなされます。
