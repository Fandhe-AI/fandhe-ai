# 参照モデル定義（`Mlp`・`LeNet`・`ResNet`・`Transformer`）の設計判断記録

イシュー #2201（親 #2190）で実装した PyTorch 定番モデル 2 種
（MLP・LeNet）の参照実装に関する配置・保留事項・PyTorch 対応・
事前登録した学習判定式の記録。イシュー #2202（親 #2190）で追加した
ResNet・Transformer は §10 にまとめる。

## 1. 目的と位置づけ

- 目的は次の 3 点。
  - 利用者が公開 API（`fandhe_ai::compat::Sequential`・`fit`・`evaluate`）
    だけで PyTorch の定番モデルを組めることを、実行できるコードで示す。
  - PyTorch の参照定義と層ごとの重みの対応（キー名・shape・転置の有無）を
    はっきりさせる。
  - MNIST 規模の学習が収束する方向に進むことを、あらかじめ決めた判定式で
    確かめる。
- 親 #2190（torchvision／torchtext 相当の最小セットの提供）のうち、本
  イシューは MLP・LeNet を受け持つ。ResNet・Transformer は #2202
  （§10）で追加済み。

## 2. 配置（`crates/facade/examples/models/` を選んだ理由）

- ルートの `Cargo.toml` は virtual workspace（`[package]` を持たない）
  のため、イシュー本文が想定していたルート直下 `examples/models/` は
  ビルド対象にならない。配置先は facade クレート配下
  `crates/facade/examples/models/` とした。
- facade の `examples/` は crates.io パッケージに同梱される
  （`crates/facade/Cargo.toml` の `[[example]]` コメント。
  `cargo package -p fandhe-ai --list` で `examples/models/{mod,mlp,lenet}.rs`
  が含まれることを確認済み）。そのため model ファイルは公開パス
  （`fandhe_ai::…`）だけを使い、`bench_harness`（`publish = false`）や
  内部クレート（`fandhe_ai_autodiff` 等）を import しない。
- 先例として `crates/facade/examples/hf_safetensors_sequential/convert.rs`
  があり、`crates/facade/tests/interop_safetensors_hf_layout.rs` が
  `#[path = "../examples/…/convert.rs"] mod convert;` で取り込んでいる。
  本 issue も同じ方式（`#[path]` によるテストからの直接取り込み）を使う。
- `mlp.rs`・`lenet.rs` はそれぞれ**単独で完結**させ、`super::`／`crate::`
  による相互参照を持たない。各テストが自分に必要なファイルだけを
  `#[path]` で取り込むためで、対応表の型（`MlpParamMap`／`LeNetParamMap`）
  も個別に定義している（多少の重複は許容）。

## 3. 保留事項（facade 公開面拡張・doctest）

### 3.1 facade 公開面拡張（`pub use`）

- イシュー本文は `MLP`／`LeNet` 型を `fandhe_ai::` から `pub use` する
  ことを前提としているが、#2201・親 #2190 のいずれにも所有者の明示承認
  コメントが確認できなかった。`docs/compat-api-scope.md` §5「範囲拡張の
  手続き」の経路 2（本リポジトリのユーザー承認）に該当するため、
  先例（#2311 の `train_step_fn`・#2180 の勾配累積等）と同じく保留し、
  `crates/facade/src/` は一切変更していない。
- 他の保留エントリと異なり、本 issue では「facade 側の保留対象コード」
  自体を書いていない（`Mlp`／`LeNet` は `compat::Sequential::add_*` の
  組み合わせのみで構成した examples 配下の**利用者コード**）。そのため
  `HoldDoctestGuard` 方式の否定ガード（`api_surface.rs` への不在検査）は
  **追加していない**——ガードで守るべき対象がなく、否定ガードだけの検査は
  #2212 のレビューで受け入れられなかった前例と同じ判断軸による
  （`docs/compat-api-scope.md` §5 追記）。
- 承認取得後の移行手順: `crates/facade/src/models/` へ移設 →
  `pub mod models`（または個別 `pub use`）→ 本物の doctest への切り替え
  → `crates/facade/tests/api_surface.rs` の期待値更新。

### 3.2 doctest（AC3 の代替）

- rustdoc は `examples/` 配下を doctest しない（`cargo test --doc` の
  対象外）。そのため AC3「各型の生成と forward を doctest で実行できる」
  は、統合テスト（`example_mlp_mnist.rs`・`example_lenet_mnist.rs`）と
  runnable example（`cargo run -p fandhe-ai --example reference_models`）
  で代替する。3.1 の移行後、`src/models/` へ移す際に本物の doctest を
  付ける。**#2974 で解消**（`Mlp`／`LeNet` の doctest は `src/models/mod.rs`。§11.7）。

## 4. イシュー本文との差分

| 項目 | イシュー本文 | 本実装 |
|---|---|---|
| 配置 | ルート `examples/models/` | `crates/facade/examples/models/`（§2） |
| 公開 | `fandhe_ai::{MLP, LeNet}` | facade 公開面拡張は保留（§3.1）。examples 限定 |
| 型名 | `MLP` | `Mlp`（`MLP` は `clippy::upper_case_acronyms` に抵触するため） |
| 内部構造 | `Vec<Linear>` 等のフィールド | `compat::Sequential` を内部に持つラッパー（facade は層を直接公開しないため） |
| doctest | 型定義に直接 doctest | 統合テスト＋runnable example で代替（§3.2） |
| LeNet の fc 層数 | — | Conv2d 2 層 + Dense 2 層版（古典 LeNet-5 の fc 3 層版とは異なる。イシュー受け入れ条件「Conv2d 2 層 + Dense 2 層」に合わせた選択） |
| データ | MNIST | 合成 MNIST 相当データ（実データは同梱せずネットワーク取得も行わない。§6） |

## 5. PyTorch 参照定義と重み対応表

### 5.1 `Mlp`

```text
nn.Sequential(
    nn.Linear(784, 256), nn.ReLU(), nn.Dropout(p),
    nn.Linear(256, 128), nn.ReLU(), nn.Dropout(p),
    nn.Linear(128, 10),
)
```

`Mlp::new(784, &[256, 128], 10, p)` が対応する。fandhe の
`nn::Linear.weight` は `[in_features, out_features]`
（`crates/autodiff/src/nn/linear.rs` 冒頭 doc）で PyTorch
`nn.Linear.weight` の `[out_features, in_features]` とは**転置の関係**。
bias は両者とも `[out_features]` で転置不要。`Sequential` 上の index は
PyTorch `nn.Sequential` と同じ規約（活性化・Dropout も index を消費する）
で、`0`／`3`／`6` に `Linear` が並ぶ。

### 5.2 `LeNet`

```text
conv1 = Conv2d(1, 6, 5)                  # 28 -> 24 (padding 0)
relu -> max_pool2d(2)                    # 24 -> 12
conv2 = Conv2d(6, 16, 5)                 # 12 -> 8
relu -> max_pool2d(2)                    # 8  -> 4
flatten(1)                               # 16*4*4 = 256
fc1 = Linear(256, 120) -> relu
fc2 = Linear(120, num_classes)
```

`nn::Conv2d.weight` は `[out, in/groups, kH, kW]`
（`crates/autodiff/src/nn/conv.rs`）で PyTorch `nn.Conv2d.weight` と
**同一 shape**（転置不要）。`Linear` 系は `Mlp` と同じ転置契約。
`Sequential` 上の index: `0` conv1／`1` relu／`2` maxpool／`3` conv2／
`4` relu／`5` maxpool／`6` flatten／`7` fc1／`8` relu／`9` fc2。

## 6. 合成 MNIST 相当データ（実 MNIST ではない）

- リポジトリに MNIST を同梱せず、ネットワーク取得も行わない（依存・
  ネットワークアクセスを増やさない方針）。既存テスト
  （`compat_sequential_fit_amp_conv_mha.rs` 等）も「MNIST 規模」の
  合成データを使っており、同じ方針を踏襲した。
- `crates/facade/tests/example_models_common/mod.rs` が
  `bench_harness::rng::Xorshift64Star`（決定的シード駆動。
  `.claude/rules/coding-rust.md`「学習系回帰テストには決定的シード
  設定ユーティリティを使う」）でクラスごとの固定プロトタイプ画素パターン
  （0.2 / 0.6 の 2 値）へ `[-0.25, 0.25)` の一様ノイズを乗せて生成する。
  戻り値は行優先の平坦な `Vec<f32>` で、`[N, 784]`（MLP）と
  `[N, 1, 28, 28]`（LeNet）は同じメモリレイアウトの reshape に過ぎない
  ため単一関数に統一した（shape 別に関数を分けると一方のテストでしか
  使われない関数が `dead_code` になるため）。
- ノイズ振幅はプロトタイプの点灯／非点灯の差（0.2 対 0.6）と同程度に
  設定し、1 epoch で完全分離しきらない程度の難度に調整した（§7 の判定式
  が実質的な学習進捗を確認できるようにするため）。

## 7. 事前登録した判定式（AC4）と実測結果

手順（判定式は結果を見る前に固定し、FAIL しても緩めない）:

1. モデルを固定シードで構築する。
2. `compile(Optimizer::Adam(AdamConfig{lr, ..}), Loss::CrossEntropy)`。
3. `before = evaluate(x, y, batch_size)`。
4. `fit(x, y, FitConfig::new(1, batch_size))`（`shuffle` は既定 `false`）。
5. `after = evaluate(x, y, batch_size)`。

判定: `before`・`after`・`History.loss[0]` がすべて有限であり、
`after <= 0.5 * before`。調整してよいのは判定式を確定する前の合成データの
設計・N・batch size・学習率・optimizer だけであり、判定式（係数 0.5 や
比較の向き）自体は変更していない。tolerance・baseline・ガードレール
閾値には一切触れていない。

| モデル | N | batch_size | optimizer | 実測 before → after | 判定 |
|---|---|---|---|---|---|
| `Mlp` | 256 | 32 | Adam(lr=8e-3) | 2.3025 → 0.0842 | pass |
| `LeNet` | 1024 | 16 | Adam(lr=3e-3) | 2.3055 → 0.2436 | pass |

**LeNet の lr 探索メモ**: Adam lr を 0.05〜2.0 の範囲で試したところ、
lr が高いと 1 エポック目の大きな更新で ReLU が広範囲に死んで
（"dying ReLU"）以降のエポックで loss が `ln(10) ≈ 2.3026`（一様分布と
同値）に張り付いたまま動かなくなる現象を確認した（`lr=0.15` で
`history.loss = [4.09, 2.304, 2.304, 2.304, 2.304]` という 5 epoch
診断で確認）。`lr=3e-3` ではこの collapse が起きず単調に減少した
（`history.loss = [1.74, 0.083, 0.016, 0.005, 0.002]`）。最終的に採用した
`lr=3e-3`・1 epoch（64 ステップ）は診断より低い値だが、collapse が
起きない安全域であることを多エポック実行で確認済み。

## 8. GPU parity（該当なし）

本 issue は新しい演算・カーネルを追加していない
（`compat::Sequential::add_*` の組み合わせのみ）。`fit`／`predict` は
CPU（`fandhe_ai::tape()` 既定バックエンド）固定で実行するため、CUDA／
Metal での facade parity 実測・`docs/perf/logs/` への申し送りは不要と
判断した。

## 9. スコープ外

- 重み初期化方式の詳細検討（#2140）。
- 事前学習済み重みのロード（#2082）。
- facade 公開面拡張・本物の doctest への切り替え（§3・§10.2。承認後に
  別途対応。起票自体もユーザー承認を得てから行う。
  `.claude/rules/out-of-scope-tracking.md`）。
- Vision Transformer・Attention の性能最適化（#2202 スコープ外。§10）。

## 10. #2202（`ResNet`・`Transformer`）

イシュー #2202（親 #2190）で追加した ResNet（CIFAR 版 `6n+2` 構成）・
Transformer（画像の行をトークン化する非 ViT 構成）の設計判断・保留
事項・判定式の記録。§1〜§9 の MLP・LeNet と同じ制約・同じ配置方針
（`crates/facade/examples/models/`）を踏襲する。

### 10.1 配置・取り込み方

- `resnet.rs`・`transformer.rs`・`reference_module.rs`・
  `synthetic_cifar.rs` はいずれも `crates/facade/examples/models/`
  配下に置き、`mlp.rs`／`lenet.rs` と同じ理由で**単独完結**とする
  （`super::reference_module` への参照のみ許容）。
- **取り込み方**: `reference_models.rs`（#2201）が `mod models;`
  経由で `examples/models/mod.rs` を使うのに対し、本イシューの学習
  script は `crates/facade/examples/main.rs`（イシュー本文が名指しした
  ファイル名。`cargo run -p fandhe-ai --example main` で実行）とし、
  `examples/models/mod.rs` は**経由しない**。`main.rs` は
  `#[path = "models/reference_module.rs"] mod reference_module;` の
  ように 4 ファイル（`reference_module`・`resnet`・`synthetic_cifar`・
  `transformer`）を個別に `#[path]` 取り込みする。統合テスト
  （`crates/facade/tests/example_resnet_cifar10.rs`・
  `crates/facade/tests/example_transformer_cifar10.rs`）も同じ 3
  ファイル（`reference_module`・`synthetic_cifar` + 自分のモデル
  ファイル）を同じ `mod` 識別子名で `#[path]` 取り込みする。これは
  `resnet.rs`／`transformer.rs` 内部の `super::reference_module::…`
  参照が、取り込み元（`main.rs` でも各テストでも）に依らず同じ
  相対パスで解決できるようにするための契約であり、`examples/models/
  mod.rs` は #2201 の 2 ファイル（`mlp`・`lenet`）専用のまま変更して
  いない。
- `compat::Sequential` は直列専用の合成 API のため、ResNet の
  residual 加算（`main(x) + shortcut(x)`）・Transformer の位置符号
  加算（`embed(x) + pos_encoding`）はいずれも `compat::Sequential`
  単体では表現できない。両モデルとも複数の `Sequential` 部品
  （`ResNet`: `stem`／`blocks: Vec<ResNetBlock>`／`head`。
  `Transformer`: `embed`／`encoder`／`head` + 非学習の位置符号
  `Tensor`）を保持するラッパー構造体とし、部品間の加算・活性化だけを
  手組みする設計にした。

### 10.2 保留事項（facade 公開面拡張・doctest）

- イシュー #2202 の承認事項節は `ResNetBlock`・`ResNet`・
  `Transformer` の facade 公開面拡張（`pub use`）を挙げているが、
  本 PR の作業時点で所有者の明示承認コメントは確認できなかった。
  §3.1（MLP・LeNet）と同じ理由（`docs/compat-api-scope.md` §5
  「範囲拡張の手続き」経路 2）により保留し、`crates/facade/src/` は
  変更していない。`HoldDoctestGuard` 方式の否定ガードも同じ理由
  （守るべき対象コードが facade 側に無い）で追加していない
  （`docs/compat-api-scope.md` §5 追記）。
- doctest 代替も §3.2 と同じ理由（`examples/` は `cargo test --doc`
  対象外）で、統合テスト 2 本と runnable example（`cargo run -p
  fandhe-ai --example main`）で代替する。

### 10.3 `compat::Sequential` は直列専用（設計制約の明記）

`ResNetBlock::forward`／`ResNet::forward`・`Transformer::forward` が
`Var::add`（residual・位置符号加算）を手組みしているのは、
`compat::Sequential::add_*` が単一の入力を単一の出力へ直列変換する
層しか結線できず、分岐（shortcut）や外部定数との加算を表現する API
を持たないため。学習時も同様に、各部品を `bind(&tape)` した
`SequentialVars`（BatchNorm running stats 更新を伴う train forward）
を使い、部品間の加算・活性化・cross entropy・backward・optimizer 適用
までを `train_step` 内で手組みしている（`compat::Sequential::fit`
一括 API は使えない）。

### 10.4 `cross_entropy_mean`（facade 非公開の `Reduction` を避ける書き方）

`facade` は `Var::cross_entropy_loss` の `Reduction` 引数を
再エクスポートしていない（`docs/compat-api-scope.md`）。公開パス
だけで mean cross-entropy を得るため、`log_softmax` の出力から
`Var::gather` で正解クラスの log-probability のみを選択し、
`1/N` の定数（`tape.var` で tape に載せるだけの非学習対象）を掛けて
総和を取ることで、スカラー乗算 op を使わずに mean 相当を実現した
（`crates/facade/examples/models/reference_module.rs::
cross_entropy_mean`）。この定数への勾配は `Trainable::train_step` が
モデル内部パラメータだけを `trainable_grads` で抽出するため無視される。

当初は正解位置が `1/N`・それ以外が `0` の one-hot 定数を
`log_softmax` の出力と要素積してから総和する実装だったが、
`log_softmax` が非正解クラスに返す `-inf` と one-hot の `0` の積が
`0 * -inf = NaN` になり、正解クラスの loss が有限でも合計が NaN
汚染されうる不具合があった（イシュー #2202 PR #2325 レビュー
指摘）。`gather` で正解クラスの列のみを選択する現行実装は非正解
クラスの値に一切触れないため、この経路の NaN 汚染は起きない。

### 10.5 合成 CIFAR-10 相当データ（実 CIFAR-10 ではない）

- §6（合成 MNIST）と同じ方針で、実 CIFAR-10 は同梱せずネットワーク
  取得も行わない。`crates/facade/examples/models/synthetic_cifar.rs`
  がクラスごとに周波数・向き・チャネルバイアスが異なる正弦波縞
  パターンへ、サンプルごとの巡回平行移動（`±3px`）と一様ノイズ
  （振幅 `±0.1`）を乗せて `[N, 3, 32, 32]` 相当の行優先平坦データを
  生成する。
- `Transformer` 向けに `to_row_tokens` が `[N, 3, 32, 32]`
  （`(n, c, h, w)` 行優先）を `[N, 32, 96]`（`(n, h, c, w)` 順。1 行を
  1 トークン、チャネルを特徴次元へ連結）へ並べ替える。`Var::reshape`
  は非 contiguous な入力を拒否する（`crates/autodiff/src/var.rs`）
  ため、この並べ替えは `Var::permute` ではなくホスト側の `Vec<f32>`
  を tape に入れる前に並べ替える方式にした。

### 10.6 事前登録した判定式（AC4）と実測結果

手順（§7 と同型。判定式は結果を見る前に固定し、FAIL しても緩めない）:

1. モデルを固定シードで構築する。
2. 固定シードの `SplitMix64`（依存追加なしの局所 PRNG。`main.rs` は
   `bench_harness`〈非公開クレート〉を import できないため、
   `bench_harness::rng::Xorshift64Star` の代わりに使う）で train／
   test の合成データを生成する。
3. `Adam` で `EPOCHS` epoch 学習する（`fit_epochs`。shuffle しない
   固定順ミニバッチ）。
4. held-out（test）データで `accuracy` を計算する。

判定（`main.rs::check_ac4`）: 全 epoch の loss が有限・最終 epoch の
loss が初回 epoch の loss を下回る・held-out 精度が **0.50 以上**。
調整してよいのは判定式を確定する前の合成データの設計・N・batch
size・学習率だけであり、epoch 数（10。イシュー受け入れ条件が固定）・
判定式の係数（0.50）自体は変更していない。tolerance・baseline・
ガードレール閾値には一切触れていない。

| モデル | 構成 | N_train/N_test | batch_size | optimizer | epoch 数 | 実測 held-out 精度 | 判定 |
|---|---|---|---|---|---|---|---|
| `ResNet`（`main.rs`） | depth=8, width=8 | 64/32 | 16 | Adam(lr=5e-3) | 10 | 1.0000 | pass |
| `Transformer`（`main.rs`） | embed_dim=32, heads=4, layers=2 | 64/32 | 16 | Adam(lr=5e-3) | 10 | 0.9062 | pass |
| `ResNet`（統合テスト） | depth=8, width=4 | 32/16 | 8 | Adam(lr=8e-3) | 10 | ≥0.50（fail-closed 判定。実測は実行のたびに変動しうるため表には最小構成のみ記載） | pass |
| `Transformer`（統合テスト） | embed_dim=16, heads=2, layers=1 | 32/16 | 8 | Adam(lr=5e-3) | 10 | ≥0.50（同上） | pass |

統合テスト（`crates/facade/tests/example_resnet_cifar10.rs`・
`example_transformer_cifar10.rs`）は debug ビルドの実行時間予算
（CI `rust-ci / cargo test` ジョブの 20 分枠。`.claude/rules/ci.md`）
に収めるため、`main.rs` より小さい構成（`width`／`embed_dim`・
`num_layers`・データ件数を縮小）を使う。調整対象は §7 と同じ「判定式
確定前のデータ設計・N・batch size・学習率」のみで、epoch 数（10）・
判定係数（0.50）は変更していない。実測ではローカル環境で
`example_resnet_cifar10.rs`（6 テスト。10 epoch 学習テストを含む）が
約 18 秒・`example_transformer_cifar10.rs`（6 テスト）が 1 秒未満で
完了しており、CI 予算に十分収まる。

### 10.7 GPU parity（該当なし）

§8 と同じ理由（新しい演算・カーネルを追加していない。既存の
`compat::Sequential::add_*`・`Var::add`／`relu`／`mean`／`reshape` の
組み合わせのみ）で、CUDA／Metal での facade parity 実測・
`docs/perf/logs/` への申し送りは不要と判断した。

### 10.8 `ReferenceModule`（examples 限定 trait）と facade `nn::Module` の関係（事前評価）

イシュー #2338 は「`ReferenceModule` を使った代替が本 doc §10 に
書かれている」ことを前提としていたが、`docs/reference-models-decision.md`
本文には `ReferenceModule` という語は一度も出現しない（grep で確認
済み）。実際に `ReferenceModule` が定義・言及されているのは
`crates/facade/examples/models/reference_module.rs` 冒頭コメントと
`docs/README.md` の索引行のみである。本節はこの前提の食い違いを
記録したうえで、`ReferenceModule` と facade `nn::Module`（§10 承認
事項 1・案 B。`docs/facade-nn-module-exposure-decision.md` §5・§6）
との事前対応関係を整理する。

**(a) 代替の事実と理由**: `reference_module.rs` 冒頭コメントに明記
のとおり、facade の `nn::Module` は #2133 以降も承認待ちで保留中
（`crates/facade/src/lib.rs::NnModuleHoldDoctestGuard`）であり、
examples から内部の `fandhe_ai_autodiff::nn::Module` を impl する
ことも公開パス限定の方針により行わない。`ReferenceModule`／
`Trainable` は、この 2 つの制約の下で PyTorch `nn.Module` に似せた
層積層を示すための **examples 限定**の代替 trait である
（`crates/facade/examples/models/reference_module.rs:1-21`）。

**(b) 案 B との事前対応表**（`docs/facade-nn-module-exposure-decision.md`
§5・§6・§10 承認事項 2）:

| `ReferenceModule`／`Trainable` のメソッド | 案 B の対応 | 一致度 |
|---|---|---|
| `forward<'t>(&self, tape: &'t Tape, x: &Var<'t>) -> Result<Var<'t>, AutodiffError>` | required method `forward`（§6 利用例） | 第 1 引数のみ差分（確定: facade は `TapeRef<'t>`・`ReferenceModule` は `&'t Tape`。変換は `TapeRef::from(tape)`（`tape` が借用済みの `&'t Tape` の場合。`Tape` を所有する側は `TapeRef::from(&tape)`）だが、実装側が部品の `&Tape` を得られず委譲できない。(d) 参照） |
| `named_parameters(&self) -> Vec<(String, &Tensor<f32>)>` | defaulted メソッド `named_parameters`（§10 承認事項 2） | 名前・意味論とも同じ |
| `set_training(&mut self, training: bool)` | defaulted メソッド `set_training`（同上） | 名前・意味論とも同じ |
| `is_training(&self) -> bool` | defaulted メソッド `training`（同上） | 意味論は同じだが**名前が異なる**（`is_training` vs `training`） |
| （なし。`set_parameter`／`state_dict`／`load_state_dict` は `ReferenceModule` に未実装） | defaulted メソッド `set_parameter`／`state_dict`／`load_state_dict`（同上） | `ReferenceModule` 側に対応なし |
| `Trainable::train_step(&mut self, x, y, opt: &mut Adam) -> Result<f32, AutodiffError>` | 対応なし（案 B は required／defaulted のいずれにも学習ステップを含まない。§6） | `Trainable` 固有。移行しても examples 側に残る見込み |

**(c) 結論（事前評価のみ・確定は承認後）**: 案 B が §10 で承認されれ
ば、`forward`・`named_parameters`・`set_training` の 3 メソッドは
シグネチャ・命名とも一致するためほぼ機械的に寄せられる見込みである。
`is_training` → `training` の改名と、`Trainable::train_step`（案 B
に対応なしのため examples 側に残る）だけが単純な置き換えでは済まない
差分になる。本節は評価のみであり、`ReferenceModule` から facade
`nn::Module` への実際の移行・置き換えは、案 B の採否が承認されたのち
に別イシューで行う（§9 のスコープ外一覧・`docs/facade-nn-module-
exposure-decision.md` §13.5 の「承認取得後に実施する変更範囲」参照）。

**(d) 確定評価（イシュー #2403・2026-09-29）**: facade `nn::Module` は #2338 で公開済み
（`docs/facade-nn-module-exposure-decision.md` §22）。公開面を再確認した結果、
(c) の「ほぼ機械的に寄せられる」という事前評価を改め、**現行の公開面では
`ResNetBlock`／`ResNet`／`Transformer` に facade `nn::Module` を委譲で実装
することはできない**と確定する。

- **理由**: facade `Module::forward` は `TapeRef<'t>` を受け取るが、`TapeRef` の
  公開メソッドは `var`／`var_from`／`var_no_grad` だけで `&Tape` へ戻る公開経路が
  ない（`tape_ref_pub_fns_do_not_return_raw_tape`・
  `tape_ref_public_surface_is_exactly_var_family`）。一方、各モデルの部品である
  `compat::Sequential::forward` は `&'t Tape` を取り
  （`crates/facade/src/compat/sequential.rs`）、`compat::Sequential` は facade
  `nn::Module` を実装していない（実装は `nn::{ModuleList, Sequential, ModuleDict}`
  のみ）。`resnet.rs`・`transformer.rs` の `forward` は部品の
  `forward(tape, x)` を呼んでいるため、`TapeRef` からは呼べない
- **メソッドごとの確定形**: `forward` は第 1 引数が `&'t Tape` から `TapeRef<'t>`
  に変わる（呼び出し側は `Tape` を所有していれば `TapeRef::from(&tape)`、借用済みの `tape: &'t Tape` なら `TapeRef::from(tape)`。`&&Tape` にしない）。`named_parameters`・
  `set_training` はシグネチャ・意味論とも一致。`is_training` は `training` への
  改名が要る。`set_parameter`／`state_dict`／`load_state_dict` は `ReferenceModule`
  側に対応がなく、移行するなら `set_parameter` の実装が必要（既定は fail-closed の
  `Err`）。`Trainable::train_step` は対応がなく examples 側に残り、facade `Module` には
  パラメータ `Var` を集める公開経路もない（決定記録 §20）
- **逆方向も解決にならない**: 部品が compat 型で facade `Module` ではなく、
  `compat::Sequential::add_module` で積んだパラメータ持ち facade 層の学習は
  fail-closed になる（決定記録 §17）
- **移行を成り立たせる方法**（いずれも別承認が必要）: (i) `compat::Sequential` に
  facade `nn::Module` を実装する、(ii) `compat::Sequential` に `TapeRef` を受け取る
  forward を追加する（(i)・(ii) は新しい公開面）、(iii) 部品を `Var` 演算の手組みへ
  書き直す（公開面は増えないが大規模で、学習経路は §20 の制約を受ける）
- **起票候補（未起票）**: 「examples `ReferenceModule`／`Trainable` を facade
  `nn::Module` へ移行する（前提: (i)／(ii) の公開ブリッジの承認、または (iii) の
  書き換え方針の決定）」。承認が要るため本 issue では起票せず、PR 本文に記録する
  （`.claude/rules/out-of-scope-tracking.md`）

以上により #2338 受け入れ条件 5 の評価は「現行公開面では不可（条件付き）」で確定する。
(c) の本文は事前評価として残し、結論は (d) で改めた。

## 11. #2541（facade 公開）の着手時判定と承認依頼

### 11.1 経緯

- #2541（ルート #2499・Phase 2 #2520）は、2026-10-04 時点のルート #2499
  の一括承認の下で、§3.1・§10 の「推奨形」による参照モデル 4 種の
  facade 公開を求めた。一括承認が及ぶのは記録に書かれた形に限られる。
- 着手時に本記録を突合した結果、推奨形が 1 つに決まっておらず、記録の
  作成後に生じた公開面の変化とも衝突していたため、issue 自身の停止条項
  （推奨形が未記載または複数案のままなら実装せず、記録追記と承認依頼に
  切り替える）に従って facade のコードを変更しなかった（先例: #2536）。
  本節は承認の取得を意味しない。

### 11.2 着手時判定（停止条項に該当する根拠）

調査基準は origin/main `503ba88d`。

1. **公開経路が複数案のまま**: §3.1 の移行手順は「`pub mod models`（または
   個別 `pub use`）」と 2 案を併記する。`docs/compat-api-scope.md` §5 の
   #2201／#2202 台帳も同様である。
2. **`Mlp`／`LeNet` の API 形は公開契約として設計されていない**: §3.1・§4
   は examples の利用者コードとして扱う。公開すると 0.10.x の非破壊契約で
   次が凍結される: `Mlp::new`／`Mlp::with_seed`、`sequential()`／
   `sequential_mut()`（`&mut compat::Sequential` を外へ渡す）、
   `pytorch_param_map()` と pub フィールド構造体 `MlpParamMap`、
   `dropout()`、`LeNet::new`／`sequential_mut`／`pytorch_param_map`／
   `LeNetParamMap`。
3. **`ResNet`／`Transformer` の推奨形は記録に無い**: §10.2 は §3.1 と同じ
   保留理由を参照するのみである。両モデルは examples 限定の
   `ReferenceModule`／`Trainable` と補助関数（`cross_entropy_mean`・
   `scalar_of`・`fit_epochs`・`accuracy`・`predict_in_eval`）に依存し、
   §10.8 (d) は現行の公開面では facade `nn::Module` への委譲が不可と
   確定している（成立には (i)〜(iii) の別承認が要る）。
4. **名前の衝突（記録作成後の変化）**: #2532・#2533 により
   `fandhe_ai::nn::{Transformer, TransformerConfig, TransformerDecoderLayer}`
   が公開済み（`crates/facade/src/nn/mod.rs`）。参照モデルの
   `Transformer`／`TransformerConfig` を公開すると同名の別型が 2 つとなり、
   glob import の併用で曖昧性エラーになりうる。改名またはモジュール境界の
   決定が要るが記録に無い。
5. **issue のテンプレート型受け入れ条件が当てはまらない**: 新しい
   `compat::Sequential::add_*` は不要（4 モデルとも既存 API の組み合わせ）。
   `nn::Module` の `as_*` フックの対象外。反転すべき保留ガードは存在しない
   （§3.1・§10.2 のとおり否定ガードは追加していない）。ResNet／Transformer
   は複数の `Sequential` と学習しない位置符号 `Tensor` からなり、
   `save_model`／`load_model` の単一 `Sequential` 前提に乗らない。

補足（本節では修正しない）: `docs/compat-api-scope.md` §5 の #2201 台帳は
移行手順の参照先を本記録 §5 としているが、実際は §3.1 である。

### 11.3 ユーザーに決めてほしい事項

- (a) 公開経路: `pub mod models` か、ルートへの個別 `pub use` か。
- (b) 公開する名前: 参照モデルの `Transformer`／`TransformerConfig` を改名
  するか、モジュール境界で `nn::Transformer` と区別するか。
- (c) `ResNet`／`Transformer` の学習・推論 API の形: `ReferenceModule`／
  `Trainable` を公開 trait にするか、固有メソッドにするか、§10.8 (d) の
  (i)〜(iii) のどれで facade `nn::Module` に乗せるか。
- (d) 保存経路: 複数 `Sequential` と位置符号を持つモデルの
  `save_model`／`load_model` に対応するか、型付きエラーで fail-closed に
  拒否するか。

### 11.4 選択肢

- **A**: (a)〜(d) をすべて決めた推奨形を記録し、承認後に 4 モデルを一括公開
  する。公開と同時に `api_surface.rs` へ正ガードを追加する。
- **B**: `Mlp`／`LeNet` のみ公開経路と凍結シグネチャを承認して先に公開し、
  `ResNet`／`Transformer` は (b)〜(d) の決定待ちにする。
- **C**: examples 限定を維持して #2541 を not planned で閉じる（スコアボード
  対応表の行への影響は Phase 6 の再監査で扱う）。
- いずれも 0.10.0 の公開 API の非破壊が前提であり、A／B は別 issue での
  実装となる（起票はユーザー承認後）。

### 11.5 本 PR で行わないこと

- facade コードの変更、ガードの追加・反転、`docs/compat-api-scope.md` §5 の
  適用記録は行わない（適用していないため）。
- #2541 の閉じ方と親 #2520 の完了条件は、ユーザー判断待ちとする。

## 11.6 決定（2026-10-10 承認）

ルート #2499 のリポジトリ所有者コメント
（`https://github.com/Fandhe-AI/fandhe-ai/issues/2499#issuecomment-6097478475`）で、
§11.3 の (a)〜(d) が決まり、§11.4 の選択肢 A を 2 段に分けて実装することが
承認された。要約は次のとおり（逐語の転載はしない）。

- (a) 公開経路: `pub mod models`。ルートへの個別 `pub use` はしない
- 公開するメソッド: 両モデルの `new`・`forward`・`predict`・`sequential`・
  `sequential_mut`、および `Mlp::with_seed`・`Mlp::dropout`・`LeNet::num_classes`
- 公開しないもの: `pytorch_param_map`・`MlpParamMap`・`LeNetParamMap`
  （examples に残す）。`ReferenceModule`／`Trainable` の trait 化と
  `nn::Module` への橋渡し（§10.8 (d) の (i)〜(iii)）も行わない
- 保存: `sequential()` 経由で既存の `save_model`／`load_model` を使う。
  新しい保存経路は足さない
- 進め方: 1 段目（Phase 11-1）で `Mlp`／`LeNet`、2 段目（Phase 11-2）で
  `ResNet`／`TransformerClassifier` を別 issue で公開する。#2541 は 2 段とも
  完了した後に手で閉じる

## 11.7 #2974（Phase 11-1）の実装記録

- 公開名: `fandhe_ai::models::{Mlp, LeNet}` の 2 名のみ。`crates/facade/src/models/`
  は `text/` と同じフラット形（`mod.rs` に非公開の `mod lenet; mod mlp;` と
  `pub use` 2 文）で、サブモジュールは非公開
- シグネチャと実装は examples の現行形と同一（既定シード・`seed.wrapping_add`・
  入力検証・層の index を変えていない）。`Mlp` の `input_dim`／`hidden_dims`／
  `output_dim` フィールドは、読む公開 getter が承認範囲外のため src 側では持たない
- PyTorch 対応表: examples 側の自由関数にした。`mlp_pytorch_param_map(mlp,
  input_dim, hidden_dims, output_dim)` は構成値を引数で受け取り、
  `mlp.sequential().named_parameters()` と突き合わせる。`lenet_pytorch_param_map(lenet)`
  は公開の `num_classes()` で足りる。getter を足さない理由は、未承認の公開面を
  作らないため（停止条項を避ける設計）
- doctest: `models/mod.rs` の `//!` に `Mlp`／`LeNet` の構築 → `eval` → `predict`
  の例を置いた（§3.2 の代替を解消）
- 保存の往復: `crates/facade/tests/models_reference_facade.rs` で両モデルの
  `save_model`／`load_model`・`state_dict`・`training`・`predict` の bit 一致と、
  別シードの同構成モデルへ `load_state_dict` で戻した後の `predict` の bit 一致を固定
- 正ガード（`crates/facade/tests/api_surface.rs`）:
  `models_is_public_and_submodules_stay_private`・
  `facade_exposes_models_items_only_in_approved_shape`（`pub use` 2 文と完全公開項目の
  インベントリ、`pub` フィールドの漏れの検出）・
  `facade_exposes_models_items_only_in_approved_shape_detects_each_category`（検出器の
  自己テスト）・`models_unapproved_paths_are_absent`（対応表と trait 化の識別子、ルート
  再エクスポートの不在）・`models_items_are_reachable_via_facade_models_path`（署名の
  正のプローブ）・`models_usage_doctest_is_present_and_compiled`。保留 doctest の
  glob 一覧と `GRAD_SCALER_PROBE_MODULES` も `models` に追従
- 不変: 依存・tolerance・baseline・ガードレール閾値・`docs/spec/`・`unsafe`・GPU
  カーネルは変更なし。`fandhe-ai =0.11.0` の既存公開 API は追加のみ
- 後続: `ResNet`／`TransformerClassifier` の公開（Phase 11-2）。§3.1・§3.2 の保留は
  `Mlp`／`LeNet` については本節で解消

## 11.8 #2975（Phase 11-2）の実装記録

承認の出典は §11.6 と同じ（イシュー #2499 の所有者コメント issuecomment-6097478475）。本節が
#2541 の 2 段目で、これで 2 段とも完了した（#2541・#2973 を閉じる操作は所有者が行う）。

- 公開名: `fandhe_ai::models::{ResNet, ResNetBlock, TransformerClassifier,
  TransformerClassifierConfig}`（§11.7 の 2 名と合わせて 6 名）。`models/mod.rs` の
  `pub use` 1 名 1 文で公開し、クレートルートへは再エクスポートしない。サブモジュール
  （`resnet`・`transformer_classifier`・`train_support`）は非公開
- 公開メソッド: `ResNet`／`TransformerClassifier` は `new`・`forward`・`predict`・
  `named_parameters`・`set_training`・`training`（examples の `is_training` から改名）・
  `train_step`。ゲッターは `ResNet::{depth, width, num_classes, num_blocks, blocks}`・
  `ResNetBlock::has_projection_shortcut`・`TransformerClassifier::config`・
  `TransformerClassifierConfig::cifar10`。examples の `Transformer`／`TransformerConfig` は
  `nn::Transformer`（エンコーダ・デコーダ）との衝突を避けて改名した
- 公開しないもの: `ReferenceModule`／`Trainable`、`cross_entropy_mean`・`scalar_of`・
  `fit_epochs`・`accuracy`・`predict_in_eval`・`sub_tensor_*`・`synthetic_cifar10`・
  `to_row_tokens`（examples に残す）

### 承認文面の解釈（停止条項に当たらないよう安全側に決めた点）

1. `ResNet::new`／`TransformerClassifier::new` は公開する。承認コメントは `new` を `Mlp`／
   `LeNet` の項にしか書かないが、同じ所有者のイシュー受け入れ条件が `new` を明記しており、
   構築手段がなければ `cifar10` プリセットを公開する意味もない
2. `ResNetBlock` は型と `has_projection_shortcut` だけを公開する。ブロックの `new`・`forward`・
   `named_parameters`・`set_training` は非公開（`ResNet::blocks()` から観察するのみ）。公開面を
   広げるには別の承認が要る
3. `TransformerClassifierConfig` は examples の現行形のまま（`Debug`・`Clone`・`Copy` と pub
   フィールド 8 個）。`config()` が参照用ゲッターとして承認されておりフィールドを読めなければ
   意味がないため。`#[non_exhaustive]` や derive の追加は承認外で行わない。フィールド集合は
   0.11 系の非破壊契約として固定される（`api_surface.rs` では `other:<field>` 8 件を期待値に
   明示）
4. `train_step` の損失計算は `models/train_support.rs`（非公開、`pub(super)`）に複製した。
   gather 方式・`1/N` 重み・入力検証・メッセージは examples と同一。examples 側のコピーは
   評価用ヘルパー `heldout_loss` が使い続ける（`#[allow(dead_code)]` で黙らせない）。あわせて
   更新後パラメータの書き戻しは素のスライスと `debug_assert_eq!` をやめ、`get`／`checked_add` による
   型付き `Err` にした（演算の意味は不変）
5. 保存は対象外。新しい型は `compat::Sequential` を外へ出さず `nn::Module` も実装しないため
   `save_model`／`load_model` へ渡す経路が生じない。専用のエラー型は作らず、経路の不在を
   `api_surface.rs` のインベントリ（メソッド集合の完全一致）と `models_unapproved_paths_are_absent`
   （`state_dict`・`sequential`・`Module`・trait 実装の不在）で固定する

### examples とテスト

- `examples/models/{resnet,transformer}.rs` は公開型への `ReferenceModule`／`Trainable` の委譲
  だけの薄い shim。`Type::method` のパス呼び出しでは inherent が優先されるため再帰しない
- `heldout_loss`（`reference_module.rs`）を追加し、`main.rs` と両統合テストで held-out loss を
  確認する。AC4 の判定式・定数（10 epoch・0.50・N・batch・lr）は不変で、既存の学習テストは
  同じ結果のまま通る
- ブロック単体のテストは src の単体テスト（`models::resnet::tests`）へ移した
- 新規 `crates/facade/tests/models_reference_cifar_facade.rs`: 公開パスだけで `train_step` の
  損失が有限・train モードへの切替・型付きエラー・eval の `predict` と `forward` の bit 一致・
  `use fandhe_ai::nn::*; use fandhe_ai::models::*;` の併用（名前衝突の正のプローブ）を確認
- 正ガード（`api_surface.rs`）は §11.7 の 6 件を 6 名へ拡張（`pub use` 6 文・メソッドと
  フィールドのインベントリ・署名プローブ・doctest プローブ・保存経路の不在）

### 不変・該当なし

- 依存・tolerance・baseline・ガードレール閾値・`docs/spec/`・`unsafe`・CI は変更なし。
  `fandhe-ai =0.11.0` の既存公開 API は追加のみ
- GPU parity は該当なし（新しいカーネル・演算を足していない。§10.7 と同じ理由）

## 12. #5331（文章分類 `TextCnn` の公開）

所有者が、記録と再生の公開の形として案 2（`models` に文章分類のモデルと学習器を足し、再生はその中だけで
使う）を選んだ（2026-12-29）。案の比較は
[比較のコメント](https://github.com/Fandhe-AI/fandhe-ai/issues/5331#issuecomment-8150117770)、範囲と PR の分け方は
[計画のコメント](https://github.com/Fandhe-AI/fandhe-ai/issues/5331#issuecomment-8170368958)。

### 12.1 公開した形

- `TextCnnConfig`: 公開フィールド 7 個（`vocab_size`・`embed_dim`・`channels`・`kernel_sizes`・
  `num_classes`・`dropout`・`padding_idx`）と `new`・`with_dropout`・`with_padding_idx`。
  `#[non_exhaustive]`（§12.5）
- `TextCnn`: `new`・`from_parameters`・`named_parameters`・`predict`・`into_trainer`
- `TextCnnTrainer`: `step`・`set_lr`・`snapshot`。`Send` ではない
- 損失は平均 cross entropy、optimizer は AdamW に固定。再生がこの組だけを扱うため
- 保存の専用経路は持たない。重みは `named_parameters` で取り出し、`from_parameters` で戻す

任意のモデルや計算を渡す入口（案 1）、記録と再生の型、再生したかどうかを返す口は公開しない。

### 12.2 spec の改定が要らない理由

- COMPAT-7 が対象外とするのは、`compile` のような入口を持つ汎用の JIT。`TextCnn` は構成が固定の
  モデルで、利用者は計算グラフも計画も渡さない
- 記録と再生は区分 B の延長として承認済み（`docs/metal-train-step-single-wait-design.md` §11.1 の #1）。
  同 §5 が改定を要するとしたのは、案 1 にあたる利用者向けの入口
- デバイスの指定は `Device` だけで、`BackendOps` の注入経路を作らない（REQ-12）
- 既存の `models` の 6 型も、spec を変えずに `docs/compat-api-scope.md` §5 の手続きで公開している（§11）

### 12.3 デバイスごとの流し方と断る所

どのバックエンドでも、`Var` の公開メソッドで手組みした学習と loss・重みが `to_bits` で一致する。

| デバイス | 学習 | 断る所 |
| --- | --- | --- |
| CPU | 毎 step を通常の計算で流す（記録と再生は使わない） | なし |
| Metal | `[行数, 長さ]` ごとに最初の 1 step を記録し、次から GPU で再生する | 下の一覧 |
| CUDA・ROCm | 対応しない | `into_trainer` |

Metal で断るのは次のとき。通常の計算で続けることはしない。

- `into_trainer`: dropout が 0。`embed_dim` か `channels` が 8 の倍数でない（Metal の融合カーネルが扱えず、
  記録した計算が再生できる形にならない）
- `step`: 1 行だけのバッチ。5 種類目の `[行数, 長さ]`（計画が GPU のメモリーを持ち続けるため 4 種類まで）。
  記録の直後の確かめで、再生した loss か勾配が通常の計算と bit 一致しない形

どのデバイスでも、範囲外の番号・ラベル、有効な位置のない行、loss・勾配・更新後の値が有限でない step は
エラーにする。エラーを返した step は、重みにも optimizer にも反映しない（dropout の乱数の消費は戻らない）。
GPU の失敗で重みを読み戻せなくなったときは、以後の呼び出しもエラーになる。

### 12.4 試験

- `crates/facade/src/models/text_cnn/` の単体試験: 手組みの学習・予測との bit 一致、断る条件、反映しない
  こと。Metal の分は `#[ignore]` で、実機で回す
- `api_surface.rs`: §11.7 の正ガードを 9 名へ拡張（`pub use` 9 文・メソッドとフィールドの一覧・署名・doctest）。
  `TextCnnConfig` の `#[non_exhaustive]` も固定する

CUDA・ROCm の実機では動かしていない（学習は断るので、対象は `predict` だけ）。

速さの測定は `docs/perf/text-cnn-public-entry-5331.md`。

### 12.5 `TextCnnConfig` の形

公開した後に項目を足しても利用側のコードが壊れないよう、`#[non_exhaustive]` を付け、作る入口を
`new(vocab_size, embed_dim, channels, kernel_sizes, num_classes)` にした。残りは `with_dropout`・
`with_padding_idx` かフィールドへの代入で変える。`generate::GenerateConfig` と同じ流儀。

この形の承認の記録は、開発担当（yu-doly）による 2026-12-29 の
[#5365 のコメント](https://github.com/Fandhe-AI/fandhe-ai/pull/5365#issuecomment-8177754895)。
同じコメントは、`new` の引数の並び・`dropout` の既定・フィールドを公開のまま残す点を、公開（publish）の前に
持ち主がもう一度見るとしている。

- `new` が取るのは、代わりの値を決められない 5 個。`dropout` は `0.0`、`padding_idx` は `None` で始まる
  （どちらも「使わない」の意味で、`nn` の `RnnConfig` の `dropout` とも同じ）
- 値の検査は `TextCnn::new`・`from_parameters` のまま。`new` は失敗しない
- 後から足す項目は、`new` の既定がそれまでの動き（重みの並びと形を含む）と同じになるものに限る。`new` の
  引数は増やさない

採らなかった形:

- 全項目を `new` で取る: 項目を足すたびに引数が変わり、直したい問題が残る
- `Default` を付ける: `vocab_size` や `num_classes` に意味のある既定がない
- フィールドを非公開にして読み出しメソッドを足す: 項目の追加には要らず、公開の口が 7 個増える
- 構造体リテラルのまま（`TransformerClassifierConfig` と同じ）: 項目の追加が破壊的変更になる
