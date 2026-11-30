# 保存・復元の対応判定を公開する形の決定記録（イシュー #4428・親 #4427）

## 1. 位置づけ・承認状態

- 本書は `compat::save_model`／`load_model`（および functional 系）の対応判定を facade が公開する場合の形を決め、後続 #4429 の所有者承認の材料にする。
- **承認状態: 承認済み**（所有者がチャットで推奨案を承認し、#4429 に代筆で記録。<https://github.com/Fandhe-AI/fandhe-ai/issues/4429#issuecomment-7269372498>・2026-11-30）。
- 境界: コード・テスト・CI・公開 API は変更しない。`docs/compat-api-scope.md` §5 は承認後に別途書く（先例: `docs/facade-handson-usability-decision.md`）。シンボルは名前で引用し行番号は書かない。基準 sha は `60c2d44cd`。
- 出典: PR #4425 の Codex P2 指摘。`crates/facade/examples/mnist_mlp.rs` の `ROUND_TRIP_SUPPORTED` が `fs_guard::open_leaf_no_follow` の cfg 条件の写しで、一致を確かめる `probe_load_model_supported` は実行中ターゲットでしか動かない。facade だけが対応範囲を変えると、Linux x86_64 の CI ではずれを検出できない。

## 2. 現状

### 2.1 条件は 3 つある

| 経路 | 条件 | 定義箇所 |
|---|---|---|
| `compat::save_model`・`save_functional_model` | `unix` | `compat/model_io.rs` の `save_platform_check`（`save_platform_supported(cfg!(unix))`）。functional 側の `write_functional` は `#[cfg(unix)]`／`#[cfg(not(unix))]` の組 |
| `compat::load_model`・`load_functional_model`・`ModelRegistry` の読み込み | Linux（x86_64／aarch64）または macOS（以下 P_leaf） | `fs_guard::open_leaf_no_follow` の `#[cfg(any(...))]`／`#[cfg(not(any(...)))]` の組。`open_leaf_checked` が経由する |
| `ModelRegistry::save` | Linux（x86_64／aarch64）のみ | `model.rs` の cfg の組（`docs/facade-model-registry-decision.md` §16.9） |

P_leaf は `unix` の真部分集合である。P_leaf の外の unix（FreeBSD・Linux riscv64 等）では `save_model` は成功し `load_model` は `Unsupported` になる（`compat-model-io-decision.md` §12.4 と `model_io.rs` の module doc に明記）。

### 2.2 P_leaf の写しの所在（`git grep` で数え直すこと）

| 場所 | 分類 |
|---|---|
| `fs_guard.rs` の `open_flags`・`open_leaf_no_follow` 本体 | #4430（案 A へ置換） |
| `fs_guard.rs` の対のテスト（`open_leaf_checked_reads_regular_file_exactly`・`..._is_unsupported_on_non_supported_platform`） | #4430（統合可否は #4430 が判断） |
| `model_io.rs` の `save_platform_check` | #4430 |
| `examples/mnist_mlp.rs` の `ROUND_TRIP_SUPPORTED`、`site/examples/mnist-fit.md` の転記 | #4431 |
| `fs_guard.rs` の TOCTOU 注入テスト 3 本、`model.rs` の ELOOP 分岐 | 現状維持（`open_flags::ELOOP` 等の cfg 付き項目を参照するため属性が必須） |
| `ModelRegistry` 系テスト（`tests/model_registry*.rs`）、`fs_threat_tests.rs`、`tests/compat_sequential_model_io_fs_threats.rs` | 現状維持（条件が別、または fs 脅威の固定） |

### 2.3 ターゲット別の CI 検証範囲（`ci.yml` の build ジョブ・`scripts/check-cross.sh`）

| ターゲット | CI | facade テスト |
|---|---|---|
| x86_64 Linux | build・clippy・test を実行 | 実行される |
| x86_64-pc-windows-msvc | `cargo clippy -p fandhe-ai --lib --tests` | 型検査のみ |
| aarch64-apple-darwin | `cargo build --workspace --lib` に加え `cargo check -p fandhe-ai --lib --tests`（#4620） | テストは型検査のみ（example は `test = true` の 2 本のみ型検査） |
| aarch64-unknown-linux-gnu | なし（2026-11-30 所有者判断で現状維持。#4620） | 実機（GB10）頼み |

`#[test]` で検出できるのはホスト上のずれだけで、クロスターゲットで効くのはコンパイル時の検査に限られる。

### 2.4 公開面ガードへの影響（`crates/facade/tests/api_surface.rs`）

- `scan_unapproved_model_io_pub_items`／`model_io_module_exposes_only_approved_surface`: `model_io.rs` の `pub` 項目 3 件の allowlist を 5 件へ広げ、自己テスト `scan_unapproved_model_io_pub_items_detects_offense` も更新する。
- `compat` の公開名インベントリ（`save_model`／`load_model` が並ぶ箇所）へ追加が要る。クレート直下に置く案では `lib.rs` 側のインベントリ（`is_deterministic`・`cuda_graph_step_enabled` 等）が影響を受ける。

### 2.5 その他

`crates/facade/build.rs` は存在しない。`site/examples/mnist-fit.md` が example とバイト一致する検査はなく、手作業で同期している。

## 3. D1 名前と置き場所

- **推奨**: `fandhe_ai::compat::model_save_supported()`・`fandhe_ai::compat::model_load_supported()`。`compat/model_io.rs` に定義し、`compat/mod.rs` の既存 `pub use model_io::{ModelIoError, load_model, save_model}` に名前を足す。判定の対象は `compat` の自由関数 4 本のみで、名前を `save_model_*` にしないのは functional 系も覆うため。命名は `cuda_graph_step_enabled()` と同じ「名詞＋形容詞 → `bool`」に揃える。
- 退けた案:
  - クレート直下の `model_round_trip_supported()`: 直下には `fandhe_ai::model`（`ModelRegistry`。save 条件は Linux のみで別物）があり、`ModelRegistry` も対象と誤読される。`compat` の補助を直下に置くと置き場所の一貫性も崩れる。
  - `is_*` 接頭辞: 前例は `is_deterministic` だけで、設定系は `*_enabled()` が多数派。
  - `compat::model_io` のモジュール公開: 非公開モジュールを `pub use` で必要な名前だけ出す既存方針に反する。

## 4. D2 返す型

- **推奨**: 保存と読み込みを分けた 2 関数。`#[must_use] pub fn ...() -> bool`、`const fn` にしない。契約: `false` なら対応関数は常に `ModelIoError::Io`（`ErrorKind::Unsupported`）を返し、save は `dir` に触れず load は何も読まない。`true` は「実装がある」だけで成功は保証しない。往復可否は `model_save_supported() && model_load_supported()`。
- 分ける理由: §2.1 の非対称性（P_leaf 外の unix では保存だけ成功）をそのまま表せる。将来片方だけ範囲が変わっても潰れない。
- `const fn` にしない理由: 後から `const` を外すのは破壊的変更、付けるのは追加で済む非対称性がある。将来の実行時判定への余地を残す。内部値は `pub(crate) const` にして facade 内でコンパイル時検査ができる（§6）。
- 退けた案: 往復 1 つの `bool`（非対称性を隠す）、`ModelIoSupport { save, load }` 構造体（2 ビットのために公開型が増え承認面・ガードが重い）、`Result<(), ModelIoError>`（判定と失敗が混ざる）、`const fn`（上記）。

## 5. D3 判定の定義元（依存追加なし）

- **推奨（案 A）**: `fs_guard.rs` の `open_leaf_no_follow` 内の cfg ブロックを、項目単位のモジュール 2 つへ移す。P_leaf のモジュールは `const SUPPORTED: bool = true` と `open`、それ以外は `const SUPPORTED: bool = false` と `Unsupported` を返す `open`。`pub(crate) const LEAF_OPEN_SUPPORTED: bool` はモジュールの値を読むだけで `cfg!` の写しを書かない。条件は現在の any／not(any) の 1 組だけに残り、真偽値は実装と同じ cfg から決まるのでずれない。save 側は `pub(crate) const SAVE_SUPPORTED: bool = cfg!(unix)` を 1 つ置き `save_platform_check` が使う。公開関数は 2 つの const を返すだけ。
- 退けた案:
  - B 素の `cfg!` 1 か所＋実行時 `if`: 本体は P_leaf でしか存在しない `open_flags`・`OpenOptionsExt` を参照し、`#[cfg]` を外すと Windows・非対応 unix でコンパイルできない。
  - C 局所 `macro_rules!` で条件トークン列を 1 回だけ書き `#[cfg($p)]` と `cfg!($p)` へ展開: 1 か所になる利点はあるが rustfmt が効かず読みにくい。案 A で足りるので採らない。既存 7 か所のテストまで寄せたい場合の発展形として残す。
  - D `build.rs` で独自 cfg を出す: 公開クレートにビルドスクリプトを新設することになり過剰。
  - E `const _: () = assert!(LEAF_OPEN_SUPPORTED == cfg!(P_leaf))`: 検査で条件をもう 1 回書くことになり目的に反する。
- **実測**（使い捨てクレート、std のみ、案 A の最小形＋`const _: () = assert!(!LEAF_OPEN_SUPPORTED || SAVE_SUPPORTED)`。2026-11-30）:

| ターゲット | `cargo check --target` |
|---|---|
| x86_64-unknown-linux-gnu | 成功 |
| aarch64-unknown-linux-gnu | 未実測（本環境にターゲットの std が未導入。E0463。グローバル状態を変えないため導入せず） |
| aarch64-apple-darwin | 未実測（同上） |
| x86_64-pc-windows-msvc | 未実測（同上） |

  未実測 3 件は #4430 の実装 PR で、導入済み環境または `scripts/check-cross.sh` により確かめる。

## 6. D4 ずれの検出

1. **構造**: 案 A により `fs_guard` 内で判定と実装がずれる経路をなくす。
2. **コンパイル時の不変条件**: `const _: () = assert!(!LEAF_OPEN_SUPPORTED || SAVE_SUPPORTED);`（load 可 ⇒ save 可）を `model_io.rs` に置く。条件の再記述ではなく 2 値の関係なので D3 の目的に反しない。クロスビルドされる Windows（clippy）・Darwin（`build --lib`）でも評価される。
3. **ホストで動く一致テスト**（cfg なし・全ターゲットでコンパイル）: `fs_guard` の単体テスト（通常ファイルを `open_leaf_checked` で開き、`LEAF_OPEN_SUPPORTED` が真なら `Ok`、偽なら `Unsupported`）。facade の結合テスト（`tests/compat_sequential_model_io.rs` 等）で公開関数 2 つと実際の `save_model` → `load_model` の結果の一致を確かめる（example の `probe_load_model_supported` の役割を facade へ移す）。
4. **型検査**: 既存の Windows クロス clippy（`--lib --tests`）が fallback 側モジュールと 3 のテストをコンパイルする。

| ターゲット | 構造 | const assert | 一致テスト | 実行時確認 |
|---|---|---|---|---|
| x86_64 Linux | ○ | ○ | 実行 | CI |
| Windows | ○ | ○（clippy） | 型検査のみ | 実機（#2393 系） |
| macOS | ○ | ○（`build --lib`） | 型検査のみ（#4620） | Mac mini 実機 |
| aarch64 Linux | ○ | 未検査 | 未検査 | GB10 実機 |

- 推奨・未決（#4430 で採否判断、CI と ruleset の変更は所有者判断）: `scripts/check-cross.sh` へ `cargo check -p fandhe-ai --lib --tests --target aarch64-apple-darwin` 相当と aarch64 Linux の型検査を足す。`ureq` の vendored OpenSSL のクロス C ビルドが通るかは未実測。
- **実測と採否（イシュー #4620）**
  - 証拠の区分: x86_64 Linux でのローカル実行（基準 `4dc1b5eef`・空の `CARGO_TARGET_DIR`・registry 温存）と、actions/runner-images の Ubuntu 24.04 イメージ一覧（Image Version 20261122.23.1。`gcc-aarch64-linux-gnu` と arm64 sysroot の記載なし）。aarch64 Linux をホステッドで実行してはいない。
  - `cargo check -p fandhe-ai --lib --tests --locked --target aarch64-apple-darwin`: **成功**。cold で約 26 秒（wall。初回測定では約 16 秒）。macOS の `native-tls` は Security.framework を使い、`cargo tree -p fandhe-ai --target aarch64-apple-darwin -i openssl-sys` に `openssl-sys` が現れない。
  - `cargo check -p fandhe-ai --lib --tests --locked --target aarch64-unknown-linux-gnu`: **失敗**。`openssl-sys`〈`ureq` → `native-tls` の vendored 機能〉の build script が `openssl-src` で OpenSSL を C からビルドし、`aarch64-linux-gnu-gcc` が見つからず停止する（`cargo check` でも build script は走るため回避できない）。
  - 採否: macOS は追加（`scripts/check-cross.sh facade-tests`〈`make check-cross-facade-tests`〉と、ci.yml の build ジョブへ同一コマンドの step を 1 つ。ジョブ ID・name は不変で ruleset の required contexts は変わらない。依存追加なし）。`--tests` の対象は lib の単体テスト・`tests/` の統合テスト・`test = true` の example のみ。
  - aarch64 Linux は追加しない。2026-11-30 の所有者判断で (3) 現状維持（GB10 実機に委ねる）とした。通すには次のいずれかが要る。(1) build ジョブで `gcc-aarch64-linux-gnu`（必要なら `libc6-dev-arm64-cross`）を apt 導入する（ローカルと `make ci` にも要る）、(2) `OPENSSL_NO_VENDOR` 等で vendored を外しホストの OpenSSL へ差し替える（検査の忠実度が落ちるため非推奨）、(3) GB10 実機に委ねる現状維持。
  - 所要時間の増分: PR #4626 の CI（run 46363040078）で、新 step は 38 秒、build ジョブ全体は 292 秒だった（直近の main の push の build ジョブは 165〜236 秒）。build ジョブの target キャッシュは保存が 1 回だけ（キーは toolchain 版数と `Cargo.lock`）のため、新 step の darwin 向け check 成果物は次のキー切替まで保存されず、それまで毎回コンパイルされる。
- 退けた案: example のプローブを各ターゲットで実行する（CI に macOS・aarch64 Linux の runner がなく、実行時検証を CI に持ち込めない）。

## 7. D5 移行

- **#4430（facade）**: 案 A への内部置換、公開関数 2 つの追加と `save_model`／`load_model`／functional 系 rustdoc からの案内、`compat/mod.rs` 手順 6 の文言更新、`api_surface.rs` の更新（§2.4）、`docs/migration/0.16.0.md` の追加行、`compat-api-scope.md` §5 の適用記録。
- **#4431（example と site を同じ PR で）**: `ROUND_TRIP_SUPPORTED` を削除し、`run` で `compat::model_save_supported() && compat::model_load_supported()` を求めて `run_from_args` へ渡す。非対応を注入するテスト用引数は残す。`probe_load_model_supported` と一致テストは facade 側の一致テストへ役割を移して削除する。example 冒頭の doc・`check_round_trip_supported` のメッセージ・site の「対応環境」節を公開判定の参照に直す。site のコードブロックは転記し直し、example の `use` 行から `#[cfg(test)]` 手前までを取り出して `diff` でバイト一致を確かめる。
- 退けた案: example に写しを残す（#4427 の指摘そのもの）、実行時プローブ（一時ディレクトリへ save → load）で判定する（起動時にファイルを作り「保存先の作成前に終了する」契約と衝突）。

## 8. `compat-api-scope.md` §5 の承認対象

- A1: `pub fn model_save_supported() -> bool`（`#[must_use]`・`fandhe_ai::compat` から到達・非 `const`）
- A2: `pub fn model_load_supported() -> bool`（同上）
- A3: 契約（`false` ⇒ 常に `Unsupported`、`true` ⇒ 実装があるだけ）を rustdoc に書くこと
- 公開しないもの: `fs_guard` の型・定数、`LEAF_OPEN_SUPPORTED`／`SAVE_SUPPORTED`（`pub(crate)`）、`ModelRegistry` 用の判定、構造体型、`const fn`
- 互換: `fandhe-ai =0.15.0` に対して追加のみ。新規 `unsafe`・依存・`pub use` 文の新設なし。tolerance・baseline は不変。

## 9. 所有者へ戻す論点（#4429）

1. 公開関数を足すか（足さない場合は現状の写しと実行時検証を保って #4427 を close）
2. 名前・置き場所
3. 分割か 1 つの `bool` か
4. `const fn` にしない判断
5. D4 のクロス型検査を CI に足すか
6. `ModelRegistry` 用の判定を対象外とすること

## 10. セキュリティ観点

- 判定関数は情報を返すだけで、`load_model` の fail-closed（非対応環境の `Unsupported`・no-follow・`(dev, ino)` 照合）を弱めない。判定を見て検査を飛ばす経路を facade 内に作らない。
- 判定は cfg によるコンパイル時の値で、環境変数・設定からは変えられない。依存追加なし。
- 判定と実装を同じ cfg 項目に同居させ、実際は読めるのに拒否する（または逆）ずれを構造上なくす。

## 11. スコープ外・後続

- #4429（承認）、#4430（facade 実装）、#4431（example・site）
- `ModelRegistry` の対応判定の公開（条件が別。必要なら所有者判断で起票）
- `check-cross.sh`／`ci.yml` への facade クロス型検査の追加: macOS は #4620 で対応済み。aarch64 Linux は所有者判断で現状維持（GB10 実機。§6）
- `compat-api-scope.md` §5 の記録（承認後）
- Windows 向け no-follow 実装（既存の別件）

## 12. 実装記録（イシュー #4430）

- 実装: `fs_guard` の葉のオープンを項目単位の cfg モジュール `leaf_open`（対応側・非対応側）へ移し、`LEAF_OPEN_SUPPORTED` がその値を読む。`compat::model_io` に `SAVE_SUPPORTED = cfg!(unix)`・`const _: () = assert!(!LEAF_OPEN_SUPPORTED || SAVE_SUPPORTED)`・公開関数 `model_save_supported`／`model_load_supported`（`#[must_use]`・非 `const`）を置いた。`compat/mod.rs` の既存 `pub use model_io::{..}` へ 2 名を足しただけで、`pub use` 文は新設していない。
- 判断（契約に実装を合わせた点）: 従来の `load_model` は `open_leaf_checked` が `symlink_metadata` を先に呼ぶため、非対応環境で manifest が無いと `NotFound`、リンクやディレクトリだと `InvalidInput` を返し、承認した契約（`false` なら常に `Io(Unsupported)`・何も読まない）を満たさなかった。そこで `load_model`／`load_functional_model` の先頭に `load_platform_check()` を置き、ファイルシステムに触れる前に `Unsupported` で拒否する。対応環境の挙動は変わらない。`ModelRegistry` の経路は変えていない。
- テスト: `tests/compat_model_io_support.rs`（判定関数の値から期待値を導き、save／load・Functional 版の実挙動と突き合わせる。cfg を付けず全ターゲットで型検査される）、`fs_guard` の単体テスト 3 本を `LEAF_OPEN_SUPPORTED` で分岐する 1 本へ統合、`api_surface.rs` を 5 名形へ更新。
- 検証: x86_64 Linux で fmt・clippy（`-D warnings`）・`cargo test -p fandhe-ai`・`make check-cross-windows-interop`・`cargo check -p fandhe-ai --tests --target aarch64-apple-darwin`（型検査のみ）。`aarch64-unknown-linux-gnu` の型検査はクロス C ビルドで失敗し、**未検証**。
- 未実施（人の作業）: Mac mini（macOS）と GB10（aarch64 Linux）での `cargo check -p fandhe-ai --tests`・`cargo test -p fandhe-ai --test compat_model_io_support`・`fs_guard` の単体テストの実行。CI（`check-cross.sh`・`ci.yml`・ruleset）は変えていない。
