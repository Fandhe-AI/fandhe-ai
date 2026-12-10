# ライセンス可否表（TASK-1.3）

REQ-1（`docs/spec/archive/04-requirements.pre-behavior.md:61` のライセンス要件）・
`.claude/rules/deps-policy.md`
に基づき、許容依存区分のうち本体 workspace の直接依存として許容する 11 区分（第 1〜8 区分・第 10〜12 区分。第 10 区分 `libc` の直接依存としての実追加は PR #2348、第 11 区分 `ureq` の追加はイシュー #3124、第 12 区分 `libloading` の直接依存化はイシュー #3154）とその推移的依存の可否を記録する（第 9 区分〈ベンチ比較対象〉は 8a・8b・9 節で扱う）。
`docs/spec/01-brainstorm.md:149-163` の判断軸 a〜e に基づく境界判断も参照する。

## 1. 目的・適合基準

- 適合基準は **MIT OR Apache-2.0 系**とする（`objc2-metal` は Zlib OR Apache-2.0 OR MIT の三重ライセンス。deps-policy.md）
- 旧 issue #2 の教訓により、**feature 除外による回避を推定で記述しない**。有効化しうる feature 組合せごとに `cargo tree` を実測し、個別に適合確認する（本ファイル 3〜4 節）
- MPL-2.0 等コピーレフトの推移的混入は実測で監視する（6 節）

## 2. 直接依存として許容する 11 区分（第 1〜8・第 10〜12 区分）の可否表

crates.io の `license` フィールドを `cargo metadata --locked` 経由で実確認した（実測方法は 7 節）。

| 区分 | クレート | 固定バージョン | ライセンス | 可否 | 判断軸（根拠） |
|------|---------|---------------|-----------|------|---------------|
| CUDA | `cudarc` | `=0.19.8`（`driver`/`nvrtc`/`dynamic-loading`/`cuda-13000`/`f16`） | MIT OR Apache-2.0 | 可 | a, d, e（`docs/spec/01-brainstorm.md:181`）。ドライバ FFI の自作は unsafe 面積増のみで差別化にならない |
| Metal | `objc2` | `=0.6.4` | MIT | 可 | a, d, e |
| Metal | `objc2-foundation` | `=0.3.2` | MIT | 可 | a, d, e |
| Metal | `objc2-metal` | `=0.3.2` | Zlib OR Apache-2.0 OR MIT | 可 | a, d, e。三重ライセンスのうち MIT を選択すれば直接依存として許容する 11 区分（第 1〜8・第 10〜12 区分）の適合基準（MIT OR Apache-2.0 系）と両立する |
| 相互運用 | `safetensors` | `=0.7.0` | Apache-2.0 | 可 | c, e（`docs/spec/01-brainstorm.md:183`）。ワイヤフォーマット処理のみに使用（テンソルへのマッピングは自作）。`crates/onnx-interop`（公開名 `fandhe-ai-onnx-interop`。#1963）内で使用 |
| 相互運用 | `prost` | `=0.14.4` | Apache-2.0 | 可 | c（`docs/spec/01-brainstorm.md:184`）。protobuf デコードのみ。`prost-build`（`protoc` ビルド時依存）は使わない。`crates/onnx-interop`（公開名 `fandhe-ai-onnx-interop`。#1963）内で使用 |
| シリアライズ | `serde` | `=1.0.230`（`derive`） | MIT OR Apache-2.0 | 可 | a。構造化データのシリアライズ |
| シリアライズ | `serde_json` | `=1.0.157` | MIT OR Apache-2.0 | 可 | a |
| CPU 並列 | `rayon` | `=1.12.0` | MIT OR Apache-2.0 | 可 | c（`docs/spec/01-brainstorm.md:185`）。PoC-v2-1 で naive/blocked 比 約 6〜8.5 倍改善を実測 |
| 数値型 | `half` | `=2.7.1` | MIT OR Apache-2.0 | 可 | a |
| ベンチ | `criterion` | `=0.8.2` | Apache-2.0 OR MIT | 可 | c。`dev-dependencies` 限定（deps-policy.md） |
| OS FFI（第 10 区分） | `libc` | `=0.2.189` | MIT OR Apache-2.0 | 可 | a, d, e。`cargo metadata --locked` 実測（`crates.io` `license` フィールド）。`onnx-interop` の external data（イシュー #2347）の安全なファイルオープン（`openat`／`openat2`）用途に限定し `[target.'cfg(unix)'.dependencies]` で `cfg(unix)` 限定（依存の実追加は PR #2348。`libc 0.2.189` は追加前から `Cargo.lock` に推移的依存として存在し、ライセンスは本体 workspace の既存監査対象）。手書きの `openat` フラグ定数は Linux で CPU アーキテクチャごとに値が異なり、x86 専用の値のまま aarch64 Linux でビルドするとシンボリックリンク拒否が機能しない実装バグを生んでいたため、自作せず libc の定数・`syscall` を使う（ドライバ FFI 同様、この領域の自作は unsafe 面積増のみで安全性の向上にならない） |
| HTTP／TLS（第 11 区分） | `ureq`（`default-features = false`・`native-tls`＋`vendored`） | `=3.4.2` | MIT OR Apache-2.0 | 可 | a, d, e。`cargo metadata --locked` 実測（イシュー #3124）。`facade` の `[target.'cfg(unix)'.dependencies]` 限定・HTTPS 取得用途限定（＋`crates/hf-hub` の HF Hub API の JSON 取得。#3393）。allow 追加は `CDLA-Permissive-2.0`（`webpki-root-certs`）のみ。OpenSSL（`openssl-src`）の静的同梱と脆弱性対応は 6 節・末尾の追加実測を参照。承認根拠は #3123 所有者コメント 6111756315 の委任条項（`docs/model-download-design.md` §16.8・§17） |
| 動的ロード（第 12 区分） | `libloading`（default feature） | `=0.9.0` | ISC | 可 | a, d, e（判断軸は「ビルド時リンクなし・新規 crate なし・cudarc と同じ版」）。`crates/backend-rocm` の無条件依存・HIP／HIPRTC の動的ロード用途限定。ISC は `deny.toml` の allow に既存で、`cfg-if`・`windows-link`（MIT OR Apache-2.0）は既に lock にある。承認根拠は、方式・区分が 2026-10-12 の #3153 所有者コメント 6111762873、具体構成が 2026-10-18 の #3154 所有者コメント 6243795398（<https://github.com/Fandhe-AI/fandhe-ai/issues/3154#issuecomment-6243795398>）。実測は `docs/backend-rocm-hip-ffi-decision.md` §5 と末尾の追加実測（#3154）を参照 |

すべて MIT OR Apache-2.0 系（`objc2-metal` のみ三重ライセンス）であり、商用配布・改変・再頒布に適合する。

## 3. feature 組合せの実測範囲の定義

「有効化しうる feature 組合せ」を推定で除外しないため、まず組合せの軸そのものを実測で確定する。

- **自作 9 クレートは `[features]` を宣言していない**（cfg ベースのバックエンド切替方針。PoC-v2-5。`.claude/rules/coding-rust.md`）。実測:

  ```
  $ grep -rn '\[features\]' crates/*/Cargo.toml
  （該当なし）
  ```

- **依存側の feature は `[workspace.dependencies]`（`Cargo.toml:36-` 以降）で固定**されており、member（各 crate）側からは変更できない（`default-features = false` を workspace 側で確定させている理由も同ファイルに記載）。よって「有効化しうる組合せ」を member 側で自由に選べる余地はない
- 上記 2 点により、実測すべき組合せ軸は次の 3 つに帰着する（この帰着自体を実測で裏付ける。推定ではない）:
  1. **ターゲット triple 差**: `objc2`・`objc2-foundation`・`objc2-metal` は `cfg(target_os = "macos")` 限定（deps-policy.md）。Linux 系ターゲットでは依存グラフに現れないことを実測する
  2. **dev エッジ有無**: `criterion` は `bench-harness` の `dev-dependencies` 限定。通常ビルドの依存グラフに含まれないことを実測する
  3. **Cargo.lock 全域**: `cargo deny check`・依存禁止検査（deps-forbidden）は Cargo.lock 全体を対象とするため、上記 1・2 の和集合を上限とする全パッケージ集合をライセンス集計の対象とする（5 節）
  4. **`cfg(unix)` の target 依存（イシュー #3124）**: `facade` の `ureq`・`libc` は `[target.'cfg(unix)'.dependencies]` のため、ターゲット triple 差の軸に「Windows（`x86_64-pc-windows-msvc`）では依存ツリーに現れない」ことが加わる（実測は末尾の追加実測）

## 4. 推移的依存の `cargo tree` 実測記録

実測環境・コミット SHA は 7 節を参照。すべて `--locked` を付与し Cargo.lock を書き換えていない。

| # | コマンド | 結果要約 |
|---|---------|---------|
| 1 | `cargo tree --locked --workspace -e normal,build --target x86_64-unknown-linux-gnu` | 全 93 行。パッケージ集合は #2 と完全一致（`diff` で確認）。`objc2` 系 0 件 |
| 2 | `cargo tree --locked --workspace -e normal,build --target aarch64-unknown-linux-gnu` | #1 と `diff` して差分なし（DGX Spark GB10 実機系列も同一構成） |
| 3 | `cargo tree --locked --workspace -e normal,build --target aarch64-apple-darwin` | 全 113 行。`objc2`/`objc2-foundation`/`objc2-metal`/`objc2-core-foundation`/`dispatch2` 系が新規出現（`grep -c objc2` で 12 件）。他は #1 と共通 |
| 4 | `cargo tree --locked --workspace -e normal,build,dev` | #1 に加え `bench-harness` の `[dev-dependencies]` として `criterion v0.8.2` 以下のサブツリー（`alloca`・`clap`・`plotters`・`regex` 等）が追加出現。コピーレフトライセンスの新規混入なし |
| 5 | `cargo metadata --locked --format-version 1` によるライセンス集計 | 5 節参照。Cargo.lock 全域（上記 1〜4 の上限集合）を対象とする |
| 6 | `cargo tree --locked -p cudarc -e normal,build`（イシュー #412。`cuda-13000` feature 込みの現行 `[workspace.dependencies]` 構成） | `cudarc v0.19.8` の直接依存は `half v2.7.1`・`libloading v0.9.0` の 2 件のみ（`cuda-13000` は API バージョン feature でありサブツリーの依存パッケージを追加しない）。推移的依存（`num-traits`・`rand`／`rand_chacha`／`rand_core`・`rand_distr`・`zerocopy`／`zerocopy-derive`・`getrandom`・`libc`・`cfg-if`・`libm`・`autocfg`・`proc-macro2`・`quote`・`syn`・`unicode-ident`・`ppv-lite86` 等）はすべて 5 節のライセンス分布（MIT OR Apache-2.0 系・許諾的ライセンス）の範囲内。コピーレフト（GPL/LGPL/MPL）の新規混入なし |

いずれも実行時に `Cargo.lock` が変更されていないこと（`git status` で無差分）を確認済み。

## 5. `cargo metadata --locked` によるライセンス集計（Cargo.lock 全域）

対象は自作 9 クレートを含む全 113 パッケージ（外部 104・自作 9）。外部 104 パッケージの `source` は
すべて `registry+https://github.com/rust-lang/crates.io-index`（crates.io 限定。git 依存・代替レジストリなし）。

外部 104 パッケージのライセンス分布:

| ライセンス式 | 件数 |
|-------------|------|
| MIT OR Apache-2.0 | 58 |
| MIT | 14 |
| Apache-2.0 OR MIT | 6 |
| Apache-2.0 | 6 |
| MIT/Apache-2.0 | 4 |
| Unlicense OR MIT | 3 |
| Zlib OR Apache-2.0 OR MIT | 3 |
| Unlicense/MIT | 2 |
| Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | 2 |
| BSD-2-Clause OR Apache-2.0 OR MIT | 2 |
| Zlib | 1 |
| ISC | 1 |
| MIT OR Apache-2.0 OR LGPL-2.1-or-later | 1 |
| (MIT OR Apache-2.0) AND Unicode-3.0 | 1 |

**GPL / LGPL / MPL を含むライセンス式の全件**（`license` フィールドの部分一致検索）:

- `r-efi v5.3.0`: `MIT OR Apache-2.0 OR LGPL-2.1-or-later` の 1 件のみ。個別判断は 6 節を参照
- 上記以外に GPL・LGPL・MPL を含む式は **0 件**（コピーレフトの単独ライセンス・AND 結合による強制混入は検出されず）

## 6. 個別判断の記録

- **`r-efi v5.3.0`**（`getrandom` の UEFI ターゲット向け依存。`MIT OR Apache-2.0 OR LGPL-2.1-or-later`）: OR 選択のライセンス式であり、MIT を選択すれば LGPL の条件（動的リンク・ソース開示義務等）を負わない。本リポの対象ターゲット（Linux／macOS／CUDA／Metal）では UEFI 経路が到達しないため実質的な影響もない。MIT 選択により適合と判断する
- **`unicode-ident v1.0.24`**（`(MIT OR Apache-2.0) AND Unicode-3.0`）: AND 結合だが、Unicode-3.0 は Unicode Character Database（データファイル）由来の許諾的ライセンスであり、商用利用・改変・再頒布を妨げない（帰属表示のみ要求）。適合と判断する
- **`libloading v0.9.0`**（ISC）: MIT 相当の短文許諾ライセンス。適合と判断する
- **`foldhash v0.2.0`**（Zlib）: 許諾的ライセンス。適合と判断する
- **`objc2-metal`/`objc2-core-foundation`/`dispatch2`**（Zlib OR Apache-2.0 OR MIT）: 2 節の `objc2-metal` と同様、MIT を選択すれば適合する
- **`memchr`等**（Unlicense OR MIT）: MIT を選択すれば適合する
- **`zerocopy v0.8.56`**（BSD-2-Clause OR Apache-2.0 OR MIT）: MIT を選択すれば適合する
- **`webpki-root-certs v1.0.10`**（`CDLA-Permissive-2.0`。イシュー #3124 で v1.0.9 を実測、2026-10-21 に RUSTSEC-2026-0383 対応で v1.0.10 へ更新。末尾の追加実測を参照）: Mozilla のルート証明書一覧を収めたデータクレートで、許諾的なデータライセンス（コピーレフトではない）。`native-tls` feature が必ず含める。`deny.toml` の allow へ `CDLA-Permissive-2.0` を追加した（今回の allow 追加はこの 1 識別子のみ）
- **`openssl-src v300.6.1+3.6.3`**（宣言は `MIT/Apache-2.0`。イシュー #3124）: 宣言ライセンスで `cargo deny` が通っても、成果物には OpenSSL 本体（同梱ソースは Apache License 2.0）が静的にリンクされる。Apache-2.0 は allow にあり適合する。OpenSSL の脆弱性対応は `openssl-src` の版更新（依存の更新は人間承認。deps-policy.md）に依存し、システム OpenSSL のように OS の更新では直らない（受容済み）
- **`security-framework v3.7.0`／`core-foundation v0.10.1` 系**（macOS 向け `native-tls` 経路。イシュー #3124）: 実測では `MIT OR Apache-2.0` の式で allow 内（5 節追加実測の分布参照）
- **`wasip2`等**（Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT）: MIT を選択すれば適合する（LLVM 例外条項の受諾は不要）

## 7. 実測環境の記録

- 実測日: 2026-08-06
- `rustc 1.96.0 (ac68faa20 2026-05-25)` / `cargo 1.96.0 (30a34c682 2026-05-25)`
- 対象 `Cargo.lock` のコミット SHA: `63748a677a0800257c8175b8fb8bbf187669cbe1`（origin/main）
- 実測コマンドはすべて worktree ルート（`Cargo.toml` と同階層）で `--locked` 付きで実行し、実行後 `git status` で `Cargo.lock` に差分がないことを確認した

### 追加実測（イシュー #412・`cuda-13000` feature 整合。4 節 #6）

- 実測日: 2026-08-09
- `rustc 1.96.0 (ac68faa20 2026-05-25)` / `cargo 1.96.0 (30a34c682 2026-05-25)`
- 対象 `Cargo.lock` のコミット SHA: `ef221531ec5710c973a26f52f165386117089a31`（origin/main）
- `cargo tree --locked -p cudarc -e normal,build` 実行後 `git status --porcelain` で `Cargo.lock` に差分がないことを確認した

### 追加実測（イシュー #425・zerocopy 記録乖離の解消。6 節）

- 実測日: 2026-08-09
- `rustc 1.96.0 (ac68faa20 2026-05-25)` / `cargo 1.96.0 (30a34c682 2026-05-25)`
- 対象 `Cargo.lock` のコミット SHA: `65dea84463472db78ab5dfcb7205b69cf43f4c1b`（origin/main）
- `cargo metadata --locked --format-version 1` で `zerocopy`／`zerocopy-derive` の `version`・`license` を抽出し、両パッケージとも `v0.8.56`・`BSD-2-Clause OR Apache-2.0 OR MIT`（6 節記載の `v0.8.55` から**バージョンのみ更新、ライセンス式は不変**）であることを確認した。実行後 `git status --porcelain Cargo.lock` で差分がないことを確認した（依存・バージョン自体は変更していない）

## 8a. 本表（1〜8 節）の直接の走査対象外にある第 9 区分の監査（OSS 直接比較ハーネス。イシュー #755）

`scripts/bench/oss-gemm-compare/`（本体 workspace 外の独立 Cargo プロジェクト）の
`matrixmultiply`・`gemm` crate は、許容依存第 9 区分（ベンチ比較対象）として
2026-08-20 に条件付きユーザー承認済みの依存であり、本表 1〜8 節・`deny.toml`
（ルート）の走査対象（本体 workspace の依存グラフ）には含まれないが、監査対象
外の例外ではなく本節（8a）と 9 節で正式に統制する（詳細は 9 節を参照）。適用範囲の
定義・ユーザー承認条件は `.claude/rules/deps-policy.md`「許容依存 10 区分」表の
第 9 区分の行（PR #772 で先行して整備）を正とし、本節では二重管理しない。allow
リストの実体は本表と二重管理せず `scripts/bench/oss-gemm-compare/deny.toml`
冒頭コメントを参照する。設計判断の詳細は `docs/oss-comparison-harness-decision.md`
（イシュー #755）を参照。

### 8a-1. 実測（イシュー #755 review 指摘対応。`matrixmultiply`・`gemm` の実ライセンス）

- 実測日: 2026-08-20
- 対象 `Cargo.lock`: `scripts/bench/oss-gemm-compare/Cargo.lock`
- `cargo deny --manifest-path scripts/bench/oss-gemm-compare/Cargo.toml --locked check --config scripts/bench/oss-gemm-compare/deny.toml licenses sources` の実行結果: `licenses ok, sources ok`
- `cargo metadata --manifest-path scripts/bench/oss-gemm-compare/Cargo.toml --format-version 1` で直接依存 2 crate のライセンス式を抽出（推定記載ではなく実測値）:

| crate | version | license（`cargo metadata` 実測） |
|-------|---------|-----------------------------------|
| `matrixmultiply` | 0.3.11 | `MIT/Apache-2.0` |
| `gemm` | 0.19.0 | `MIT` |

いずれも deny.toml の `[licenses] allow` リスト（MIT・Apache-2.0 等。本表 2 節と同一方針）の範囲内であることを `cargo deny check licenses` が機械検査済み。推移的依存（`gemm-common`・`gemm-f32`・`pulp`・`dyn-stack` 等）を含む全域監査は同コマンドの `sources` 検査と合わせて CI（`ci.yml` の `deps-forbidden` ジョブ「OSS 直接比較ハーネスのライセンス監査」ステップ）で毎回再実行し、本表への転記のみに依拠しない（cargo-deny の fail-closed 機械検査が一次情報源）。

### 8b. 第 9 区分の適用範囲拡張の監査（フレームワーク横並びベンチ。PR #915）

`scripts/bench/framework-compare/`（本体 workspace 外の独立 Cargo workspace）の
`burn`・`candle-core`・`fandhe-ai`（crates.io 公開版の自社クレート）は、許容依存
第 9 区分（ベンチ比較対象）の適用範囲拡張として 2026-08-28 にユーザー承認済み
（承認記録・設計判断は `docs/framework-compare-harness-decision.md`）。適用範囲の
定義は `.claude/rules/deps-policy.md`「許容依存 10 区分」表を正とし本節では二重管理
しない。allow リストの実体は `scripts/bench/framework-compare/deny.toml` 冒頭
コメントを参照する（比較対象の推移的依存に含まれる MPL-2.0・CC0-1.0・BSL-1.0 を
**本 workspace 限定**で許容。`CDLA-Permissive-2.0` はルート `deny.toml` と同一識別子を写したもの。ルート `deny.toml`・本表 2 節の適合基準は変更しない）。

実測（2026-08-28。`fandhe-ai` を `=0.4.0` へ更新後の 2026-08-29 再実測をイシュー #982 で追記。
`=0.5.0` へ更新後の 2026-08-31 再実測をイシュー #1011 で追記。
`=0.6.0` へ更新後の 2026-09-02 再実測を v0.6.0 リリースサイクルで追記。
`=0.7.0` へ更新後の 2026-09-06 再実測を v0.7.0 リリースサイクル〈イシュー #1185〉で追記。
`=0.8.0` へ更新後の 2026-09-10 再実測をイシュー #1487 で追記。
`=0.9.0` へ更新後の 2026-09-17 再実測を v0.9.0 リリースサイクルで追記。
`=0.10.0` へ更新後の 2026-10-03 再実測を v0.10.0 リリースサイクルで追記。
`=0.11.0` へ更新後の 2026-10-10 再実測を v0.11.0 リリースサイクルで追記。
`=0.12.0` へ更新後の 2026-10-27 再実測を v0.12.0 リリースサイクル〈#3271〉で追記。
`=0.13.0` へ更新後の 2026-10-31 再実測を v0.13.0 リリースサイクルで追記。
`=0.14.0` へ更新後の 2026-11-05 再実測を v0.14.0 リリースサイクル〈#3873〉で追記。
`=0.15.0` へ更新後の 2026-11-14 再実測を v0.15.0 リリースサイクル〈#4176〉で追記。
`=0.17.1` へ更新後の 2026-12-07 再実測を v0.17.1 リリースサイクルで追記。v0.16.0・0.17.0 ではピンを更新していない）:

- 対象 `Cargo.lock`: `scripts/bench/framework-compare/Cargo.lock`
- `cargo deny --manifest-path scripts/bench/framework-compare/Cargo.toml --locked check --config scripts/bench/framework-compare/deny.toml advisories bans licenses sources` の実行結果（2026-12-07 再実測）: `advisories ok, bans ok, licenses ok, sources ok`
- `cargo metadata --manifest-path scripts/bench/framework-compare/Cargo.toml --format-version 1 --locked` で直接依存 3 crate のライセンス式を抽出（推定記載ではなく実測値。2026-12-07 再実測。`fandhe-ai` 以外の 2 crate は 2026-10-03 から変更なし）:

| crate | version | license（`cargo metadata` 実測） |
|-------|---------|-----------------------------------|
| `burn` | 0.21.0 | `MIT OR Apache-2.0` |
| `candle-core` | 0.11.0 | `MIT OR Apache-2.0` |
| `fandhe-ai` | 0.17.1 | `MIT OR Apache-2.0`（2026-12-07 に `=0.15.0` から更新。v0.17.1 リリースサイクル。直接依存 3 crate のライセンス式に変更なし） |

v0.10.0 では自社クレート `fandhe-ai-onnx-interop`（初回公開）が facade の通常依存として加わったため、`Cargo.lock` へ新規の推移的依存を実測した（`cargo metadata --locked` の `license` フィールド。2026-10-03）。追加は自社 1 crate と、第 3 区分（相互運用）の承認済み依存 `prost` のみで、他の外部依存の追加はない（`libc`・`safetensors` は既存エントリ。`safetensors 0.7.0` は既存の別版と並存）:

| crate | version | license（`cargo metadata` 実測） |
|-------|---------|-----------------------------------|
| `fandhe-ai-onnx-interop` | 0.17.1 | `MIT OR Apache-2.0` |
| `prost` | 0.14.4 | `Apache-2.0` |
| `prost-derive` | 0.14.4 | `Apache-2.0` |

v0.11.0 へのピン更新（2026-10-10）では `Cargo.lock` の差分は自社 7 クレートの版・checksum のみで、外部依存の追加・更新・削除はない。上表の `fandhe-ai-onnx-interop` は 0.11.0 へ更新（ライセンス式 `MIT OR Apache-2.0` に変更なし）、`prost`・`prost-derive` は 0.14.4 のまま。

v0.12.0 へのピン更新（2026-10-27・#3271。承認記録は `docs/framework-compare-harness-decision.md` 4 節）では、`Cargo.lock` の差分は自社 7 クレートが 0.11.0 → 0.12.0、外部 crate が 20 件の追加（削除 0・既存外部 crate の版更新 0）となった。20 件は facade 0.12.0 の `cfg(unix)` 依存 `ureq`（`native-tls`＋`vendored`。第 11 区分）とその依存閉包に属し、全件が本体ルート `Cargo.lock`（v0.12.0）と同じ版・同じ checksum である（機械検査で確認）。ライセンス式は `cargo metadata --locked` の実測（2026-10-27）。新しいライセンス識別子は `CDLA-Permissive-2.0`（`webpki-root-certs`）のみで、ルート `deny.toml` の同一識別子を写して allow へ追加した（本 workspace 限定の追加ではない。判断は 6 節と追加実測〈#3124〉を参照し再説明しない）。`cargo deny ... advisories bans licenses sources` は `advisories ok, bans ok, licenses ok, sources ok`（`chacha20 0.10.1` の yanked warning は変更前から存在する既存のもの）:

| crate | version | license（`cargo metadata` 実測） |
|-------|---------|-----------------------------------|
| `base64` | 0.23.1 | `MIT OR Apache-2.0`（既存の別版と並存） |
| `core-foundation` | 0.10.1 | `MIT OR Apache-2.0` |
| `der` | 0.8.2 | `Apache-2.0 OR MIT` |
| `foreign-types` | 0.3.2 | `MIT/Apache-2.0` |
| `foreign-types-shared` | 0.1.1 | `MIT/Apache-2.0` |
| `native-tls` | 0.2.18 | `MIT OR Apache-2.0` |
| `openssl` | 0.10.81 | `Apache-2.0` |
| `openssl-macros` | 0.1.1 | `MIT/Apache-2.0` |
| `openssl-probe` | 0.2.1 | `MIT OR Apache-2.0` |
| `openssl-src` | 300.6.1+3.6.3 | `MIT/Apache-2.0`（同梱の OpenSSL は Apache-2.0。Linux target の build-dependency のみ） |
| `openssl-sys` | 0.9.117 | `MIT` |
| `pem-rfc7468` | 1.0.0 | `Apache-2.0 OR MIT` |
| `schannel` | 0.1.29 | `MIT` |
| `security-framework` | 3.7.0 | `MIT OR Apache-2.0` |
| `security-framework-sys` | 2.17.0 | `MIT OR Apache-2.0` |
| `ureq` | 3.4.2 | `MIT OR Apache-2.0` |
| `ureq-proto` | 0.6.4 | `MIT OR Apache-2.0` |
| `utf8-zero` | 0.8.1 | `MIT OR Apache-2.0` |
| `vcpkg` | 0.2.15 | `MIT/Apache-2.0` |
| `webpki-root-certs` | 1.0.10 | `CDLA-Permissive-2.0` |

上表の `fandhe-ai-onnx-interop` は 0.12.0 へ更新（ライセンス式に変更なし）。

v0.13.0 へのピン更新（2026-10-31。承認記録は `docs/framework-compare-harness-decision.md` 4 節）では、`Cargo.lock` の差分は自社 7 クレートが 0.12.0 → 0.13.0（版・checksum のみ）で、外部 crate の追加・削除・版更新はない（パッケージ数 658 のまま。`cargo update -p fandhe-ai --precise 0.13.0` は一部の Windows 向け `windows-sys` 参照〈`colored`・`errno`・`quinn-udp`・`rustix`・`tempfile`・`winapi-util` の 0.52.0 → 0.61.2 の辺のみ。どちらの版も既存エントリ〉も付け替えたが、`--locked` で不要と確認できたため採用せず、元の辺を維持した）。ライセンス式は `cargo metadata --manifest-path scripts/bench/framework-compare/Cargo.toml --format-version 1 --locked` の実測（2026-10-31）で、自社 7 クレート（`fandhe-ai`・`-autodiff`・`-backend-cpu`・`-backend-cuda`・`-backend-metal`・`-onnx-interop`・`-tensor-core`）はいずれも `MIT OR Apache-2.0`（0.12.0 から変更なし）。新しいライセンス識別子はなく、ハーネス専用 `deny.toml` の allow は変更していない。`cargo deny --manifest-path scripts/bench/framework-compare/Cargo.toml --locked check --config scripts/bench/framework-compare/deny.toml` は `advisories ok, bans ok, licenses ok, sources ok`（`chacha20 0.10.1` の yanked warning は変更前から存在する既存のもの）。

v0.14.0 へのピン更新（2026-11-05。承認記録は `docs/framework-compare-harness-decision.md` 4 節）では、`Cargo.lock` の差分は自社 7 クレートが 0.13.0 → 0.14.0（版・checksum）と、facade の通常依存になった自社 `fandhe-ai-backend-rocm 0.14.0` の新規 1 件のみで、外部 crate の追加・削除・版更新はない（`name` 行数 657 → 658。増分は自社 1 件）。`fandhe-ai-backend-rocm` の依存は自社 `fandhe-ai-backend-cpu`・`fandhe-ai-tensor-core` と第 12 区分の `libloading 0.9.0`（cudarc 経由で既に lock にある同版・同 checksum）のみ。ライセンス式は `cargo metadata --manifest-path scripts/bench/framework-compare/Cargo.toml --format-version 1 --locked` 相当の確認（`fandhe-ai-backend-rocm-0.14.0/Cargo.toml` の `license`）で `MIT OR Apache-2.0`、他の自社 7 クレートも `MIT OR Apache-2.0`（変更なし）。新しいライセンス識別子はなく、ハーネス専用 `deny.toml` の allow は変更していない。`cargo deny --manifest-path scripts/bench/framework-compare/Cargo.toml --locked check --config scripts/bench/framework-compare/deny.toml advisories bans licenses sources` は `advisories ok, bans ok, licenses ok, sources ok`（`chacha20 0.10.1` の yanked warning と duplicate warning は変更前から存在する既存のもの）。`cargo update -p fandhe-ai --precise 0.14.0` が付随して書き換えた `windows-sys` の辺（0.52.0 → 0.61.2）は前回同様に採用せず元の辺を維持した。

v0.15.0 へのピン更新（2026-11-14。承認記録は `docs/framework-compare-harness-decision.md` 4 節）では、`Cargo.lock` の差分は自社 8 クレート（`fandhe-ai` と推移的依存の自社 7 件）が 0.14.0 → 0.15.0（版・checksum のみ）で、外部 crate の追加・削除・版更新はない（`name` 行数 658 のまま）。ライセンス式は `cargo metadata --manifest-path scripts/bench/framework-compare/Cargo.toml --format-version 1 --locked` の `license` フィールドで自社 8 クレートとも `MIT OR Apache-2.0`（変更なし）。新しいライセンス識別子はなく、ハーネス専用 `deny.toml` の allow は変更していない。`cargo deny --manifest-path scripts/bench/framework-compare/Cargo.toml --locked check --config scripts/bench/framework-compare/deny.toml advisories bans licenses sources` は `advisories ok, bans ok, licenses ok, sources ok`（`chacha20 0.10.1` の yanked warning と duplicate warning は変更前から存在する既存のもの）。`cargo update -p fandhe-ai --precise 0.15.0` が付随して書き換えた `windows-sys` の辺（0.52.0 → 0.61.2）は前回同様に採用せず元の辺を維持した。

v0.17.1 へのピン更新（2026-12-07。承認記録は `docs/framework-compare-harness-decision.md` 4 節。v0.16.0・0.17.0 ではピンを更新していない）では、`Cargo.lock` の差分は自社 8 クレート（`fandhe-ai` と推移的依存の自社 7 件）が 0.15.0 → 0.17.1（版・checksum のみ）で、外部 crate の追加・削除・版更新はない（`name` 行数 658 のまま）。ライセンス式は `cargo metadata --manifest-path scripts/bench/framework-compare/Cargo.toml --format-version 1 --locked` の `license` フィールドで自社 8 クレートとも `MIT OR Apache-2.0`（変更なし）。新しいライセンス識別子はなく、ハーネス専用 `deny.toml` の allow は変更していない。`cargo deny --manifest-path scripts/bench/framework-compare/Cargo.toml --locked check --config scripts/bench/framework-compare/deny.toml advisories bans licenses sources` は `advisories ok, bans ok, licenses ok, sources ok`（warning の `chacha20 0.10.1`・`pin-project-lite 0.2.17` の yanked と duplicate は変更前から存在する既存のもの）。`cargo update -p fandhe-ai --precise 0.17.1` が付随して書き換えた `windows-sys` の辺（0.52.0 → 0.61.2）は前回同様に採用せず元の辺を維持した。

dependabot PR #2959（2026-10-11 所有者承認。承認記録は `docs/framework-compare-harness-decision.md` 4 節）では推移的依存 `rustls` を 0.23.43 から 0.23.45 へ更新した。同じ依存解決で `tempfile` の `getrandom` 参照が 0.4.3 から既存エントリの 0.3.4 へ切り替わる（crate の追加・削除はない）。ライセンス式は `cargo metadata --locked` で実測し、更新前から変更はない（2026-10-11）。`cargo deny ... advisories bans licenses sources` の再実測結果は `advisories ok, bans ok, licenses ok, sources ok`:

| crate | version | license（`cargo metadata` 実測） |
|-------|---------|-----------------------------------|
| `rustls` | 0.23.46 | `Apache-2.0 OR ISC OR MIT`（2026-10-14 に 0.23.45 から更新。PR #3300） |
| `tempfile` | 3.27.0 | `MIT OR Apache-2.0` |
| `getrandom` | 0.3.4 | `MIT OR Apache-2.0` |

PR #3300（2026-10-14 所有者承認。承認記録は `docs/framework-compare-harness-decision.md` 4 節）では、RustSec 勧告 RUSTSEC-2026-0346〜0349（rustls 0.23.46 未満が対象。0.23.46 で修正）に対応するため推移的依存 `rustls` を 0.23.45 から 0.23.46 へ更新した。`Cargo.lock` の差分は `rustls` の版・checksum のみで、crate の追加・削除や他の依存の更新はない。上表の `rustls` は 0.23.46 へ更新した。ライセンス式は `cargo metadata --locked` の実測と crates.io の公開情報の両方で `Apache-2.0 OR ISC OR MIT` であり、0.23.45 から変更はない（2026-10-14）。`cargo deny ... advisories bans licenses sources` の再実測結果は `advisories ok, bans ok, licenses ok, sources ok`（2026-10-14）。

yank 解消の更新（2026-12-10。所有者承認。承認記録は `docs/framework-compare-harness-decision.md` 4 節）では、推移的依存 `chacha20` を 0.10.1 から 0.10.2、`pin-project-lite` を 0.2.17 から 0.2.19、`serde`・`serde_core`・`serde_derive` を 1.0.229 から 1.0.230 へ更新した（`cargo update -p <name>@<version>` で狙った版だけ。更新前の 5 件は crates.io で yank 済み）。`Cargo.lock` の差分はこの 5 件の版・checksum のみで、crate の追加・削除はない。2026-12-10 の実測（実測の根拠は末尾の「追加実測（yank 解消・2026-12-10）」に同じ手順で記録）:

| crate | version | license（`cargo metadata --locked` 実測） | crates.io の公開日（UTC） | ネイティブビルド |
|-------|---------|------------------------------------------|--------------------------|------------------|
| `chacha20` | 0.10.2 | `MIT OR Apache-2.0` | 2026-08-27 | なし（`build = false`。C/C++・プリビルドバイナリなし） |
| `pin-project-lite` | 0.2.19 | `Apache-2.0 OR MIT` | 2026-12-02 | なし（`build = false`） |
| `serde` | 1.0.230 | `MIT OR Apache-2.0` | 2026-12-08 | `build.rs` あり（rustc の版検出と `OUT_DIR` への定型ファイル生成のみ。C/C++・プリビルドバイナリの取得なし） |
| `serde_core` | 1.0.230 | `MIT OR Apache-2.0` | 2026-12-08 | `build.rs` あり（`serde` と同じ内容・目的） |
| `serde_derive` | 1.0.230 | `MIT OR Apache-2.0` | 2026-12-08 | なし（`build = false`。proc-macro） |

`cargo deny --manifest-path scripts/bench/framework-compare/Cargo.toml --locked check --config scripts/bench/framework-compare/deny.toml advisories bans licenses sources` の再実測結果は `advisories ok, bans ok, licenses ok, sources ok`（2026-12-10）。ライセンス式は更新前の版から変更なく、新しいライセンス識別子はない。`deny.toml` の allow・ignore と承認済みピン（burn 0.21.0・candle-core 0.11.0・fandhe-ai 0.17.1）は変更していない。

推移的依存を含む全域監査は CI（`ci.yml` の `deps-forbidden` ジョブ
「フレームワーク横並びベンチの依存監査」ステップ）で毎回再実行し、本表への転記
のみに依拠しない（cargo-deny の fail-closed 機械検査が一次情報源）。同 workspace の
`Cargo.lock` は禁止リスト grep の対象外だが、`scripts/check-forbidden-deps.sh
lock-all` の専用契約検査（存在・`[workspace]` 隔離・承認済みピンのドリフト検出）が
fail-closed で適用される。

## 8. 運用

- 依存の追加・更新は本表の更新とセットで行う（**ユーザー承認必須**。REQ-5・deps-policy.md）
- `deny.toml` の `[licenses]` allow リストの変更（新規ライセンス式の許可）も同じ承認フローに従う。allow リストは本表 5 節の実測結果をそのまま運用化したものであり、単独での緩和は行わない
- MPL-2.0 等コピーレフト混入の監視は CI の `deny` ジョブ（`cargo deny --locked check licenses sources`）で継続する
- `deny.toml` の `[licenses]` は `include-dev = true` を明示する。既定値（`false`）のままだと `criterion`（`bench-harness` の `dev-dependencies` 限定）とその推移的依存サブツリーがライセンス監査から漏れ、本表が前提とする「Cargo.lock 全域」（3 節・4 節 #4）の実測スコープと不整合になる（PR #211 のレビュー指摘）

## 9. 第 9 区分（ベンチ比較対象。OSS 直接比較ハーネス。イシュー #755）

`matrixmultiply`・`gemm` は `.claude/rules/deps-policy.md`「許容依存 10 区分」表の
第 9 区分（ベンチ比較対象）として正式に許容された依存であり、監査対象外の例外
ではなく、`scripts/bench/oss-gemm-compare/`（`[workspace]` を空テーブルで持つ独立
Cargo プロジェクト）限定で正式に統制される依存として扱う。本表 2 節「直接依存
として許容する 11 区分（第 1〜8・第 10〜12 区分）」は本体 workspace（ルート `Cargo.toml`／`Cargo.lock`）の直接依存のみを
指し、第 9 区分は別枠として本節で扱う。

本表 4〜5 節（`cargo tree`／`cargo metadata` 実測）はルート `Cargo.lock` を対象と
するため、この独立プロジェクトの依存グラフには及ばない。そのため第 9 区分の
ライセンス監査は、本パッケージ専用の `scripts/bench/oss-gemm-compare/deny.toml`
（allow リストは本表 2 節と同一方針）を用い、CI（`ci.yml` の `deps-forbidden`
ジョブ）で `cargo deny --manifest-path scripts/bench/oss-gemm-compare/Cargo.toml
--locked check --config scripts/bench/oss-gemm-compare/deny.toml licenses sources`
を実行することを必須条件とする（`.claude/rules/deps-policy.md` 第 9 区分の行を
参照）。同ハーネスの `Cargo.lock` は依存禁止リスト検査（`scripts/check-forbidden-deps.sh`）
の走査対象にも含める。

**本節時点では `scripts/bench/oss-gemm-compare/` はリポジトリに未追加**であり、
上記の CI 監査ステップ・依存禁止リスト検査の対象化は、第 9 区分を実際に導入する
PR（イシュー #755・PR #770）がマージされる際の必須条件として課す。`matrixmultiply`・
`gemm` の実ライセンス実測値は、PR #770 で記録される
`docs/oss-comparison-harness-decision.md`（イシュー #755）を出典として参照する
（本節では転記しない）。allow リストの実体は本表と二重管理しない
（`scripts/bench/oss-gemm-compare/deny.toml` 冒頭コメント参照）。

## 10. 下書き（未承認・依存未追加）: HTTP／TLS 候補 crate の実測（第 11 区分相当・イシュー #2620）〔正式反映済み（#3124。2 節・末尾の追加実測を参照）。本節は当時の記録として残す〕

モデルの汎用 HTTPS ダウンロード（`docs/model-download-design.md`・イシュー #2088）に必要な HTTP クライアント＋TLS 依存の候補を、承認依頼（#2619／#2621）の材料として実測した下書きである。

- **未承認の下書き**: 本節は 2 節の可否表に含めず、`deny.toml` の allow リストの変更も含意しない。依存は本体 workspace に追加していない。正式反映は承認後に行う。
- 区分番号: `libc` が第 10 区分（2026-09-28）のため、HTTP／TLS は第 11 区分相当。推奨と区分の起案は `docs/model-download-design.md` §14（#2621・未承認。本節の allow 可否には影響しない）。
- 実測日 2026-10-03・基準コミット `eb27531c7ea30354c58c3259d30f91526d60a856`・cargo 1.98.1／cargo-deny 0.19.8。本体 workspace の外の一時パッケージで `cargo tree`／`cargo metadata`／`cargo deny licenses bans sources` を実行（`cargo build` は未実行）。ターゲットは 3 節の軸 1 の 3 種に参考として `x86_64-pc-windows-msvc` を加えた。詳細表・手順・システム要件・MSRV の正は `docs/model-download-design.md` §13 とする（本節で二重管理しない）。

| 候補（固定版） | 直接ライセンス | 現行 allow で `licenses` が通る組合せ | 通らない主因（crate と識別子） |
|---|---|---|---|
| `ureq =3.4.2` | MIT OR Apache-2.0 | `native-tls-no-default`（TLS なしを除く） | rustls 系: `subtle`（BSD-3-Clause）・`webpki-roots`／`webpki-root-certs`（CDLA-Permissive-2.0）。`native-tls`（`native-tls-webpki-roots` 込み）: `webpki-root-certs` |
| `minreq =3.0.0` | ISC | `https-native-tls`・`https-openssl` | rustls 系: `aws-lc-sys`（複合式中の BSD-3-Clause）・`subtle`・`webpki-roots`／`webpki-root-certs` |
| `attohttpc =0.31.0` | **MPL-2.0** | なし | 直接ライセンスが allow 外（feature によらず） |
| `reqwest =0.13.5` | MIT OR Apache-2.0 | なし（`blocking`＋`rustls`／既定とも） | `aws-lc-sys`・`subtle`・`webpki-root-certs`、既定の `charset` は `encoding_rs`（`(Apache-2.0 OR MIT) AND BSD-3-Clause`）。推移依存 90〜108 個 |

- MPL 等コピーレフトの推移的混入は、`attohttpc` の直接ライセンス以外では検出されなかった（全 feature 組合せ×全ターゲット）。
- rustls 系の allow 外は BSD-3-Clause・CDLA-Permissive-2.0 という許容的ライセンスだが、allow 追加はユーザー承認事項（1 節・`.claude/rules/deps-policy.md`）。
- `docs/model-download-design.md` §3 の旧記載のうち `minreq`（Apache-2.0 → 実測 ISC）・`attohttpc`（MIT OR Apache-2.0 → 実測 MPL-2.0）は誤りだったため、同 doc 側で日付付きで是正した。
- `advisories` は未実施（承認後に実施）。
- **2026-10-16 追記（#3122）**: 候補の再実測（feature 組合せ×3 ターゲット・`advisories` 実施済み・コピーレフト混入なし）と、8 節系・6 節相当の追記案は `docs/model-download-design.md` §16（§16.4・§16.10）。正式反映は #3124。本節の下書きと allow は変更していない。

### 追加実測（イシュー #3124・第 11 区分 `ureq` の正式反映）

承認根拠は #3123 所有者コメント 6111756315（2026-10-12）の委任条項（クレート・版・feature・配置は #3122 の実測推奨で進めてよい）。`ureq =3.4.2`（`default-features = false`・`native-tls`＋`vendored`）を `facade` の `[target.'cfg(unix)'.dependencies]` へ追加した後の実測。

- 実測日: 2026-10-16
- `rustc 1.98.1 (48a229cea 2026-09-01)` / `cargo 1.98.1 (797e8a9bc 2026-08-05)` / `cargo-deny 0.19.8`（advisory-db のローカル更新日 2026-10-15）
- 対象 `Cargo.lock` の SHA-1（`sha1sum`）: `3a2009e5dd3e04fe1c4b4633231afe174d324b39`（`origin/main` fe7832f5 からの差分は新しい `[[package]]` と依存リストの行の追加のみ。既存パッケージの `version`／`checksum` の変更なし）
- 実解決版: `ureq 3.4.2`・`ureq-proto 0.6.4`・`native-tls 0.2.18`・`openssl 0.10.81`・`openssl-sys 0.9.117`・`openssl-src 300.6.1+3.6.3`・`webpki-root-certs 1.0.9`・`security-framework 3.7.0`・`core-foundation 0.10.1`・`schannel 0.1.29`（§16 の実測値と同一）

`cargo tree --locked --workspace -e normal,build --target <triple>` の結果:

| ターゲット | 行数 | `ureq` の出現 | `facade` グラフの `libc` |
|---|---|---|---|
| x86_64-unknown-linux-gnu | 164 | あり（`facade` 経由 1 件） | あり |
| aarch64-unknown-linux-gnu | 164 | あり | あり |
| aarch64-apple-darwin | 187 | あり（`security-framework` 系。`vendored` は効かない） | あり |
| x86_64-pc-windows-msvc | 117 | **なし**（`cfg(unix)` 限定のため） | なし |

`cargo metadata --locked --format-version 1`（Cargo.lock 全域）: 全 149 パッケージ（外部 138・自作 11）。外部のライセンス式の分布（件数。5 節〈2026-08-06 時点〉からの増減はこの表を正とする）:

| ライセンス式 | 件数 |
|---|---|
| MIT OR Apache-2.0 | 76 |
| MIT | 16 |
| Apache-2.0 OR MIT | 11 |
| MIT/Apache-2.0 | 9 |
| Apache-2.0 | 7 |
| Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | 4 |
| Unlicense OR MIT | 3 |
| Zlib OR Apache-2.0 OR MIT | 3 |
| Unlicense/MIT | 2 |
| BSD-2-Clause OR Apache-2.0 OR MIT | 2 |
| Zlib | 1 |
| ISC | 1 |
| MIT OR Apache-2.0 OR LGPL-2.1-or-later（`r-efi`。6 節の個別判断どおり MIT を選択） | 1 |
| (MIT OR Apache-2.0) AND Unicode-3.0 | 1 |
| CDLA-Permissive-2.0（`webpki-root-certs`。今回の allow 追加の唯一の識別子） | 1 |

- コピーレフトの部分一致検索（`MPL|GPL|LGPL|AGPL|EPL|CDDL`）: Cargo.lock 全域で `r-efi` の OR 式 1 件のみ。`--filter-platform` 付き（x86_64-linux・aarch64-linux・aarch64-darwin・x86_64-windows-msvc）はいずれも 0 件。ライセンス未記載の外部パッケージは 0 件。
- `--filter-platform` 付きのパッケージ数（全／外部）: x86_64-linux 108／97、aarch64-linux 108／97、aarch64-darwin 115／104、x86_64-windows-msvc 86／75。
- 重複バージョン（`cargo tree --workspace -d`）: `itertools`（0.13.0／0.14.0。`criterion` 由来で既存）・`syn`（2.0.119／3.0.3）。`multiple-versions = "warn"` のため失敗しない。
- `cargo deny --locked check advisories bans licenses sources`: 全項目 ok。`scripts/check-forbidden-deps.sh`（`make deps-forbidden`）: 混入なし。

## 追加実測（イシュー #3130）

- 新しい workspace メンバー `fandhe-ai-hf-hub`（`crates/hf-hub`・`publish = false`）は外部 crate を新規導入しない。直接依存は facade の path 依存と、既存区分（serde／serde_json）の workspace 固定版だけ。
- `Cargo.lock` の差分は `fandhe-ai-hf-hub` の `[[package]]` 1 件の追加のみで、外部パッケージ集合・版に変化はない（2 節の表の数値は変えない）。
- 第 11 区分（`ureq`）の利用クレートは facade だけのまま（HF クレートでの利用は未承認で、#3131 の前提条件）。

## 追加実測（イシュー #3393）

第 11 区分 `ureq` の利用クレートに `fandhe-ai-hf-hub`（`crates/hf-hub`）を加える。承認根拠は #3128 コメント 6220036919（2026-10-16）。上記「追加実測（イシュー #3130）」の「利用クレートは facade だけ」は当時の記録であり、本節で更新する。

- 宣言: `crates/hf-hub/Cargo.toml` の `[target.'cfg(unix)'.dependencies]` に `ureq.workspace = true` だけを置く。版（`=3.4.2`）・feature（`native-tls`・`vendored`）は workspace 継承で不変。
- `Cargo.lock` の差分: `fandhe-ai-hf-hub` の dependencies に `"ureq"` が 1 行増えるだけ。`[[package]]` の追加・版・checksum の変化はない（外部パッケージ集合は不変。2 節の表の数値は変わらない）。
- `cargo tree --locked -p fandhe-ai-hf-hub -e normal --depth 1 --target <T>`: `x86_64-unknown-linux-gnu`・`aarch64-unknown-linux-gnu`・`aarch64-apple-darwin` では hf-hub の直下に `ureq v3.4.2` が出る。`x86_64-pc-windows-msvc` では出ない（`cfg(unix)` で閉じている）。
- `cargo check -p fandhe-ai-hf-hub --locked --target x86_64-pc-windows-msvc`・`--tests --target aarch64-apple-darwin` が通る。
- `make deny`（advisories bans licenses sources）: ok。`make deps-forbidden`: ok。`deny.toml` の変更はない。
- 用途は HF Hub API の JSON 取得に限る。固定設定（`NativeTls` 明示・`https_only(true)`・`proxy(None)`・`max_redirects(0)`・全タイムアウト明示）は `crates/hf-hub/tests/api_surface.rs` が機械検査する。

## 追加実測（イシュー #3154）

第 12 区分 `libloading =0.9.0`（default feature）を `crates/backend-rocm` の無条件依存として実追加した。承認根拠は 2 段: 方式・区分は 2026-10-12 の #3153 所有者コメント 6111762873、具体構成（版・feature・配置・用途条件）は 2026-10-18 の #3154 所有者コメント 6243795398（<https://github.com/Fandhe-AI/fandhe-ai/issues/3154#issuecomment-6243795398>）。実測の詳細は `docs/backend-rocm-hip-ffi-decision.md` §5。実測日: 2026-10-17。

- `Cargo.lock` の差分: `fandhe-ai-backend-rocm` の `[[package]]`（dependencies = `libloading`）の追加だけ。他の crate の追加・版変更はない。
- 版の重複: `cargo tree --locked -d --target all` の `libloading` は 0 件。`cargo tree --locked -i libloading -e normal,build --target all` は `cudarc v0.19.8`（backend-cuda・bench-harness 経由）と `fandhe-ai-backend-rocm` の 2 経路で、どちらも `libloading v0.9.0`。
- `cargo tree --locked -p fandhe-ai-backend-rocm -e normal,build --target <T>`（default feature）:

| ターゲット | 依存ツリー |
|---|---|
| x86_64-unknown-linux-gnu | libloading 0.9.0 → cfg-if 1.0.4 |
| aarch64-apple-darwin | libloading 0.9.0 → cfg-if 1.0.4 |
| x86_64-pc-windows-msvc | libloading 0.9.0 → windows-link 0.2.1 |

- `default-features = false` の組合せは決定記録 §5.2 の擬似実測で 3 ターゲットとも default と同一（`std` は依存を追加しない）。本実装は default feature のみで確認した。
- `cargo deny --locked check advisories bans licenses sources`: `advisories ok, bans ok, licenses ok, sources ok`。`deny.toml` の設定値（allow）は変更していない。
- `scripts/check-forbidden-deps.sh lock-all`・`tree`: ok。

## 追加実測（RUSTSEC-2026-0383・2026-10-21）

`webpki-root-certs` を 1.0.9 から 1.0.10 へ更新した（`cargo update -p webpki-root-certs --precise 1.0.10`）。`ureq`（第 11 区分）の推移的依存で、直接依存の `Cargo.toml` は変えていない。理由は RUSTSEC-2026-0383（同梱のルート証明書が、信頼を取り消された emSign の中間証明書を信頼してしまう。修正版は 1.0.10 以上）で、`cargo deny` の advisories が全 PR で fail していた。2026-10-21 に所有者が承認した。

- `Cargo.lock` の差分: `webpki-root-certs` の version と checksum だけ。ほかの crate の追加・版変更はない。
- ライセンス: `cargo metadata --locked` で 1.0.10 も `CDLA-Permissive-2.0`。`deny.toml` の allow は変更していない。
- `cargo deny --locked check advisories bans licenses sources`: ok。`scripts/check-forbidden-deps.sh lock-all`: ok。

## 追加実測（イシュー #3773）: `fandhe-ai-hf-hub` を公開対象に加える

- 新しい allow 識別子は不要。`cargo deny --locked check advisories bans licenses sources` は ok。
- 外部パッケージ集合と `Cargo.lock` は不変（`crates/hf-hub` の `publish`・メタデータ・facade への path 依存の `version` 併記のみの変更）。
- 変わるのは、公開クレートの直接依存として `ureq`（第 11 区分。`cfg(unix)` 限定）が crates.io 上の `fandhe-ai-hf-hub` から参照される点だけ。版・feature・ライセンスは facade 経由の既存実測（#3124）と同一。

## 追加確認（イシュー #3774）

`fandhe-ai-backend-rocm` を crates.io の公開クレート（8 クレート目）にする準備に伴い、第 12 区分 `libloading =0.9.0`（ISC）が公開物の通常依存に入ることを確認した（承認: <https://github.com/Fandhe-AI/fandhe-ai/issues/3771#issuecomment-6554565469>）。実測日: 2026-11-01。

- `cargo tree -p fandhe-ai-backend-rocm -e normal --locked --target all` は `Cargo.lock` に既にある crate のみで、`Cargo.lock` の差分はない。
- `cargo deny --locked check advisories bans licenses sources`: `advisories ok, bans ok, licenses ok, sources ok`。`deny.toml` の allow は変更していない。
- 外部依存の増減・版更新はなく、上の許容依存表は変更しない。

## 追加実測（yank 解消・2026-12-10）

crates.io で yank された版を解消するため、次の依存を更新した。2026-12-10 に所有者が、全リポジトリの脆弱性棚卸しの結果に基づく yank 解消の修正として承認した（承認の出典は PR #5037 とその本文）。RUSTSEC の勧告は更新の前後とも 0 件で、解消するのは yank のみ。実測日: 2026-12-10。

| 対象 | 更新 | 方法 |
|------|------|------|
| ルート `Cargo.toml`・`Cargo.lock` | `serde`（直接依存。2 節の表）`=1.0.229` → `=1.0.230`、`serde_core`・`serde_derive` 1.0.229 → 1.0.230、`pin-project-lite`（推移的依存）0.2.17 → 0.2.19 | `serde` は `=` 完全固定のため `Cargo.toml` の固定版を同じ区分・同じ feature（`derive`）のまま更新し、lock を `cargo update -p <name>@<version>` で狙った版だけ更新 |
| `scripts/bench/oss-gemm-compare/Cargo.lock` | `serde`・`serde_core`・`serde_derive` 1.0.229 → 1.0.230（推移的依存。`bench-harness` 経由） | 同上 |
| `scripts/bench/framework-compare/Cargo.lock` | `chacha20` 0.10.1 → 0.10.2、`pin-project-lite` 0.2.17 → 0.2.19、`serde` 系 1.0.229 → 1.0.230 | 同上。8b 節と `docs/framework-compare-harness-decision.md` 4 節にも記録 |
| テスト fixture の `Cargo.lock` | `crates/guardrail/tests/fixtures/labeled-changes/baseline/Cargo.lock` の `serde` 系・`pin-project-lite` を同じ版へ更新 | fixture が path 依存で参照する `autodiff` の `serde =1.0.230` に合わせるため。`scripts/check-fixture-locks.sh` の版ずれ検査が失敗していた（もう 1 件の fixture の lock に該当 crate はなく変更なし） |

- 直接依存の追加・区分の変更・feature の変更はない。`serde` は許容依存のシリアライズ区分（2 節の表。用途は a。構造化データのシリアライズ）のまま。2 節の表の `serde` の固定版を `=1.0.230` へ更新した。
- メンテナンス状況（crates.io API と GitHub API で確認。問い合わせは汎用の User-Agent だけで行った）:

| crate | 更新前（yank 済み） | 更新後（yank なし） | 公開日（UTC） | リポジトリ | 活動状況 |
|-------|--------------------|--------------------|---------------|-----------|----------|
| `serde` | 1.0.229（2026-07-18） | 1.0.230 | 2026-12-08 | `serde-rs/serde` | archived ではない。最終 push 2026-12-08。crates.io の最新版が 1.0.230 |
| `serde_core` | 1.0.229（2026-07-18） | 1.0.230 | 2026-12-08 | 同上 | 同上 |
| `serde_derive` | 1.0.229（2026-07-18） | 1.0.230 | 2026-12-08 | 同上 | 同上 |
| `pin-project-lite` | 0.2.17（2026-02-27） | 0.2.19 | 2026-12-02 | `taiki-e/pin-project-lite` | archived ではない。最終 push 2026-12-02。crates.io の最新版が 0.2.19 |
| `chacha20`（framework-compare のみ） | 0.10.1（2026-06-24） | 0.10.2 | 2026-08-27 | `RustCrypto/stream-ciphers` | archived ではない。最終 push 2026-11-16。crates.io の最新版が 0.10.2 |

  yank の理由は crates.io の公開 API からは取得できないため、確認していない（理由の確認は未実施）。更新後の 5 crate（serde 系 3・pin-project-lite・chacha20）の版はいずれも `yanked == false`、更新前の版はいずれも `yanked == true`（crates.io API。2026-12-10）。
- ネイティブビルド（`~/.cargo/registry/src` に展開した更新後のソースの `Cargo.toml` の `build`／`links` と、`build.rs`・C/C++・アセンブリのソースの有無で確認）:
  - `serde` 1.0.230・`serde_core` 1.0.230: `build.rs` あり。内容は `rustc --version` の実行による rustc の minor 版の検出（`cargo:rustc-cfg`／`check-cfg` の出力）と、`OUT_DIR` への定型の Rust ソース（`private.rs`）の書き出しのみ。C/C++ のビルド・プリビルドバイナリの取得・ネットワークアクセスはない（`build.rs` 内の URL はコメントのみ）。更新前の 1.0.229 も同じ構成の `build.rs` を持ち、この点は変わらない（1.0.229 → 1.0.230 の `build.rs` の差分は、不要になった古い rustc 向けの cfg 出力の整理）。
  - `serde_derive` 1.0.230・`pin-project-lite` 0.2.19・`chacha20` 0.10.2: `build = false`。C/C++・アセンブリのソースもない（`chacha20` の `src/backends` は Rust ソースのみ。`.c`・`.cpp`・`.s`・`.S` ファイルはない）。
  - 更新前後でネイティブビルドの有無に変化はない。
- ライセンス（`cargo metadata --locked` の `license` フィールド。3 つの lock のいずれも同じ式）: `serde`・`serde_core`・`serde_derive`・`chacha20` は `MIT OR Apache-2.0`、`pin-project-lite` は `Apache-2.0 OR MIT`。更新前の版と変更はなく、新しいライセンス識別子はない。`deny.toml` の allow は変更していない。
- `cargo deny` の再実測（いずれも `advisories ok, bans ok, licenses ok, sources ok`。更新前は 3 つの lock のすべてで該当 crate の yanked warning）:
  - ルート: `cargo deny --locked check advisories bans licenses sources`
  - `cargo deny --manifest-path scripts/bench/oss-gemm-compare/Cargo.toml --locked check --config scripts/bench/oss-gemm-compare/deny.toml advisories bans licenses sources`
  - `cargo deny --manifest-path scripts/bench/framework-compare/Cargo.toml --locked check --config scripts/bench/framework-compare/deny.toml advisories bans licenses sources`
- `scripts/check-forbidden-deps.sh lock-all`: ok。`scripts/check-fixture-locks.sh`: ok。
