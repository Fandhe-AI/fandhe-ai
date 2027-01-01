# crates.io 公開順序と版数運用（#881）

イシュー #881「クレート間依存への version 付与と公開順序の設計」に対応する。
親ツリー #864（GitHub Pages / crates.io 公開トラッキング）→ Phase 2 親 #866 の
sub-issue。公開対象は `fandhe-ai`（facade）と依存連鎖 5 クレート
（`fandhe-ai-tensor-core`・`fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・
`fandhe-ai-backend-cuda`・`fandhe-ai-backend-metal`）の計 6 クレート
（命名確定は `docs/crates-io-naming-decision.md`・#878/#879）。

crates.io へ `cargo publish` するには、workspace member 間の `path` 依存が
registry 上で解決可能な `version` 指定を持つ必要がある。本ドキュメントは
その version 併記方針と、依存グラフのトポロジカル順に基づく公開順序・
版数運用（`workspace.version` 一括更新）を確定する。

`cargo publish --dry-run`／`cargo package` の実行検証・rustdoc 警告解消は
別イシュー #883 のスコープであり、本ドキュメントはその前段の方針確定に
留める。

## 1. `[dependencies]`／`[target.*.dependencies]` の公開クレート間依存: `path` + `version` 併記

公開 6 クレート間の通常依存（`[dependencies]`・`[target.'cfg(target_os =
"macos")'.dependencies]`）は、`path` に加えて `version = "=x.y.z"`
（workspace 公開バージョンと完全一致）を併記する。

```toml
fandhe-ai-tensor-core = { path = "../tensor-core", version = "=0.3.0" }
```

理由: `cargo publish` は `[dependencies]` の path 依存に registry 解決可能な
`version` がないと公開パッケージを生成できない（`dev-dependencies` は対象外。
2 節参照）。version なしで path のみの通常依存は非公開クレート
（`bench-harness` 等）への依存にのみ許容される。

**fail-closed 特性**: path 依存の `version` は path 先クレートの実際の
`Cargo.toml` の `version` と `cargo metadata`／`cargo build` 実行時に照合
される。`workspace.version` バンプ時に内部依存側の `version` 更新を漏らすと、
この照合が即座にエラーで検出する（下記 4 節の実測記録を参照）。よって
版数一致を保証する追加の検査機構（CI ジョブ等）は不要と判断する。

## 2. `[dev-dependencies]` の公開クレート間依存: `version` を外す（path のみ）

対象は以下の 5 箇所（#881 実装時点）:

| クレート | dev-dependency | 循環関係 |
|---|---|---|
| `backend-cpu` | `fandhe-ai-backend-cuda` | backend-cpu ⇄ backend-cuda |
| `backend-cpu` | `fandhe-ai-autodiff` | （循環なし。片方向 dev-dep） |
| `backend-cpu`（macOS 限定） | `fandhe-ai-backend-metal` | backend-cpu ⇄ backend-metal（macOS 限定） |
| `backend-cuda` | `fandhe-ai-backend-cpu` | backend-cuda ⇄ backend-cpu |
| `backend-metal` | `fandhe-ai-backend-cpu` | backend-metal ⇄ backend-cpu |

理由:

1. **`cargo package` の自動 strip（実測確認済み）**: version なし・path
   のみの dev-dependency は公開パッケージ生成時に自動的に取り除かれ、
   公開物（crates.io 上の `.crate`）には一切残らない。crates.io の公開
   要件は通常依存（`[dependencies]`）にのみ及ぶため、dev-dependency に
   registry 解決可能な version を持たせる必要はそもそもない。

   **実測記録**（2026-08-22・#881 実装時。コミットしない一時検証。
   `fandhe-ai-tensor-core` は crates.io 未公開のため `cargo package` の
   依存解決を通すべく、`.cargo/config.toml`（一時作成・検証後削除）に
   `[patch.crates-io] fandhe-ai-tensor-core = { path = "crates/tensor-core" }`
   を設定した上で `cargo package -p fandhe-ai-backend-cpu --no-verify
   --allow-dirty` を実行し、生成された `.crate`（`target/package/
   fandhe-ai-backend-cpu-0.3.0.crate`）を展開して同梱の `Cargo.toml`
   （cargo が自動生成する normalize 済みマニフェスト）を確認した。
   結果、`[dev-dependencies]` セクションと `[target.'cfg(target_os =
   "macos")'.dev-dependencies]` セクションはいずれも空で出力され、
   本来の `Cargo.toml` にあった `bench-harness`・`fandhe-ai-backend-cuda`・
   `fandhe-ai-autodiff` の path-only dev-dependency 3 件は完全に除去
   されていた（`[dependencies]` 側の `fandhe-ai-tensor-core`・`half`・
   `rayon` は version 付きでそのまま残存）。これにより、通常の
   `[dev-dependencies]` に加えて macOS 限定 target dev-dependencies
   （`backend-metal` の場合に相当する形）も strip 対象であることを
   確認した。検証用の `.cargo/config.toml`・`target/package/` は
   検証後に削除済み（コミットに含まれない）。
2. **循環依存の解消**: 上表のとおり `backend-cpu ⇄ backend-cuda`・
   `backend-cpu ⇄ backend-metal`（数値一致回帰テストが相互にテスト対象
   クレートを dev-dependency として参照するための構成。REQ-2）は
   dev-dependency 経由の循環である。version 併記のまま初回 publish を
   行うと、まだ registry に存在しない側のクレートへの
   「registry 未存在バージョンへの依存」で publish がブロックされうる。
   strip 方式（1 と同じ）にすることで、公開順序の制約は次節の
   `[dependencies]` のトポロジカル順のみに単純化される。
3. **非公開クレートへの dev-dep と同一規則への統一**: `bench-harness`
   （非公開・`publish = false`）への dev-dependency は元から version
   非併記・path のみである。公開クレート間の dev-dependency もこれと
   同一規則（「dev-dep は version 非併記・strip 対象」）に統一することで、
   「`[dependencies]` は version 併記・`[dev-dependencies]` は非併記」という
   単純な二分規則になり、レビュー・保守コストを下げる。

## 3. 公開順序（トポロジカル順）

`[dependencies]`（通常依存のみ。2 節の strip 方針により dev-dependency 経由の
循環は公開順序の制約から除外される）に基づくトポロジカル順は以下のとおり。

```
① fandhe-ai-tensor-core
       │
       ▼
② fandhe-ai-autodiff / fandhe-ai-backend-cpu / fandhe-ai-backend-cuda / fandhe-ai-backend-metal
   （この 4 つは相互に [dependencies] 依存がなく順不同。全て ① にのみ依存）
       │
       ▼
③ fandhe-ai（facade）
   （①・② の全 5 クレートに依存。facade/Cargo.toml [dependencies] 参照）
```

- ① `fandhe-ai-tensor-core`: 依存連鎖の起点（`crates/tensor-core/Cargo.toml`
  実測確認済み。`[dependencies]` は許容依存の `half`（外部クレート）のみで
  他の公開クレートへの依存を持たず、`[dev-dependencies]` セクション自体が
  存在しない）。最初に publish する。
- ② の 4 クレート: いずれも `fandhe-ai-tensor-core` のみを公開クレート間の
  `[dependencies]` として持つ（`backend-cuda`・`backend-metal` は加えて
  許容依存区分の外部クレート `cudarc`・`objc2` 系を持つが、これらは
  workspace member ではないため公開順序の制約に無関係）。① の publish 完了後
  ならどの順で publish してもよい。
- ③ `fandhe-ai`（facade）: ①・② の全 5 クレートに `[dependencies]` として
  依存する（`crates/facade/Cargo.toml`）ため、最後に publish する。

## 4. 版数運用: `workspace.version` による lockstep

全公開クレートは `version.workspace = true`（各 `Cargo.toml` の
`[package]`）により、ルート `Cargo.toml` の `[workspace.package].version`
と同一バージョンで一括管理する（lockstep）。

**バンプ手順**:

1. ルート `Cargo.toml` の `[workspace.package] version = "x.y.z"` を更新する。
2. 公開 6 クレート間の内部依存 `version = "=x.y.z"`（#881 実装時点で計 9 箇所。
   `grep -n 'version = "=0.3.0"' crates/*/Cargo.toml` で実測確認済み:
   `autodiff`・`backend-cpu`・`backend-cuda`・`backend-metal` 各 1 箇所の
   `fandhe-ai-tensor-core` 依存 + `facade` の 5 箇所〈`fandhe-ai-tensor-core`・
   `fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・`fandhe-ai-backend-cuda`・
   `fandhe-ai-backend-metal`〉）を同時に新バージョンへ更新する。
3. `cargo build --workspace`（または `cargo metadata`）を実行する。
4. テスト fixture の独立 crate（空 `[workspace]` で切り離した `crates/` 配下の
   baseline）の `Cargo.lock` を再生成する。path 依存の `version` 行だけが動く。

   ```sh
   for m in $(git ls-files -- 'crates/**/Cargo.lock'); do
     cargo metadata --manifest-path "$(dirname "$m")/Cargo.toml" --format-version 1 > /dev/null
   done
   ```

   これらの lock はルートの `--locked` ビルドの対象外で、fixture のテストも
   `--locked` なしで動くため、手順 2 の更新漏れと違い通常のビルド・テストでは
   失敗しない。CI の deps-forbidden ジョブが `scripts/check-fixture-locks.sh`
   （`cargo metadata --locked`）で再生成漏れを検知する（#4864）。

**fail-closed 動作の実測記録**（2026-08-22・#881 実装時。コミット前に検証し
元に戻した一時変更）: `crates/autodiff/Cargo.toml` の
`fandhe-ai-tensor-core` 依存の `version` のみを `"=0.3.1"`
（`tensor-core` 側の実バージョン `0.3.0` とは不一致）に変更し
`cargo metadata --format-version 1` を実行したところ、以下のエラーで
即座に失敗した。

```
error: failed to select a version for the requirement `fandhe-ai-tensor-core = "=0.3.1"`
candidate versions found which didn't match: 0.3.0
location searched: crates/tensor-core
required by package `fandhe-ai-autodiff v0.3.0 (crates/autodiff)`
```

この実測により、手順 2 の更新漏れ（内部依存の version 更新忘れ）は
`cargo build`／`cargo metadata`／`cargo test` のいずれの実行でも
即座に検出される（fail-closed）ことを確認した。よって workspace 内の
内部依存の version 一致を保証する専用の追加検査スクリプトは導入しない
（手順 4 の fixture lock は上記のとおり通常のビルドで検出されないため、
別に検査する）。

## 5. 内部依存の `[workspace.dependencies]` への集約は行わない

公開クレート間の内部依存（`fandhe-ai-tensor-core` 等）は、各
`Cargo.toml` に直書き（`{ path = "...", version = "=x.y.z" }`）する現状の
形を維持し、`[workspace.dependencies]` への集約は行わない（最小差分方針）。
各依存行には利用理由・呼び出し元コンテキストを明記したコメント
（`.claude/rules/code-comment-style.md` 準拠）が付いており、直書き維持の
ほうが依存 1 件ごとの文脈が追いやすく可読性で勝ると判断する。集約が
将来必要になった場合は `.claude/rules/out-of-scope-tracking.md` の規約に
従い、ユーザー承認を前提とした別イシューで扱う。

## 6. 非公開クレートとの依存が公開を阻害しないことの確認

`onnx-interop`・`guardrail`・`self-repair`・`bench-harness`・`docs-site`
（いずれも `publish.workspace = true` によりルート `[workspace.package]` の
`publish = false` を継承。非公開 5 クレート）への依存（dev-dependency 含む）
は、公開 6 クレート（`tensor-core`・`autodiff`・`backend-cpu`・
`backend-cuda`・`backend-metal`・`facade`）の `Cargo.toml` 全件を実測確認
した時点（#881 実装時）で以下のいずれかに限られる:

- `[dev-dependencies]` への version なし・path のみの依存
  （`backend-cpu`・`backend-cuda`・`backend-metal`・`autodiff`・`facade` の
  `bench-harness` 依存）
- `tensor-core` は `[dev-dependencies]` セクション自体を持たず、非公開
  クレートへの依存は皆無（3 節 ① の実測記録参照）

これらは 2 節と同じ理由（`cargo publish` 時の自動 strip）により公開物に
一切残らず、非公開クレートへの依存が公開クレートの publish を阻害する
経路は存在しない。公開 6 クレートの `[dependencies]`（通常依存）に非公開
クレートが現れないことも合わせて確認済み。

追記（#3130）: `hf-hub`（`fandhe-ai-hf-hub`・HF Hub 連携の補助クレート）は
`publish = false` で、facade への通常の path 依存だけを持つ。facade を含む公開
7 クレートは hf-hub に依存しない（`crates/facade/tests/api_surface.rs` で担保）ため、
公開順序・`release-all.yml`／`release.yml` への影響はない。公開（2 段目）に入る場合は、
名前の空きの実測・公開順序への追加・path 依存への `version` 併記が必要
（`docs/hf-hub-integration-design.md` §9.3・§9.7）。

追補（#3773）: 2 段目へ入り `hf-hub` は `publish = true` になった（公開準備のみ。実公開は
Phase 11）。上の「`publish = false`」の記述は #3130 時点の史実で、現状は §14 を参照。

## 7. 公開 6 クレートの `publish = true` 明示（非公開既定の上書き）

ルート `Cargo.toml` の `[workspace.package]` は `publish = false`
（非公開 5 クレート・#881 時点で追加された `docs-site` 向けの既定。1 節
冒頭のリポジトリ構成コメント参照）であり、公開 6 クレートは従来
`publish.workspace = true` でこれをそのまま継承していた。この状態では
本ドキュメントが確定する公開順序どおりに `cargo publish` を実行しても
crates.io への公開が拒否される（`publish = false` は登録禁止指定のため）。
よって公開 6 クレート（`tensor-core`・`autodiff`・`backend-cpu`・
`backend-cuda`・`backend-metal`・`facade`）の各 `Cargo.toml` では
`publish.workspace = true` を `publish = true` に変更し、workspace 既定を
明示的に上書きする（#881 実装時に反映済み）。非公開 5 クレートは
`publish.workspace = true`（`false` 継承）のまま変更しない。

`publish = true` は crates.io への公開を許可する状態にするのみで、実際の
初回 `cargo publish` 実行（トークン発行・`--dry-run` 検証・rustdoc 警告
解消を含む）は別イシュー #883 のスコープであり、本ドキュメント・本 PR は
実行しない。

## 8. 公開前検証手順と実測記録（#883）

イシュー #883「`cargo publish --dry-run` / `cargo package` 検証と rustdoc
警告解消」の実測記録。`cargo` バージョンは 1.96.0（2026-08-22 実測）。

### 8.1 多パッケージ dry-run（正式手順）

cargo 1.90 で安定化した workspace publish 機構により、公開 6 クレートを
1 コマンドで検証できる（3 節のトポロジカル順を内部で解決するため
`-p` の列挙順に依存しない）。

```sh
cargo publish --dry-run \
  -p fandhe-ai-tensor-core \
  -p fandhe-ai-autodiff \
  -p fandhe-ai-backend-cpu \
  -p fandhe-ai-backend-cuda \
  -p fandhe-ai-backend-metal \
  -p fandhe-ai
```

2026-08-22 実測（クリーンな worktree・登録済みトークン不要。`--dry-run` は
crates.io index の参照のみでアップロードは行わない）: 6 件すべてが
Packaging → Verifying（依存クレートを一時レジストリで解決してビルド
検証）→ `warning: aborting upload due to dry run` まで到達し成功した。

### 8.2 単一クレートの dry-run（想定内の失敗。参考情報）

依存順の単一クレート実行は、`fandhe-ai-tensor-core`（依存連鎖の起点。
外部依存 `half` のみ）のみ単独で成功し、後続クレートは実依存先
（`fandhe-ai-tensor-core` 等）が crates.io に未公開である限り失敗する。
これは 8.1 の多パッケージ dry-run が一時レジストリで内部依存を解決する
のに対し、単一クレート dry-run は本物の crates.io index のみを参照する
ためであり、想定内の挙動である（受け入れ条件 a の「未公開依存起因の
失敗は想定内」に対応）。

```sh
$ cargo publish --dry-run -p fandhe-ai-autodiff
...
error: failed to prepare local package for uploading

Caused by:
  no matching package named `fandhe-ai-tensor-core` found
  location searched: crates.io index
  required by package `fandhe-ai-autodiff v0.3.0 (crates/autodiff)`
```

`fandhe-ai-backend-cpu`・`fandhe-ai-backend-cuda`・`fandhe-ai-backend-metal`・
`fandhe-ai` も同様に `fandhe-ai-tensor-core`（および `fandhe-ai-autodiff` 等）
未公開のため同型のエラーで失敗することを確認した。実際の公開時は 3 節の
順序に従い ①→②→③ の順で 1 クレートずつ実行すれば、この失敗は publish 済み
クレートから解消されていく。

### 8.3 パッケージ内容の検証

`cargo package --list -p <クレート>` を公開 6 クレート全件（`fandhe-ai-tensor-core`・
`fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・`fandhe-ai-backend-cuda`・
`fandhe-ai-backend-metal`・`fandhe-ai`）で個別に実行し、いずれも README.md・
`LICENSE-APACHE`・`LICENSE-MIT`・`src/`・`tests/`（`facade` は `examples/` も）の
同梱を確認した（README.md の同梱は 8.1 の 6 クレート dry-run 成功自体が
間接的に裏付ける。`README.md` 欠落は `cargo package` を fail させるが、
`LICENSE-*` 欠落は fail させず warning にもならないため、この 6 クレート
個別実行が LICENSE 同梱を確認する唯一の手段である）。LICENSE ファイルは
ルート直下の `LICENSE-APACHE`・
`LICENSE-MIT`（Apache-2.0 / MIT デュアルライセンス全文）を各公開クレート
ディレクトリへコピーする方式で同梱した（`license = "MIT OR Apache-2.0"`
のみではクレートディレクトリ外のルート LICENSE ファイルは自動同梱され
ないため。symlink ではなくコピーにしたのは Windows checkout・`cargo
package` での確実な同梱のため）。6 クレートいずれも `include`/`exclude`
キーを持たないため、追加後の同梱漏れリスクはない（実測確認済み）。

`[dev-dependencies]` の strip は 2 節で確認済みの方式が引き続き機能して
おり、`cargo package` が生成する正規化済み `Cargo.toml`（`.crate` 展開）
でも空セクションとして出力されることを本イシューの多パッケージ dry-run
実行時にも再確認した。

**`manifest has no documentation, homepage or repository` 警告について**:
本イシューの実測時点（2026-08-22）で並行 issue #880「publish メタデータ
整備と publish フラグの per-crate 制御」は未マージ（open）であり、6 クレート
すべてでこの警告が引き続き出力される。#880 のスコープ（`repository`・
`documentation`・`keywords`・`categories`・`description` の整備）であり
本 PR では対応しない（実装計画のスコープ境界節参照）。#880 マージ後は
この警告は解消される想定であり、`cargo publish --dry-run` の成否
（Packaging → Verifying → dry-run 中断）には影響しない warning 止まりの
項目である。

### 8.4 docs.rs でのビルド成立性

docs.rs 既定ビルド相当の `cargo doc --no-deps --target
x86_64-unknown-linux-gnu` は全 11 クレート（非公開クレートを含む）で
ビルド成立を確認した（`cudarc` は動的ロード方式のため CUDA toolkit 非搭載
でもビルドでき、`objc2` 系は `cfg(target_os = "macos")` により当該
ターゲットでは自然に除外される）。

`backend-metal` は主要 API（`gemm`・`buffer`・`error` 等）のほぼ全体が
`cfg(target_os = "macos")` 限定のため、docs.rs の既定ターゲット
（`x86_64-unknown-linux-gnu`）上ではほぼ空のドキュメントページになる。
`Cargo.toml` へ `[package.metadata.docs.rs] default-target =
"aarch64-apple-darwin"` を追加すれば docs.rs 上で macOS 限定 API を
表示できる可能性があるが、2026-08-22 時点で docs.rs が
`aarch64-apple-darwin` を実際にサポートするターゲットとして公式に
明記しているかを本イシューの範囲内では確証できなかった（誤った
`default-target` 指定は docs.rs 側のビルド失敗を招き、現状の
「ほぼ空ページ」より悪化しうる）。fail-closed の判断としてこの
`Cargo.toml` 変更は見送り、`docs.rs` 側のサポート対象ターゲット一覧を
実機（docs.rs のドキュメント）で確認したうえで別イシューとして対応する
（out-of-scope 追跡対象。ユーザー承認事項）。

### 8.5 rustdoc 警告の解消

`cargo doc --workspace --no-deps` の rustdoc 警告（cfg による差異のため
ホスト〈aarch64-apple-darwin〉・`--target x86_64-unknown-linux-gnu` の両方で
実測。2026-08-22 時点でホスト 279 件・Linux ターゲット 303 件）はすべて
解消した。大半（343 箇所）は `-->` 付きの位置情報を持つため
`file:line:col` の和集合で機械抽出できたが、`facade`・`self-repair` の
モジュール doc（`//!`）内の 8 件は rustdoc が `note: the link appears in
this line` 形式（`-->` 行なし）で報告したため機械抽出の対象外となり、
`grep` によるテキスト検索で個別に特定し手動修正した（延べ 351 箇所）。
修正方針は 3 種:

1. private item へのリンク・cfg で消えるアイテムへの unresolved link
   （大半）: `` [`foo`] `` → `` `foo` ``（表示テキストは不変のままコード
   スパン化。情報量を落とさない）
2. `fn@`/`mod@` ディスアンビゲータで解決した 3 件（同名の関数とモジュール
   の曖昧参照）
3. bare URL 1 件を `<...>` でエスケープ

`#[allow(rustdoc::...)]` や `--document-private-items` での抑制、リンク先の
public 化は行っていない（`.claude/rules/coding-rust.md`・実装計画のスコープ
境界節）。検証コマンド（CI と同一）:

```sh
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --target x86_64-unknown-linux-gnu
```

いずれも 2026-08-22 実測で exit 0（警告 0 件）。`.github/workflows/ci.yml`
の `build` ジョブへ同等のゲート step を追加した: Linux ホスト分は
`--workspace`、`aarch64-apple-darwin` クロス分は `-p fandhe-ai-backend-metal
-p fandhe-ai-backend-cpu`（cfg 分岐で警告集合が実際に変わる 2 クレート）に
限定する。既存の「cargo build（macOS ターゲット・Metal 有効・lib のみ）」
step が `--workspace` にせず `--lib` 限定にしている理由（guardrail の
`[[bin]]` が macOS クロスリンカ非搭載の Linux runner 上でリンクを要求し
うる懸念）と同じ判断であり、`cargo doc --no-deps` はリンクを行わないため
理論上は安全と考えられるが、既存の縮小方針に倣い実際に警告差分が出る
2 クレートへ限定することで不要なリスクを避けた。`make doc-warnings` で
ローカル再現できるようにした（ci.yml と同一コマンドを共用）。

**追記（イシュー #2289）**: 上記の検査はいずれも既定 features のみを見るため、
`backend-cuda` の `internal-diagnostics` feature（診断・ベンチ専用 API を
既定の公開面から外す可視性ゲート）を有効にした場合の rustdoc エラー
（97 件・`public documentation for X links to private item Y` 91 件・
`unresolved link to X` 6 件）は検出できていなかった。修正方針は上記の方針 1
と同じ（`` [`foo`] `` → `` `foo` ``。`#[allow(rustdoc::...)]`・
`--document-private-items`・リンク先の public 化のいずれも用いない）。
Linux ホスト step（既定 features 分と同じ step 内）に
`cargo doc -p fandhe-ai-backend-cuda --all-features --no-deps --locked` を
追加し、feature ゲート付き公開面も検査対象に加えた（`make doc-warnings` にも
同一コマンドを追加。`backend-cuda` の feature は `internal-diagnostics` のみ
のため `--all-features` と `--features internal-diagnostics` は同義）。
`backend-metal` にも同種の feature ゲートがあるが、Linux ホストでは
`--all-features` で警告 0 件・macOS cfg 限定項目はコンパイル対象外のため
`--target aarch64-apple-darwin --all-features` の組み合わせは本イシューの
スコープ外（別途追跡の候補）。

## 9. release ワークフローによる公開手順（#884。共通ワークフローへの移行は Fandhe-AI/actions#413）

`.github/workflows/release.yml`（`workflow_dispatch` 起点・crates.io の Trusted Publishing〈OIDC〉方式）で公開する。
処理の本体は Fandhe-AI/actions の再利用ワークフロー `crates-release.yml`（`@latest` で呼ぶ。2026-12-11 に SHA 固定の例外を撤回）で、
package（入力の検証・承認 SHA の照合・対象の解決・`.crate` の sha256 の確定）→ build（検証ビルド）
→ verify（版の一致・既公開の確認・`cargo package --list`・`cargo publish --dry-run`）→
precheck（`mode: dry-run-only` のときだけ。publish の認証より前の検査を実 cargo で流す）→ publish
（`mode: publish` のときだけ）の 5 ジョブで動く。`release.yml` は入力・権限・直列化と、
`mode: publish` を main からに限る検査（`ref-guard` ジョブ）だけを持つ。設計の正は同リポジトリの
`docs/crates-release.md`、使い方は `crates-release/README.md`。旧 `release-all.yml` は
`crate: all` に統合した（12 節）。

認証は crates.io の Trusted Publishing（`auth: oidc`。2026-12-07・Fandhe-AI/actions#421 でトークンから
切り替えた）。publish ジョブが GitHub の ID トークンを crates.io の短期トークン（30 分有効）へ交換して
公開し、長期トークンの secret は使わない。`release.yml` は `crates-io-owners`（crates.io の owner の集合。
公開 9 クレートとも user の `aLiz-Nancy` だけ）を渡し、共通側が publish の認証より前に、対象の全 owner が
この集合に含まれることを crates.io の owners API で照合する（Fandhe-AI/actions の `docs/crates-release.md`
§7.7。`auth: oidc` の `mode: publish` では必須。crates.io の owner を変えたら同じ PR で更新する）。
crates.io 側の登録は公開 9 クレートのそれぞれにあり、
値は owner `Fandhe-AI`・repository `fandhe-ai`・workflow `release.yml`・environment `crates-io-release`
（Fandhe-AI/actions の `docs/crates-release.md` §12）。Trusted Publishing は crates.io に既にある
クレートにしか登録できないため、**新規クレートの初回公開は `release.yml` では行えない**（9.6 節）。

### 9.1 入力

GitHub の Actions タブから `crates.io release` ワークフローを手動実行（`workflow_dispatch`）する。

| 入力 | 内容 |
|---|---|
| `crate` | 公開対象（choice。公開 9 クレートのどれか 1 つ、または `all`〈9 クレート全部を依存順に公開〉） |
| `version` | 公開バージョン（対象クレートの `Cargo.toml` の `version` と完全一致必須） |
| `mode` | `dry-run-only`（既定・認証なし。publish ジョブは skip され、environment にも OIDC の認証にも触れない。代わりに `release / precheck` が publish の認証より前の検査〈`.crate` のダイジェストの再照合・owner の照合・公開状況の確認〉を流す）／`publish`（実公開。environment 承認ゲートと OIDC の認証を通る。main からのディスパッチ限定） |
| `expected_sha` | 承認したコミットの 40 桁の SHA（小文字）。`mode: publish` では必須で、実行コミット（`github.sha`）と一致しなければ package・verify が入力検証で失敗し、build・publish は動かない。`dry-run-only` でも指定すれば照合する |

### 9.2 2 段運用（まず dry-run、次に publish）

1. 公開するコミットの SHA を取得する（main の先端を公開する場合）。

   ```sh
   gh api repos/Fandhe-AI/fandhe-ai/commits/main --jq .sha
   ```

2. まず `mode: dry-run-only` で実行し、`release / package`・`release / build (ubuntu-latest)`・
   `release / verify`・`release / precheck` が green で `release / publish` が skipped であることを確認する。

   ```sh
   gh workflow run release.yml -R Fandhe-AI/fandhe-ai --ref main \
     -f crate=all -f version=<X.Y.Z> -f mode=dry-run-only -f expected_sha=<1. の SHA>
   ```

3. green を確認したら、同じ `crate`・`version`・`expected_sha` で `mode: publish` を指定して
   main から再実行する。`ref-guard` ジョブが main 以外からの `mode: publish` を失敗させ、
   共通側が `expected_sha` と実行コミットの一致を確かめる。1. の後に main が進むと実行コミットが
   変わり一致しなくなるため、その場合は 1. からやり直す（別のコミットを公開しない）。package・
   build・verify が再度走った後、`release / publish` ジョブが environment `crates-io-release` の
   承認ゲート（required reviewers・deployment branch は main のみ。GitHub 側の設定で、本ワークフロー
   では代替できない）を経て公開する。
4. 公開は 1 件ずつ依存順に行い、公開の直前に `.crate` を作り直して package ジョブの sha256 と照合し、
   公開後に sparse index の `cksum` と照合する。結果は publish ジョブの Step Summary に出る。

### 9.3 公開順序

`all` は 9 クレートを共通側が依存順（3 節のトポロジカル順）に 1 件ずつ公開し、各件の公開後に
sparse index への反映を確かめてから次へ進むため、順序を手で守る必要はない。

単体で公開する場合は、依存先を先に 1 クレートずつ実行する。現在の通常依存（`[dependencies]`）
から決まる順は次のとおり（3 節の図に、後から加わったクレートを足したもの）。

```
① fandhe-ai-tensor-core
② fandhe-ai-autodiff / fandhe-ai-backend-cpu / fandhe-ai-backend-cuda / fandhe-ai-backend-metal（順不同）
②′ fandhe-ai-onnx-interop（autodiff の後）/ fandhe-ai-backend-rocm（backend-cpu の後）
③ fandhe-ai（facade）
④ fandhe-ai-hf-hub（facade の後）
```

依存先の同じ版が crates.io に無いと、verify の `cargo publish --dry-run`
（実 crates.io index のみを参照する）が 8.2 節と同型の「no matching package named ...」で
想定内失敗になる。反映は次で確かめる（出力に `"vers":"<公開した版>"` があれば反映済み）。

```sh
curl https://index.crates.io/<index-path>
```

`<index-path>` は crates.io のシャーディング規則（1〜2 文字: `<len>/<name>`、
3 文字: `3/<先頭1文字>/<name>`、4 文字以上: `<先頭2文字>/<次2文字>/<name>`）に従う
（例: `fandhe-ai-tensor-core` → `fa/nd/fandhe-ai-tensor-core`）。

### 9.4 途中失敗時の再開

- publish ジョブが途中で失敗したら、同じ run の「Re-run failed jobs」で再開する。package ジョブの
  sha256 がそのまま使われ、公開済みで index の `cksum` が一致するクレートは飛ばされる。
- 新しい run で再開してもよい。同じコミット・同じツールチェーンなら package ジョブの sha256 が
  一致するので、公開済みのクレートは飛ばされる。`cksum` が一致しない公開済みのクレートがあれば
  公開せずに失敗する（別のコミット・ツールチェーンで作られたもの。所有者が判断する）。
- 単体の dispatch で対象が既に公開済みなら、verify が `all targets are already published at this
  version` で失敗する（同じ版の再公開の防止）。`all` で 9 件とも公開済みでも同じ。
- publish ジョブの失敗理由と、公開済み・飛ばした・未着手のクレートは Step Summary に出る。
- OIDC で得る crates.io のトークンは 30 分で切れる。共通側は各クレートの `cargo publish` の直前に
  残り時間を確かめ、足りなければ公開を始めずに止まる（`all` の 9 件は 30 分に収まらないことがある）。
  この場合も「Re-run failed jobs」で再開する（トークンは取り直す。publish ジョブなので environment の
  承認がもう一度要る）。
- 認証のステップ（`crates-io-auth-action`）で失敗した場合は、アップロードは起きていない。crates.io の
  登録値（9 節冒頭）と、`release.yml` の `release` ジョブの permissions に `id-token: write` があることを
  確かめる。

### 9.5 §8.2 との関係

単体の dry-run は実 crates.io index だけを参照するため、依存先が未公開の間は 8.2 節の失敗になる。
`all` の dry-run は未公開の対象を `-p` で並べて 1 回の `cargo publish --dry-run` にするため、
workspace 内の兄弟を解決し、初回公開の前でも通る（8.1 節と同じ形）。

### 9.6 新規クレートの初回公開（Trusted Publishing の登録より前）

Trusted Publishing は crates.io に既にあるクレートにしか登録できず、`release.yml` の publish ジョブは
必ず OIDC の認証を通る。そのため crates.io にまだ無いクレートは `release.yml` では公開できない
（試しても、認証か `cargo publish` のどちらかで拒否され、公開はされない）。初回だけは**所有者が
自分の crates.io の API トークンでローカルから公開し、その後に Trusted Publishing を登録する**。
2 回目以降は `release.yml` で公開する。自動化はしない（初回公開は承認を伴う所有者の作業）。
`release.yml` に token 認証の経路は残さない（長期トークンの secret を持たないため）。

前提: 新規クレートは `publish = true`・`workspace.version` の lockstep（4 節）で workspace に加え、
`release.yml` の `crate` の選択肢と `all` の一覧（12.2 節）に足す PR を main へマージしておく。
その PR は 1 節・3 節（公開順序）・`.claude/rules/deps-policy.md` に従う。

1. **承認するコミットを決める**: 上の PR（と版のバンプ）を含む main のコミットの 40 桁 SHA を
   `APPROVED_SHA` とする（`gh api repos/Fandhe-AI/fandhe-ai/commits/main --jq .sha`）。手順 6 が終わる
   まで main を進めない（`expected_sha` は実行コミットと一致しなければならず、同じ版を別のコミットから
   公開しないため）。途中で main が進んでしまったら、同じ版を別のコミットから公開せず、残りは版を
   上げてからやり直す。
2. **dry-run で検証する**: `crate=all`・`mode=dry-run-only`・`expected_sha=<APPROVED_SHA>` で `release.yml` を
   main から実行し、`release / package`・`release / build (ubuntu-latest)`・`release / verify`・
   `release / precheck` が成功し、`release / publish` が skipped であることを確かめる（`all` の dry-run は
   依存先が未公開でも通る。9.5 節。新規クレートは crates.io に無いので、`release / precheck` はその owner の
   照合を飛ばした notice を出して続行する）。
   この run の `release / package` のログの `crates-release-sha256 <name> <version> <hex>` の行が、
   各クレートの `.crate` の sha256 になる。
3. **依存先を公開する**: 新規クレートが依存する公開クレートの同じ版を、9.3 節の順に `release.yml` の
   単体の `mode: publish`（`expected_sha=<APPROVED_SHA>`）で公開する。新規クレートに依存するクレート
   （facade など）はまだ公開しない。
4. **新規クレートをローカルで公開する（所有者）**: 手順 2 の run と同じコミット・同じ `.crate` を公開する。
   - 作業ツリーは `git worktree add --detach <新しいディレクトリ> <APPROVED_SHA>` で新しく作り、既存の
     作業ツリーは使わない。作業ツリーの親ディレクトリ（`/` まで）に `.cargo/config`・`.cargo/config.toml`
     が無いことを確かめる（`release.yml` は `cargo-config-sha256: absent`。Cargo は作業ディレクトリから
     親をたどって設定を読む）。
   - 手順 2 の run が `release.yml` の `workflow_dispatch` の run で、`headBranch` が `main`、`headSha` が
     `APPROVED_SHA`、`release / package` と `release / precheck` が成功し、`release / publish` が skipped であることを確かめる
     （`gh api repos/Fandhe-AI/fandhe-ai/actions/runs/<run ID> --jq '.path, .event, .head_branch, .head_sha'`
     の `.path` が `.github/workflows/release.yml`。ジョブは
     `gh run view <run ID> -R Fandhe-AI/fandhe-ai --json jobs`）。その run の `release / package` のログの
     `crates-release-sha256 <crate> <version> <hex>` の `<hex>` を `EXPECTED_SHA256` とする。
   - トークンは crates.io の API Tokens 画面で新しく作る。スコープは `publish-new` だけにし
     （`publish-update`・`yank`・`change-owners` は付けない）、Crate scopes に新規クレートの正確な名前を
     1 件だけ指定する（crates.io は新規作成でもクレート名のスコープを照合する）。有効期限はできるだけ
     短くする。
   - 下のスクリプトを **bash で**実行する（zsh では `read -p` の意味が違い、止まる）。トークンを受け取る前に、
     作業ツリーの `HEAD`・クリーンさと、`cargo package` で作った `.crate` の sha256 が `EXPECTED_SHA256` と
     一致することを確かめ、どれかが違えばトークンの入力にも公開にも進まない（sha256 の不一致は
     ツールチェーンの差のことが多い。`rustup update stable` などで CI とそろえてやり直す）。
     - Cargo のホームは新しい空のディレクトリにする。所有者の `~/.cargo/config.toml`（ラッパー・プロキシ・
       CA・source の置換・credential provider）と保存済みのトークンを読ませないためである。依存は
       crates.io から取り直す。
     - 公開は `--no-verify` を付けて 1 回だけ行う。検証ビルドは手順 2 の CI で済んでいる。付けないと、
       依存の `build.rs` や proc-macro がトークンのある環境で動く。
     - トークンはシェルのトレースを切ったサブシェルの中で `read -rs` で受け、`export` しない。
       その 1 回の `cargo publish` の環境にだけ渡す。

     ```bash
     # 入力（秘密ではない）: WT（作業ツリー）、TGT（作業ツリーの外の新しい空ディレクトリ）、CRATE、VERSION、
     #   APPROVED_SHA（40 桁）、EXPECTED_SHA256（64 桁）
     (
       set -euo pipefail
       set +x
       [ -n "${BASH_VERSION:-}" ]
       : "${WT:?}" "${TGT:?}" "${CRATE:?}" "${VERSION:?}" "${APPROVED_SHA:?}" "${EXPECTED_SHA256:?}"
       [[ "$APPROVED_SHA" =~ ^[0-9a-f]{40}$ ]]
       [[ "$EXPECTED_SHA256" =~ ^[0-9a-f]{64}$ ]]
       cd "$WT"
       [ "$(git rev-parse HEAD)" = "$APPROVED_SHA" ]
       [ -z "$(git status --porcelain --ignored)" ]
       # rustc の差し替え・ラッパー・送信経路を変える指定と、既存のトークンを消す
       unset RUSTC RUSTC_WRAPPER RUSTC_WORKSPACE_WRAPPER RUSTUP_TOOLCHAIN \
         CARGO_REGISTRY_TOKEN T SSL_CERT_FILE SSL_CERT_DIR CURL_CA_BUNDLE \
         HTTPS_PROXY https_proxy HTTP_PROXY http_proxy ALL_PROXY all_proxy
       for v in $(compgen -e); do
         case "$v" in CARGO_*) unset "$v" ;; esac
       done
       export CARGO_HOME="$TGT/cargo-home" CARGO_TARGET_DIR="$TGT/target"
       mkdir "$CARGO_HOME"
       export CARGO_REGISTRY_GLOBAL_CREDENTIAL_PROVIDERS=cargo:token
       cargo package -p "$CRATE" --locked --no-verify
       actual="$(shasum -a 256 "$CARGO_TARGET_DIR/package/$CRATE-$VERSION.crate" | cut -d' ' -f1)"
       [ "$actual" = "$EXPECTED_SHA256" ]
       [ -z "$(git status --porcelain --ignored)" ]
       IFS= read -rs -p "crates.io token: " T; echo
       CARGO_REGISTRY_TOKEN="$T" cargo publish -p "$CRATE" --locked --no-verify --registry crates-io
     )
     ```

   - 公開の成否にかかわらず、終わったらすぐに作ったトークンを crates.io の API Tokens 画面で revoke する
     （期限に頼らない）。
   - sparse index（9.3 節の `curl`）の当該版の行がちょうど 1 件で、その `cksum` が `EXPECTED_SHA256` と
     一致することを確かめる。一致しなければ以降の公開を止め、所有者が yank を判断する。
5. **Trusted Publishing を登録する（所有者）**: crates.io の新規クレートの Settings → Trusted Publishing で、
   ほかの 9 クレートと同じ値（owner `Fandhe-AI`・repository `fandhe-ai`・workflow `release.yml`・
   environment `crates-io-release`。environment は空にしない）を 1 件だけ登録する。手順と確かめ方は
   Fandhe-AI/actions の `docs/crates-release.md` §12.3・§12.4。登録までは、そのクレートの次の版を
   `release.yml` で公開できない（`all` もそのクレートで止まる）。ほかの 9 クレートで「Require trusted
   publishing for all new versions」を付けている場合は、新規クレートにも同じ設定を付ける。
6. **残りを公開する**: 手順 1 と同じ `APPROVED_SHA` のまま、`crate=all`・`mode=publish` で `release.yml` を
   実行する。公開済みで `cksum` が一致するクレート（手順 3・4 の分）は飛ばされ、残りが依存順に公開される
   （9.4 節）。
7. 本書の変更履歴と CLAUDE.md の公開クレートの一覧に記録する。

## 10. 初回公開の前提条件未充足による保留記録（#885）

> **追補（2026-08-23）**: 本節の保留は解消済み。#880（PR #892）マージと GitHub
> environment `crates-io-release`（required reviewers + main 限定 deployment branch
> 制限）の設定完了後、`release.yml` の workflow_dispatch により公開 6 クレート
> （`fandhe-ai-tensor-core` → `fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・
> `fandhe-ai-backend-cuda`・`fandhe-ai-backend-metal` → `fandhe-ai`）を
> トポロジカル順に dry-run → publish で実行し、**v0.3.0 の初回公開を完了した**
> （計 12 run 全 success・2026-08-23 01:19〜01:52 UTC）。crates.io sparse index
> 反映・docs.rs 全 6 クレートのビルド成功・新規プロジェクトからの
> `cargo add fandhe-ai@0.3.0` → ビルド成功も実測確認済み（イシュー #867 の
> クローズコメント参照）。以下の本文は保留当時の記録として原文のまま残す。

> **追補（2026-08-29・#981）**: `#980`（PR #987・main `19d725e`）で
> `workspace.version = 0.4.0` 反映済みの main を対象に、ユーザー操作で
> `.github/workflows/release-all.yml` を `mode: dry-run-only` →
> `mode: publish` の 2 段 dispatch し、**v0.4.0 の公開を完了した**。
> dry-run run（[33229751049](https://github.com/Fandhe-AI/fandhe-ai/actions/runs/33229751049)。
> ref `refs/heads/main`・sha `19d725e865f09aebbf5e42947673a0a53cf87c3a`・
> `createdAt` 2026-08-29T02:45:59Z・`verify` success 02:46:02〜02:46:58Z・
> `publish` skipped）で dry-run 成立を確認したのち、publish run
> （[33230033581](https://github.com/Fandhe-AI/fandhe-ai/actions/runs/33230033581)。
> 同 sha・`createdAt` 2026-08-29T02:53:03Z・`verify` success
> 02:53:07〜02:53:37Z・`publish` success 02:54:44〜02:55:23Z）を dispatch し、
> environment `crates-io-release` の承認（required reviewer 1 回・
> `state: approved`）を経て `publish` ジョブが実行された。`cargo publish`
> ログは §12 が想定する「cargo が依存順・crates.io index 反映待ちを内包する」
> 挙動どおり、`fandhe-ai-tensor-core`（Uploaded 02:55:13Z → Published
> 02:55:14Z）→ `fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・
> `fandhe-ai-backend-cuda`・`fandhe-ai-backend-metal`（Uploaded
> 02:55:15〜18Z → 4 件まとめて Published 02:55:18Z）→ `fandhe-ai`
> （Uploaded 02:55:19Z → Published 02:55:20Z）の順に完了した（本イシューで
> §12.2 の想定を初めて実測で確認）。crates.io は 6 クレートとも `0.4.0` が
> `versions` に存在（`fandhe-ai` 0.4.0 の `created_at` 2026-08-29T02:55:18.889Z）、
> docs.rs は 6 クレートすべて `https://docs.rs/crate/<name>/0.4.0/status.json`
> が `{"doc_status":true,"version":"0.4.0"}` を実測確認済み（2026-08-29 時点）。
> §11 手順 4 のリリースタグ `v0.4.0`（`v0.3.0` も同様）は本イシューでは
> **未付与**（`git ls-remote --tags origin` 実測で確認。付与要否はユーザー
> 判断・記録用でありリリース CI のトリガーではない）。

> **追補（2026-08-31）**: `.github/workflows/release-all.yml`
> （[run 33388884217](https://github.com/Fandhe-AI/fandhe-ai/actions/runs/33388884217)）
> により公開 6 クレートの **v0.5.0 の公開を完了した**（成功・6 クレート
> crates.io 反映確認済み）。§11 手順 4 のリリースタグ `v0.4.0` とは異なり、
> `v0.5.0` はタグ `a5e465d` として付与済み。framework-compare の承認ピン
> （`.claude/rules/deps-policy.md` 第 9 区分）はイシュー #1011（CUDA 都度
> 同期廃止の A/B 計測前提）でユーザー承認を得て `fandhe-ai =0.4.0` から
> `=0.5.0` へ更新した（`scripts/bench/framework-compare/`）。

> **追補（2026-09-02）**: `.github/workflows/release-all.yml`
> （[run 33503500987](https://github.com/Fandhe-AI/fandhe-ai/actions/runs/33503500987)）
> により公開 6 クレートの **v0.6.0 の公開を完了した**（成功・6 クレート
> crates.io 反映確認済み）。リリースタグ `v0.6.0` はタグ `8863b09` として
> 付与済み。framework-compare の承認ピン（`.claude/rules/deps-policy.md`
> 第 9 区分）は v0.6.0 リリースサイクルの一環でユーザー承認を得て
> `fandhe-ai =0.5.0` から `=0.6.0` へ更新した（`scripts/bench/framework-compare/`）。

> **追補（2026-09-06）**: `.github/workflows/release-all.yml`
> （[run 34009383583](https://github.com/Fandhe-AI/fandhe-ai/actions/runs/34009383583)）により公開 6 クレートの **v0.7.0 の公開を
> 完了した**（成功・6 クレート crates.io 反映確認済み）。v0.7.0 公開と
> framework-compare の承認ピン（`.claude/rules/deps-policy.md` 第 9 区分）の
> 更新は、イシュー #1185（ブロッカーとして名指し）に対するユーザー指示
> 「#1185 公開してください」（2026-09-06）に基づき、`fandhe-ai =0.6.0` から
> `=0.7.0` へ更新した（`scripts/bench/framework-compare/`）。

> **追補（2026-09-10）**: `.github/workflows/release-all.yml`
> （[run 34417008617](https://github.com/Fandhe-AI/fandhe-ai/actions/runs/34417008617)）
> により公開 6 クレートの **v0.8.0 の公開を完了した**（`verify` → environment
> `crates-io-release` 承認 → `publish` の順に success・6 クレート crates.io
> 反映確認済み。#1486・2026-09-10 ユーザー承認）。リリースタグ `v0.8.0` は
> コミット `81411488` として付与済み。framework-compare の承認ピン
> （`.claude/rules/deps-policy.md` 第 9 区分）は、v0.8.0 公開完了を受けた
> イシュー #1487 でユーザー承認を得て `fandhe-ai =0.7.0` から `=0.8.0` へ
> 更新した（`scripts/bench/framework-compare/`）。

> **追補（2026-09-17）**: `.github/workflows/release-all.yml`
> （run 35136585936）により公開 6 クレートの **v0.9.0 の公開を完了した**
> （`verify` → environment `crates-io-release` 承認 → `publish` の順に
> success・6 クレート crates.io 反映確認済み。ユーザー指示「v0.9.0 を
> 出してから、再計測してください」（2026-09-17）に基づく公開承認）。
> リリースタグ `v0.9.0` はコミット `88c79317` として付与済み。
> framework-compare の承認ピン（`.claude/rules/deps-policy.md` 第 9
> 区分）は、v0.9.0 公開完了を受けて `fandhe-ai =0.8.0` から `=0.9.0` へ
> 更新した（`scripts/bench/framework-compare/`）。`git diff v0.9.0..HEAD
> -- crates/` は空（facade 差分なし）。

> **追補（2026-10-03）**: `.github/workflows/release-all.yml`
> （run 37112020053）により公開 7 クレートの **v0.10.0 の公開を完了した**
> （7 クレート crates.io 反映確認済み。`fandhe-ai-onnx-interop` は本版が
> 初回公開。ユーザー指示「最新の crate を release し、html の値を測り直して」
> （2026-10-03）に基づく公開承認）。リリースタグ `v0.10.0` はコミット
> `e8d91bc6` として付与済み。framework-compare の承認ピン
> （`.claude/rules/deps-policy.md` 第 9 区分）は、v0.10.0 公開完了を受けて
> `fandhe-ai =0.9.0` から `=0.10.0` へ更新した
> （`scripts/bench/framework-compare/`。`Cargo.lock` へ推移的に加わるのは
> `fandhe-ai-onnx-interop`・`prost`・`prost-derive` のみ）。`git diff
> v0.10.0..HEAD -- crates/` は空（ピン更新時点）。

> **追補（2026-10-09）**: `.github/workflows/release-all.yml`
> （`mode: publish` run 37933003465。main `6b14fdb4`。事前の `verify`〈dry-run〉は
> run 37925912879 で success）により公開 7 クレートの **v0.11.0 の公開を完了した**
> （`fandhe-ai-tensor-core`・`fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・
> `fandhe-ai-backend-cuda`・`fandhe-ai-backend-metal`・`fandhe-ai-onnx-interop`・
> `fandhe-ai` の 7 クレートすべてについて sparse index で `0.11.0` の反映を
> 確認済み）。版数バンプは #2958（§11 手順 1）。リリースタグ `v0.11.0` は注釈付き
> タグ（メッセージ `release: v0.11.0`）としてコミット `6b14fdb4` に付与し push 済み。
> **framework-compare の承認ピン（`fandhe-ai =0.10.0`）は本追補時点では未更新**であり、
> 更新はユーザー承認待ち（承認後に `fandhe-ai =0.10.0` → `=0.11.0` へ更新し、本節へ
> 追補する）。

> **追補（2026-10-10）**: ユーザー（所有者）の明示指示（2026-10-10「ok」）により、
> framework-compare の承認ピン（`.claude/rules/deps-policy.md` 第 9 区分）を
> `fandhe-ai =0.10.0` から `=0.11.0` へ更新した
> （`scripts/bench/framework-compare/`。`Cargo.lock` の差分は自社 7 クレートの
> 版・checksum のみで外部依存の増減なし）。上の「未更新」は 2026-10-09 時点の記述。

> **追補（2026-10-27・v0.12.0 公開完了）**: `.github/workflows/release-all.yml`
> （`mode: publish` run 40392236921。main `e23417cb4`）により公開 7 クレートの
> **v0.12.0 の公開を完了した**（crates.io API で 7 クレートすべて 0.12.0・yanked=false・
> created_at 2026-10-26T20:10Z UTC〈2026-10-27 JST〉を確認済み）。版数バンプは #3270
> （§11 手順 1）。リリースタグ `v0.12.0` は注釈付きタグ（メッセージ
> `release: v0.12.0`）としてコミット `e23417cb4` に付与されている。

> **追補（2026-10-27・v0.12.0 ピン更新）**: 所有者の承認（#3271 の
> issuecomment-6426224103）により、framework-compare の承認ピンを
> `fandhe-ai =0.11.0` から `=0.12.0` へ更新した。今回の `Cargo.lock` の差分は
> 自社 7 クレートの版・checksum に加え、外部 crate 20 件の追加（facade の第 11 区分
> `ureq`〈`native-tls`・vendored OpenSSL・`webpki-root-certs`〉の依存閉包。全件が本体ルート
> lock と同版・同 checksum。削除 0・既存外部 crate の更新 0）である。ハーネス専用
> `deny.toml` の licenses allow に `CDLA-Permissive-2.0` を追加した（ルートと同一識別子）。
> 内訳と承認範囲は `docs/framework-compare-harness-decision.md` 4 節。上の「未更新」は
> 2026-10-09 時点の記述。

> **追補（2026-10-31・v0.13.0 公開完了）**: `.github/workflows/release-all.yml`
> （`mode: publish` run 41168270894。事前 dry-run〈verify〉run 41168022860。main
> `db2b385fb`＝#3708 のマージ）により公開 7 クレートの **v0.13.0 の公開を完了した**
> （7 クレート sparse index 反映確認済み）。リリースタグ `v0.13.0` は注釈付きタグで
> コミット `db2b385fb` を指す。

> **追補（2026-11-05・v0.14.0 公開完了）**: `.github/workflows/release-all.yml`
> （`mode: publish`・`version: 0.14.0` run 42034541697。同 run の verify ジョブが 9 クレートの
> dry-run を success、publish ジョブが environment `crates-io-release` の承認後に success。
> publish 完了 2026-11-05T13:26:21Z。事前の dry-run-only run 42003820472〈main `c5c39c112`〉。
> 公開 ref は main `b6ae8170168c768c1fca152dae4173975b0a53d1`＝#4061 のマージ）により、公開対象
> 9 クレート（`fandhe-ai-tensor-core`・`fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・
> `fandhe-ai-backend-cuda`・`fandhe-ai-backend-metal`・`fandhe-ai-backend-rocm`・
> `fandhe-ai-onnx-interop`・`fandhe-ai-hf-hub`・`fandhe-ai`）の **v0.14.0 の公開を完了した**
> （9 クレートとも sparse index で 0.14.0・yanked=false を確認済み）。うち `fandhe-ai-hf-hub`・
> `fandhe-ai-backend-rocm` は本版が初回公開で、crates.io 公開済みは 9 クレートになった。
> リリースタグ `v0.14.0`（メッセージ "release: v0.14.0"）は注釈付きタグでコミット `b6ae81701` を指し、
> push 済み。所有者の明示指示（2026-11-05・チャットでの明示指示。原文「ok / MI300X は保留で公開して
> 大丈夫です」。記録コメント: <https://github.com/Fandhe-AI/fandhe-ai/issues/3872#issuecomment-6658988726>）
> に基づく。backend-rocm は §15.7 の条件（#3159・#3867 の ROCm 実機 parity pass）を**満たしていない**
> （MI300X の実機 parity は未実測のまま）。所有者の判断による例外として `RELEASE_CRATES` に残したまま
> 公開した（§15.7 の追補）。framework-compare のピン `fandhe-ai =0.13.0` は変えていない
> （更新は #3873・所有者承認待ち）。

> **追補（2026-11-14・v0.15.0 公開完了。#4175）**: `.github/workflows/release-all.yml`
> （`mode: publish`・`version: 0.15.0` run 43598095320。同 run の verify ジョブが 9 クレートの
> dry-run を success（完了 2026-11-14T13:09:54Z）、publish ジョブが environment `crates-io-release` の
> 承認後に success（完了 2026-11-14T13:14:13Z）。事前の dry-run-only run 43591985948〈main `97182300d`〉。
> 公開 ref は main `22a475e2df0cfcbf5854d827a79ddc1e7df4a4b9`＝#4303 のマージ。`97182300d` からの差は
> docs と計測の記録だけで、`crates/`・`Cargo.toml`・`Cargo.lock` の差は 0）により、公開対象
> 9 クレート（`fandhe-ai-tensor-core`・`fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・
> `fandhe-ai-backend-cuda`・`fandhe-ai-backend-metal`・`fandhe-ai-backend-rocm`・
> `fandhe-ai-onnx-interop`・`fandhe-ai-hf-hub`・`fandhe-ai`）の **v0.15.0 の公開を完了した**
> （9 クレートとも sparse index で 0.15.0・yanked=false を確認済み）。
> リリースタグ `v0.15.0`（メッセージ "release: v0.15.0"）は注釈付きタグでコミット `22a475e2d` を指し、
> push 済み（タグ object `d8b3536e8`）。所有者の明示指示（2026-11-14・チャットでの明示指示。原文「ok」。
> #4299 を修正なしで閉じることと #4175 の公開をまとめて承認したもの）に基づく。
> backend-rocm の ROCm 実機 parity は未実測のまま（§15.7 の追補）。framework-compare のピン
> `fandhe-ai =0.14.0` は変えていない（更新は #4176。所有者承認が要る）。

> **追補（2026-12-07・v0.17.0 公開完了）**: `.github/workflows/release.yml`
> （`crate: all`・`mode: publish`・`expected_sha` `cd517903c9beedf2a5bd15bb5befea4391a3ed65`。
> run 47785496052。事前の dry-run は run 47782960815〈成功〉。公開 ref は main の
> `cd517903c`＝#4941 のマージ）により、公開対象 9 クレート（`fandhe-ai-tensor-core`・
> `fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・`fandhe-ai-backend-cuda`・`fandhe-ai-backend-metal`・
> `fandhe-ai-backend-rocm`・`fandhe-ai-onnx-interop`・`fandhe-ai-hf-hub`・`fandhe-ai`）の
> **v0.17.0 の公開を完了した**（9 クレートとも sparse index で `"vers":"0.17.0"` を確認済み）。
> 認証は crates.io の Trusted Publishing（`auth: oidc`）で、この経路での初めての実公開である
> （§9。Fandhe-AI/actions#421）。リリースタグ `v0.17.0` は注釈付きタグでコミット `cd517903c` を指し、
> 2026-12-07 に push 済み（タグ object `1b27d1a51`）。framework-compare のピン `fandhe-ai =0.15.0` は
> 変えていない（更新は別 PR で扱う）。

> **追補（2026-12-07・v0.17.1 公開完了）**: `.github/workflows/release.yml`
> （`crate: all`・`version: 0.17.1`・`mode: publish`・`expected_sha` `4b171afc37bd7572a2984fc8e565209c701013a4`。
> run 47812904910。事前の dry-run は run 47812161796〈成功〉。公開 ref は main の
> `4b171afc3`＝#4948 のマージ）により、公開対象 9 クレート（`fandhe-ai-tensor-core`・
> `fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・`fandhe-ai-backend-cuda`・`fandhe-ai-backend-metal`・
> `fandhe-ai-backend-rocm`・`fandhe-ai-onnx-interop`・`fandhe-ai-hf-hub`・`fandhe-ai`）の
> **v0.17.1 の公開を完了した**（9 クレートとも sparse index で `"vers":"0.17.1"` を確認済み）。
> 認証は crates.io の Trusted Publishing（`auth: oidc`）。`fandhe-ai-hf-hub 0.17.1` の index 上の依存は
> `serde_json` `=1.0.157`（normal）で、RUSTSEC-2026-0649・0650 の修正版が公開版に届いた。
> リリースタグ `v0.17.1` は注釈付きタグでコミット `4b171afc3` を指し、2026-12-07 に push 済み
> （タグ object `8676a2286`）。framework-compare のピン `fandhe-ai =0.15.0` は本公開では変えていない
> （更新は別 PR で扱う）。

> **追補（2026-12-09・v0.17.2 公開完了）**: `.github/workflows/release.yml`
> （`crate: all`・`version: 0.17.2`・`mode: publish`・`expected_sha` `3fb515cf66e4a4c9145d9fb938adca4d63c2a070`。
> run 48304295657。事前の dry-run は run 48302983742〈成功〉。公開 ref は main の
> `3fb515cf6`＝#5027 のマージ）により、公開対象 9 クレート（`fandhe-ai-tensor-core`・
> `fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・`fandhe-ai-backend-cuda`・`fandhe-ai-backend-metal`・
> `fandhe-ai-backend-rocm`・`fandhe-ai-onnx-interop`・`fandhe-ai-hf-hub`・`fandhe-ai`）の
> **v0.17.2 の公開を完了した**（9 クレートとも sparse index で `"vers":"0.17.2"` を確認済み）。
> 認証は crates.io の Trusted Publishing（`auth: oidc`）。リリースタグ `v0.17.2` は注釈付きタグで
> コミット `3fb515cf6` を指し、2026-12-09 に push 済み（タグ object `44b65769f`）。framework-compare の
> ピン `fandhe-ai =0.17.1` は所有者判断で本公開では変えていない。

> **追補（2026-12-11・v0.17.3 公開完了）**: `.github/workflows/release.yml`
> （`crate: all`・`version: 0.17.3`・`mode: publish`・`expected_sha` `b2b4d631b567f034561d4005bd5ab1f5bdc4dca5`。
> run 48587379980。事前の dry-run は run 48586444941〈成功〉。公開 ref は main の
> `b2b4d631b`＝#5048 のマージ）により、公開対象 9 クレート（`fandhe-ai-tensor-core`・
> `fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・`fandhe-ai-backend-cuda`・`fandhe-ai-backend-metal`・
> `fandhe-ai-backend-rocm`・`fandhe-ai-onnx-interop`・`fandhe-ai-hf-hub`・`fandhe-ai`）の
> **v0.17.3 の公開を完了した**（9 クレートとも sparse index で `0.17.3`・`yanked=false` を確認済み）。
> 認証は crates.io の Trusted Publishing（`auth: oidc`）。environment `crates-io-release` の承認は
> 2026-12-11 にオーナーの指示で行った。公開版の確認として、空の crate に
> `fandhe-ai-hf-hub = "=0.17.3"` を入れて `cargo generate-lockfile` を実行し、成功して `serde 1.0.230`
> に解決されることを確かめた（0.17.2 は yank された `serde 1.0.229` の固定で解決に失敗していた）。
> リリースタグ `v0.17.3` は注釈付きタグでコミット `b2b4d631b` を指し、2026-12-11 に push 済み
> （タグ object `3c6b5b8bf`）。framework-compare のピン `fandhe-ai =0.17.1` は本公開では変えていない。

> **追補（2026-12-12・v0.18.0 公開完了）**: `.github/workflows/release.yml`
> （`crate: all`・`version: 0.18.0`・`mode: publish`・`expected_sha` `be9a4ffd6b1ca3f875e51f923e3252d2b7b3e572`。
> run 48978216162。事前の dry-run は run 48976682321〈成功〉。公開 ref は main の
> `be9a4ffd6`＝#5143 のマージ）により、公開対象 9 クレート（`fandhe-ai-tensor-core`・
> `fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・`fandhe-ai-backend-cuda`・`fandhe-ai-backend-metal`・
> `fandhe-ai-backend-rocm`・`fandhe-ai-onnx-interop`・`fandhe-ai-hf-hub`・`fandhe-ai`）の
> **v0.18.0 の公開を完了した**（9 クレートとも sparse index で `0.18.0`・`yanked=false` を確認済み）。
> 認証は crates.io の Trusted Publishing（`auth: oidc`）。公開版の確認として、`fandhe-ai = "=0.18.0"` だけを
> 依存に持つ crate で `site/guides/masked-max-pool.md` の例を動かし、`conv1d_relu_masked_max` の出力が
> 通常の合成と一致することを確かめた（Linux x86_64・CPU）。リリースタグ `v0.18.0` は注釈付きタグで
> コミット `be9a4ffd6` を指し、2026-12-12 に push 済み（タグ object `49c150c9b`）。framework-compare の
> ピン `fandhe-ai =0.17.1` は本公開では変えていない。

> **追補（2026-12-19・v0.18.1 公開完了）**: `.github/workflows/release.yml`
> （`crate: all`・`version: 0.18.1`・`mode: publish`・`expected_sha` `fe9d9511b32e0b3768ec07913e115156f172eb04`。
> run 50471963929。事前の dry-run は run 50470263216〈成功〉。公開 ref は main の
> `fe9d9511b`＝#5279 のマージ）により、公開対象 9 クレート（`fandhe-ai-tensor-core`・
> `fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・`fandhe-ai-backend-cuda`・`fandhe-ai-backend-metal`・
> `fandhe-ai-backend-rocm`・`fandhe-ai-onnx-interop`・`fandhe-ai-hf-hub`・`fandhe-ai`）の
> **v0.18.1 の公開を完了した**（9 クレートとも sparse index で `0.18.1`・`yanked=false` を確認済み）。
> 認証は crates.io の Trusted Publishing（`auth: oidc`）。公開版の確認として、`fandhe-ai = "=0.18.1"` と
> `fandhe-ai-hf-hub = "=0.18.1"` だけを依存に持つ crate で `site/guides/masked-max-pool.md` の例を動かし、
> `conv1d_relu_masked_max` の出力と勾配が通常の合成と bit 一致することを確かめた（Linux x86_64・CPU。
> 公開版の Metal は動かしていない）。リリースタグ `v0.18.1` は注釈付きタグでコミット `fe9d9511b` を指し、
> 2026-12-19 に push 済み（タグ object `fe333fc3b`）。framework-compare のピン `fandhe-ai =0.17.1` は
> 本公開では変えていない。

> **追補（2026-12-21・v0.18.2 公開完了）**: `.github/workflows/release.yml`
> （`crate: all`・`version: 0.18.2`・`mode: publish`・`expected_sha` `184fdf8292469d8a72a7e8e27d85ce7f9a0579d0`。
> run 50755229654。事前の dry-run は run 50754593656〈成功・publish は skipped〉。公開 ref は main の
> `184fdf829`＝#5313 のマージ）により、公開対象 9 クレート（`fandhe-ai-tensor-core`・
> `fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`・`fandhe-ai-backend-cuda`・`fandhe-ai-backend-metal`・
> `fandhe-ai-backend-rocm`・`fandhe-ai-onnx-interop`・`fandhe-ai-hf-hub`・`fandhe-ai`）の
> **v0.18.2 の公開を完了した**（9 クレートとも sparse index で `0.18.2`・`yanked=false` を確認済み）。
> 認証は crates.io の Trusted Publishing（`auth: oidc`）。公開版の動作確認（利用者側の crate での実行）は
> 行っていない（0.18.2 の変更は非公開・既定 OFF の記録と再生の内側だけで、公開 API は 0.18.1 から変わらない）。
> リリースタグ `v0.18.2` は注釈付きタグでコミット `184fdf829` を指し、2026-12-21 に push 済み
> （タグ object `0f186245bfb1bbb96c1387f94639a8ed7ca6dd51`）。framework-compare のピン `fandhe-ai =0.17.1` は
> 本公開では変えていない。

> **追補（2026-12-21・v0.18.3 公開完了）**: `.github/workflows/release.yml`
> （`crate: all`・`version: 0.18.3`・`mode: publish`・`expected_sha` `d918b8359c90ed46eb88dedbe07d465fc3f516f8`。
> run 50794549206。事前の dry-run は run 50793810301〈成功・publish は skipped〉。公開 ref は main の
> `d918b8359`＝#5321 の版上げ PR のマージ）により、公開対象 9 クレートの **v0.18.3 の公開を完了した**
> （9 クレートとも sparse index で `0.18.3`・`yanked=false` を確認済み）。認証は crates.io の Trusted
> Publishing（`auth: oidc`）。含まれる変更は、Metal の `fit_on` が `TransformerEncoderLayer` を受け付ける
> #5320、公開の融合 Op で C3 型モデルを手組みする example `text_cnn_masked_max` と site のガイド節 #5317、
> Metal 再生の encode legacy 経路の削除 #5318、コメント修正 #5316。facade の公開 API の形は 0.18.2 から変わらない。
> リリースタグ `v0.18.3` は注釈付きタグでコミット `d918b8359` を指し、2026-12-21 に push 済み
> （タグ object `7d997c65c46e0d89ca4be173efd1b849db7e0491`）。framework-compare のピン `fandhe-ai =0.17.1` は
> 本公開では変えていない。

> **追補（2027-01-01・v0.19.0 公開完了）**: `.github/workflows/release.yml`
> （`crate: all`・`version: 0.19.0`・`mode: publish`・`expected_sha` `fac9623930da8e7b7aeec2a2e5f2eff0b5d89992`。
> run 53125838358。事前の dry-run は run 53124924772〈`fac962393` で成功〉。それより前に、版上げ直後の
> コミットでの dry-run run 52474680739 も成功している。公開 ref は main の `fac962393`＝#5374 のマージで、
> 版上げは #5364〈`ddd30ffa6`〉）により、公開対象 9 クレートの **v0.19.0 の公開を完了した**
> （9 クレートとも sparse index で `0.19.0`・`yanked=false` を確認済み）。認証は crates.io の Trusted
> Publishing（`auth: oidc`）。environment `crates-io-release` の承認は aLiz-Nancy。所有者の公開指示は
> 2027-01-01。これより前の publish の run 53125714654 は、`expected_sha` を渡し忘れたため入力検証
> （Validate inputs）が失敗した（publish ジョブは動かず、何も公開されていない）。含まれる変更は、
> 文章分類の `fandhe_ai::models::{TextCnnConfig, TextCnn, TextCnnTrainer}` #5331 と、Metal の学習の
> 完了待ちの削減 #5035。利用者向けの変更点は `docs/migration/0.19.0.md`。
> リリースタグ `v0.19.0` は注釈付きタグでコミット `fac962393` を指し、push 済み
> （タグ object `85a571f96fc1798746a755e3995381647144e5c5`）。framework-compare のピン `fandhe-ai =0.17.1` は
> 本公開では変えていない。

> **追補（2026-12-07・v0.16.0 のタグの後付け）**: v0.16.0 は 2026-12-01 に旧
> `crates.io release (all crates)` ワークフローの run 46588440699（head `bf0cf3dcf`）で 9 クレートとも
> 公開済みだったが、リリースタグを付けていなかった。§11 の手順 4 に合わせ、注釈付きタグ `v0.16.0` を
> コミット `bf0cf3dcfc828b6e8efc370d8225c6405b43a9f3` に付けて 2026-12-07 に push した（タグ object
> `e4ee220d9`）。コミットは、公開済み `.crate` の `.cargo_vcs_info.json` の `sha1`
> （`fandhe-ai`・`fandhe-ai-tensor-core` とも `bf0cf3dcf`）で確かめた。

> **追補（2026-11-14・v0.15.0 ピン更新。#4176）**: 所有者の承認（2026-11-14・チャットでの
> 明示指示。原文「ok」。#4176）により、framework-compare の承認ピンを `fandhe-ai =0.14.0` から
> `=0.15.0` へ更新した。`Cargo.lock` の差分は自社 8 クレートの版・checksum のみで、外部依存の
> 増減なし。`deny.toml` の allow は変更していない。内訳と承認範囲は
> `docs/framework-compare-harness-decision.md` 4 節。

> **追補（2026-11-05・v0.14.0 ピン更新。#3873）**: 所有者の承認（2026-11-05・チャットでの
> 明示指示。原文「ok」。記録コメント:
> <https://github.com/Fandhe-AI/fandhe-ai/issues/3873#issuecomment-6659367020>）により、
> framework-compare の承認ピンを `fandhe-ai =0.13.0` から `=0.14.0` へ更新した。
> `Cargo.lock` の差分は自社 7 クレートの版・checksum と、facade の通常依存になった自社
> `fandhe-ai-backend-rocm 0.14.0` の新規 1 件のみで、外部依存の増減なし（`libloading 0.9.0` は
> cudarc 経由で既に lock にある）。`deny.toml` の allow は変更していない。内訳と承認範囲は
> `docs/framework-compare-harness-decision.md` 4 節。

> **追補（2026-10-31・v0.13.0 ピン更新）**: 所有者の承認（2026-10-31 の所有者発言
> 「0.13.0 で公開してください。framework-compare のピン =0.13.0 も承認します。」。
> チャットでの明示指示で issue コメントの URL はない）により、framework-compare の承認ピンを
> `fandhe-ai =0.12.0` から `=0.13.0` へ更新した。`Cargo.lock` の差分は自社 7 クレートの
> 版・checksum のみで外部依存の増減なし。`deny.toml` の allow は変更していない。内訳と
> 承認範囲は `docs/framework-compare-harness-decision.md` 4 節。

イシュー #885「初回公開実行と crates.io / docs.rs 反映検証」の実行時（2026-08-23）に
`mode: publish` 実行前の必須ゲート（G0。`cargo publish` は unpublish 不可・yank のみの
不可逆操作であるため設けた事前チェック）を再実測した結果、以下 2 点が未充足であり、
**本イシューでは実公開（`mode: publish` dispatch）を一切実行していない**。

### 10.1 実測結果

| 前提 | 確認コマンド | 実測結果（2026-08-23） |
|------|-------------|------------------------|
| #880（publish メタデータ整備: `repository`/`keywords`/`categories`/`description` 充実）が main に反映済み | `gh issue view 880 --json state` | **未充足**: `"state":"OPEN"`（未マージ。対応 PR #892 も open） |
| GitHub environment `crates-io-release` が required reviewers + deployment branch 制限（main 限定）で設定済み | `gh api repos/Fandhe-AI/fandhe-ai/environments` | **未充足**: `{"total_count":0,"environments":[]}`（environment 自体が未作成） |

上記いずれも `.github/workflows/release.yml` 冒頭コメントが明記する前提条件であり、
未充足のまま `mode: publish` を dispatch すると (a) `manifest has no documentation,
homepage or repository` 等のメタデータ欠落が当該 version に恒久的に残る、
(b) environment 承認ゲートが機能せず誤 dispatch を止められない、の 2 リスクを負う。
よって fail-closed の方針（`.claude/rules/security.md` A08・本ドキュメント冒頭の
「公開は監査可能な CI ワークフロー経由に限定」方針）に従い、実公開を保留した。

### 10.2 dry-run-only の実行有無

8.1 節・8.2 節の時点（#883）で `fandhe-ai-tensor-core` を含む 6 クレート全件の
`cargo publish --dry-run` 実測記録が既に存在し、`no matching package named
fandhe-ai-tensor-core`（依存先未公開時の想定内失敗）等の結果は記録済みである。
release ワークフロー（#884）経由の `mode: dry-run-only` 再実行は追加の実行環境
（GitHub Actions runner）で同じ検証を繰り返すのみで、G0-1（#880）が未マージの間は
同一のメタデータ欠落警告が再現するだけであり新たな知見を追加しない。加えて #880
マージ後は本節の dry-run 結果自体が陳腐化する。よって本イシューでは release.yml の
`workflow_dispatch` を一度も実行していない（`gh workflow run` を叩いていない）。

### 10.3 crates.io 未公開の確認（read-only）

sparse index への到達性のみを read-only な `curl` で確認した（トークン不要・
アップロードなし）。6 クレートすべてで `HTTP 404`（未公開）を確認した。

| クレート | index path | HTTP status |
|---------|------------|--------------|
| `fandhe-ai-tensor-core` | `fa/nd/fandhe-ai-tensor-core` | 404 |
| `fandhe-ai-autodiff` | `fa/nd/fandhe-ai-autodiff` | 404 |
| `fandhe-ai-backend-cpu` | `fa/nd/fandhe-ai-backend-cpu` | 404 |
| `fandhe-ai-backend-cuda` | `fa/nd/fandhe-ai-backend-cuda` | 404 |
| `fandhe-ai-backend-metal` | `fa/nd/fandhe-ai-backend-metal` | 404 |
| `fandhe-ai` | `fa/nd/fandhe-ai` | 404 |

### 10.4 受け入れ条件の充足状況

イシュー #885 の受け入れ条件 (a)（6 クレート公開・docs.rs ビルド成功）・
(b)（新規プロジェクトから `cargo add` して最小例が動作）は、上記のとおり
実公開自体を行っていないため **共に未充足**である。docs.rs ビルド確認・
`cargo add` スモークテストも実行していない（前提の公開が存在しないため実行不能）。

### 10.5 再開に必要な対応（担当・対応リポジトリ外）

- #880（本リポジトリの PR #892）のマージ
- GitHub environment `crates-io-release`（required reviewers + deployment branch
  制限〈main 限定〉）のユーザーによる設定（`.github/workflows/release.yml` 冒頭
  コメント参照。エージェント単独では実施しない）

上記 2 点が満たされた後、9.3 節のトポロジカル順（①→②→③）で、
クレートごとに `-f crate=<crate> -f version=<version>` を明示した
`workflow_dispatch` を実行する（`version` は必須入力で既定値を持たないため、
`-f version=<version>` を省略すると dispatch できない。9.1 節）。dry-run と
publish は同一の `crate`／`version` を渡し、まず `dry-run-only` を green
確認してから `publish`（environment 承認）へ進める（9.2 節）。①のクレート・
`workspace.version`（4 節で確定した公開バージョン）を仮に `0.3.0` とした例:

```sh
gh workflow run release.yml \
  -f crate=fandhe-ai-tensor-core -f version=0.3.0 -f mode=dry-run-only
gh workflow run release.yml \
  -f crate=fandhe-ai-tensor-core -f version=0.3.0 -f mode=publish
```

sparse index 反映確認（9.3 節）後、②→③の各クレートについても
`-f crate=<crate>` のみを対象クレート名に差し替え、`-f version` は
一括バンプ後の同一 `workspace.version` を渡して同様に
`dry-run-only` → `publish` の順で 1 クレートずつ実行する。

## 11. リリース手順まとめ（バージョン更新〜タグ付け。イシュー #886）

4 節（版数バンプ）・9 節（release ワークフロー運用）を通しの手順として
まとめ、公開完了後のタグ付けを新たに確定する。

1. **バージョン更新**: 4 節の手順に従い、ルート `Cargo.toml` の
   `[workspace.package].version` と内部依存 `version = "=x.y.z"`（9 箇所）を
   同時に更新する。`cargo build --workspace`（または `cargo metadata`）で
   更新漏れが fail-closed に検出されることを確認する。続けて 4 節の手順 4 で
   テスト fixture の `Cargo.lock` を再生成し、同じ PR に含める。
2. **PR → CI green → main マージ**: 通常の Conventional Commits フロー
   （`build(workspace):` 等）で PR を作成し、`ci-complete` を含む必須
   チェックが green であることを確認してから main へマージする。
3. **release ワークフローの実行**: 9.2〜9.3 節の手順（公開するコミットの SHA を
   `expected_sha` に渡し、`dry-run-only` → `publish`）に従い、main へのマージ後の
   コミットを起点に `release.yml` を実行する。通常は `crate: all`（12 節）で
   9 クレートを 1 回の dispatch・1 回の承認で公開する。単体で公開する場合は
   9.3 節の依存順で 1 クレートずつ実行する。
4. **公開完了後のタグ付け**: 公開クレート全件の `publish` 完了・sparse
   index への反映確認（9.3 節。`all` は publish ジョブが照合済み）後、公開した main コミットへ注釈付きタグ
   `vX.Y.Z`（`workspace.version` と同一の単一タグ。lockstep のためクレート
   別タグは付けない）を付与し push する。

   ```sh
   git tag -a vX.Y.Z -m "release: vX.Y.Z" <公開完了時点の main コミット sha>
   git push origin vX.Y.Z
   ```

   このタグは **記録用（公開済みバージョンと main コミットの対応関係を
   追跡する目的）であり、CI トリガーではない**。release ワークフロー
   （#884）は `workflow_dispatch` のみをトリガーとする方式に確定済みで
   （`.claude/rules/ci.md` release.yml 節）、タグ push によるワークフロー
   起動は行わない。
5. **変更履歴への追記**: 本ドキュメントの「変更履歴」節に、公開したバージョン・
   対応イシュー・付与したタグを追記する。

GitHub Release の作成等、タグ付け以降の追加運用は本ドキュメントのスコープ
外とする（必要になった時点で別イシューとして起票し検討する）。

## 12. 一括リリース（`crate: all`。旧 `release-all.yml`）

2026-08-23 のユーザー指示で一括リリース用に新設した `.github/workflows/release-all.yml` は、
Fandhe-AI/actions#413 で `release.yml` の `crate: all` に統合し、削除した。Trusted Publishing の
登録は `release.yml` の 1 本に対応するため、公開のワークフローを 2 本に分けない。

### 12.1 `all` と単体の使い分け

| | 単体（9 クレートのどれか） | `all` |
|---|---|---|
| 対象 | 入力で選んだ 1 クレート | 公開 9 クレート（`release.yml` の `crates:` に列挙。`workspace: true` は使わない） |
| 用途 | 1 クレートずつの実行・復旧 | 通常運用（1 回の dispatch・1 回の承認で完了） |
| 承認 | クレートごとに 1 回 | 全体で 1 回 |
| 途中失敗 | 失敗したクレートから再実行 | Re-run failed jobs（公開済みで `cksum` が一致するものは飛ばす。9.4 節） |

### 12.2 一覧の管理

`all` の一覧は `release.yml` の `crates:` の式に 9 件を空白区切りで書き、`crate` の選択肢（`all` を
除く）と同じ集合に保つ。公開クレートを追加・削除するときは両方を変える。共通側は各名前が
workspace の公開可能なメンバーで、`Cargo.toml` の版が入力と一致することを確かめ、依存順を計算する。
2 件以上の公開には cargo 1.91 以上が要る（共通側が確かめる）。crates.io にまだ無いクレートを足した
ときの初回公開は 9.6 節の手順による（`release.yml` だけでは公開できない）。

### 12.3 前提条件・既知の制約

- **承認が全体に効くのは、environment `crates-io-release` に required reviewers と deployment
  branch 制限（main のみ）が設定されていることが前提である**（2026-08-23 に設定済み。10 節追補）。
  environment が削除・改変された場合は、復旧するまで `mode: publish` を実運用しない。
- **単体と `all` の相互排他は concurrency で保証する**: `release.yml` はワークフロー全体で 1 つの
  concurrency グループ（`crates-io-release`・cancel-in-progress: false・`queue: max`）を使う。
- 9 件の publish ジョブの上限は 280 分（共通側の時間の予算〈同設計 §6.5〉で 9 件の最悪値 約 277 分）。
  予算が足りなければ公開を始めずに止まり、Re-run failed jobs で続きから再開する。
- OIDC のトークンは 30 分で切れるので、9 件の公開がその間に終わらなければ途中で止まる。
  Re-run failed jobs で再開する（9.4 節。environment の承認がもう一度要る）。

## 13. 7 クレート目 `fandhe-ai-onnx-interop` の公開準備と検証記録（#1963）

イシュー #1963 のユーザー承認（2026-09-17）を受け、`onnx-interop` を
`fandhe-ai-onnx-interop` として公開対象へ追加した。本節の記述時点（2026-09-17）では**公開準備の
みで実 publish は未実施**だった。その後 v0.10.0（2026-10-03）で
`release-all.yml`（run 37112020053）を通じて**初回公開を完了した**（§10 追補）。

### 13.1 依存グラフ上の位置づけ

`fandhe-ai-onnx-interop` は `[dependencies]` に `fandhe-ai-tensor-core` のみを
持ち、facade（`fandhe-ai`）は現時点で `fandhe-ai-onnx-interop` に依存しない
（本節は §13 執筆時点〈#2013〉のスナップショット。facade → onnx-interop
の通常依存結線は #2017（ONNX import）・safetensors 再エクスポートは
#2019 でそれぞれ完了済みであり、safetensors save／load のラッパー自体は
「未提供」ではなくなっている。詳細は `docs/facade-onnx-import-exposure-
decision.md` §12・`docs/facade-safetensors-exposure-decision.md` §11 を
参照。`crates/facade/tests/api_surface.rs` の承認済み依存形状ガードは
不変）。よって 3 節のトポロジカル順は次のとおり更新される。

```
① fandhe-ai-tensor-core
       │
       ├──▶ ② fandhe-ai-autodiff / fandhe-ai-backend-cpu /
       │       fandhe-ai-backend-cuda / fandhe-ai-backend-metal /
       │       fandhe-ai-onnx-interop（順不同・facade は非依存）
       │
       └──▶ ③ fandhe-ai
```

2 節「`[dev-dependencies]` の公開クレート間依存」の対象箇所にも
`onnx-interop ⇄ bench-harness`（非公開クレートへの dev-dep のため既存規則の
まま version 非併記）に加え、`onnx-interop → fandhe-ai-autodiff`・
`onnx-interop → fandhe-ai-backend-cpu`（いずれも片方向・循環なし）の 2 行が
追加される。1 節・4 節「内部依存 `version` 併記箇所」は 9 → **10 箇所**へ増える
（`fandhe-ai-onnx-interop` の `[dependencies].fandhe-ai-tensor-core`）。6 節
「非公開クレート」の一覧は `guardrail`・`self-repair`・`bench-harness`・
`docs-site` の 4 クレートへ変わる（`onnx-interop` が公開側へ移動したため）。

### 13.2 rename・公開メタデータの内容

`crates/onnx-interop/Cargo.toml` を 7 節までの公開クレート（`fandhe-ai-
tensor-core` 等）と同型のフィールド構成（`name`・英語 `description`・
`repository.workspace`・`readme = "README.md"`・`publish = true`・
`keywords`／`categories`）へ整備し、`README.md`・`LICENSE-APACHE`・
`LICENSE-MIT` を新規同梱した。`[dependencies].fandhe-ai-tensor-core` へ
`version = "=0.9.0"` を併記し、`[dev-dependencies]`（`bench-harness`・
`fandhe-ai-autodiff`・`fandhe-ai-backend-cpu`）は 2 節の strip 方針どおり
version 非併記のまま維持した。

### 13.3 検証記録（実測。2026-09-17）

- `cargo package --list -p fandhe-ai-onnx-interop --locked`: `README.md`・
  `LICENSE-APACHE`・`LICENSE-MIT`・`src/**`・`tests/**`（fixtures 含む）が
  同梱され、意図しないファイルの混入なしを確認した。
- 単一クレート `cargo publish -p fandhe-ai-onnx-interop --dry-run --locked`:
  `git log v0.9.0..HEAD --oneline -- crates/onnx-interop/src` は本 rename
  コミット自身（doc comment のみの変更）1 件のみで実質無変更（アルゴリズム
  的な変更なし）であることを確認したうえで実行し、registry 版
  `fandhe-ai-tensor-core 0.9.0` に対する verify ビルドが成功することを
  実測確認した（Packaging → Verifying → `warning: aborting upload due to
  dry run` まで成功）。
- 7 パッケージ一括 `cargo publish --dry-run --locked -p fandhe-ai-tensor-core
  -p fandhe-ai-autodiff -p fandhe-ai-backend-cpu -p fandhe-ai-backend-cuda
  -p fandhe-ai-backend-metal -p fandhe-ai-onnx-interop -p fandhe-ai`
  （`env.RELEASE_CRATES` と同一順）が Packaging → Verifying → dry-run 中断
  まで全 7 件成功することを確認した。
- `target/package/fandhe-ai-onnx-interop-0.9.0/Cargo.toml`（正規化済み
  マニフェスト）で `[dev-dependencies]` の path-only 依存（`bench-harness`
  等）が strip され、`fandhe-ai-tensor-core` が `version = "=0.9.0"` で
  残ることを確認した。
- `cargo deny --locked check advisories bans licenses sources`: `bans ok`
  （`publish = true` 化後も `version` 併記により `wildcards = "deny"` に
  抵触しないことの裏付け）を含め全項目 green。
- `scripts/check-forbidden-deps.sh lock-all`: green（`onnx-interop` の
  rename が framework-compare／oss-gemm-compare の専用契約検査へ影響しない
  ことを確認）。

`.github/workflows/release-all.yml` の `env.RELEASE_CRATES`・
`.github/workflows/release.yml` の `crate` choice 入力にも
`fandhe-ai-onnx-interop` を追加済み（`fandhe-ai-backend-metal` の後・
`fandhe-ai` の前）。実際の `cargo publish`（`mode: publish`・environment
承認）は次回リリースサイクルでユーザーが実行する。

### 13.4 追補（イシュー #2017・2026-09-17）: facade が onnx-interop へ依存するようになった

13.1 の「facade（`fandhe-ai`）は現時点で `fandhe-ai-onnx-interop` に
依存しない」という記述は **#2017 で ONNX import（`fandhe_ai::interop::
onnx::{OnnxModel, OnnxValue, OnnxError}`）を facade 公開したことにより
事実が変わった**。`crates/facade/Cargo.toml` に `fandhe-ai-onnx-interop`
への通常依存（`version = "=0.9.0"` 併記済み。1 節の方針どおり）を追加
したため、13.1 の依存グラフ図は次のとおり更新される（③ が ②′ の一部
〈`fandhe-ai-onnx-interop`〉にも依存するようになった点のみが差分）。

```
① fandhe-ai-tensor-core
       │
       ├──▶ ②  fandhe-ai-autodiff / fandhe-ai-backend-cpu /
       │        fandhe-ai-backend-cuda / fandhe-ai-backend-metal
       │
       ├──▶ ②′ fandhe-ai-onnx-interop
       │
       └──▶ ③ fandhe-ai（① 〜 ②′ すべてに依存）
```

`env.RELEASE_CRATES`（トポロジカル順）は既に 13 節で `fandhe-ai-onnx-
interop` を `fandhe-ai-backend-metal` の後・`fandhe-ai` の前に置いて
いたため、本追補による公開順序自体への影響はない（facade が
`fandhe-ai-onnx-interop` へ依存する形は元々の順序と整合していた）。
1・2・4・6 節「6 クレート時点の記述」は本追補時点でも 7 クレート構成へ
の差分を 13 節が正として扱う方針のまま不変（依存グラフの追加差分は
本節が正）。

### 13.5 追補（イシュー #2036・2026-09-18）: `fandhe-ai-onnx-interop` が `fandhe-ai-autodiff` へ依存するようになった

`onnx::export_nn`（`nn::Module` の層列から `ExportNode` 列＋initializer を
組み立てる橋渡し。`docs/facade-onnx-export-exposure-decision.md` §15.7
承認事項 1「onnx-interop → autodiff 通常依存化」。**2026-09-18 に親
#2034 へユーザー承認コメントが投稿され項 1〜4 承認・項 5 保留で確定
した**〈https://github.com/Fandhe-AI/fandhe-ai/issues/2034#issuecomment-5726738002〉。
実装自体は issue #2036 本文の作業項目に基づき承認確定前に着手したが、
承認範囲（項 1）と一致するため変更は不要だった）を受け、`crates/onnx-interop/
Cargo.toml` の `[dependencies]` へ `fandhe-ai-autodiff = { version =
"=0.9.0", .. }` を追加した（1 節の方針どおり `path` + `version` 併記）。
旧来 `[dev-dependencies]`（`tests/st_checkpoint.rs` 用。version 非併記）
にあった同名エントリは通常依存へ統合され二重宣言を解消した。

依存グラフの更新（13.4 の図に対する差分。②′ が ② の一部
〈`fandhe-ai-autodiff`〉にも依存するようになった点のみ）:

```
① fandhe-ai-tensor-core
       │
       ├──▶ ②  fandhe-ai-autodiff / fandhe-ai-backend-cpu /
       │        fandhe-ai-backend-cuda / fandhe-ai-backend-metal
       │
       ├──▶ ②′ fandhe-ai-onnx-interop（② の fandhe-ai-autodiff にも依存）
       │
       └──▶ ③ fandhe-ai（① 〜 ②′ すべてに依存）
```

`env.RELEASE_CRATES` の公開順序（`fandhe-ai-tensor-core` →
`fandhe-ai-autodiff` → … → `fandhe-ai-onnx-interop` → `fandhe-ai`）は
元々 `fandhe-ai-autodiff` を `fandhe-ai-onnx-interop` より先に置いていた
ため、本追補による公開順序自体への影響はない。1・4 節「内部依存
`version` 併記箇所」は 10 → **11 箇所**へ増える
（`fandhe-ai-onnx-interop` の `[dependencies].fandhe-ai-autodiff`）。
2 節「`[dev-dependencies]` の公開クレート間依存」の一覧から
`onnx-interop → fandhe-ai-autodiff` の行が通常依存へ移動して消える
（`onnx-interop → fandhe-ai-backend-cpu`〈`tests/st_checkpoint.rs` 用〉・
`onnx-interop ⇄ bench-harness` は不変のまま残る）。

**検証記録（実測。2026-09-18）**: `cargo tree -p fandhe-ai-onnx-interop
--edges normal` で `fandhe-ai-autodiff` が normal 辺として現れ循環が
無いことを確認、`Cargo.lock` は無変更（`git diff --exit-code Cargo.lock`
差分ゼロ）、7 パッケージ一括 `cargo publish --dry-run --locked`（§13.3 と
同一順序）が全 7 件成功することを確認した。`cargo deny --locked check
advisories bans licenses sources`・`scripts/check-forbidden-deps.sh
lock-all` も green。

## 14. `fandhe-ai-hf-hub` の公開準備と検証記録（#3773）

#3771 の所有者回答（2026-11-01。
<https://github.com/Fandhe-AI/fandhe-ai/issues/3771#issuecomment-6554565469>）で、
`hf-hub` を案 A（0.14.0 で crates.io 公開）とすることが承認された。本節は**リポジトリ側の
公開準備と検証の記録**であり、実 publish・タグ付け・版のバンプ・ピン更新は行っていない
（Phase 11 で所有者が明示的に指示したときだけ行う）。§1〜§12 の「6 クレート」「7 クレート」は
史実の記述として変えない（§13.4 と同じ方針）。

### 14.1 依存グラフ上の位置づけ

- `fandhe-ai-hf-hub` → `fandhe-ai`（facade）の一方向のみ。公開順は **facade の後（最後）**。
- facade を含む既存の公開クレートは hf-hub に依存しない。`cargo tree -i fandhe-ai-hf-hub -e normal --locked`
  は hf-hub 自身だけを返す（2026-11-01 実測）。
- `release-all.yml` の `RELEASE_CRATES` は末尾に `fandhe-ai-hf-hub` を追加（複数 `-p` の
  publish は cargo が依存順を解決する。§12.2）。`release.yml` の `crate` choice にも追加し、
  単体実行のトポロジカル順は「④ hf-hub（facade に依存）」。両ワークフローの件数表記は
  件数に依存しない表現へ直した（兄弟の #3774〈backend-rocm〉と同じ箇所を触るための衝突対策）。

### 14.2 公開メタデータ

- `crates/hf-hub/Cargo.toml`: 英語の `description`、`repository.workspace = true`、
  `readme = "README.md"`、`keywords`（5 個）、`categories = ["science", "api-bindings"]`
  （スラッグは `https://crates.io/api/v1/categories` で実在を確認）、`publish = true`。
- facade への path 依存に `version = "=0.13.0"` を併記した。**`=0.14.0` にはしない**
  （workspace version が 0.13.0 のままだと `cargo metadata` が失敗する。§4）。0.14.0 へは
  Phase 11 の lockstep バンプで他の内部依存と一緒に上げる（§4 の対象に hf-hub の facade 依存が加わる）。
- `crates/hf-hub/LICENSE-APACHE`・`LICENSE-MIT` をルートからコピー（onnx-interop と同一内容を `cmp` で確認）。
- `deny.toml`: 設定値は不変。非公開クレート一覧のコメントから hf-hub を外した
  （公開クレートの path 依存は `version` 併記で `wildcards = "deny"` を満たす）。

### 14.3 検証記録（2026-11-01 実測）

| 項目 | 結果 |
|---|---|
| crates.io 名の空き | 404（未登録）。詳細は `docs/crates-io-naming-decision.md` の hf-hub 節 |
| `cargo pkgid -p fandhe-ai-hf-hub --locked` | `...crates/hf-hub#fandhe-ai-hf-hub@0.13.0` |
| `cargo package --list -p fandhe-ai-hf-hub --locked` | README・LICENSE-APACHE・LICENSE-MIT・`src/**`・`tests/api_surface.rs` のみ（意図しないファイルなし） |
| `cargo test -p fandhe-ai-hf-hub --locked` | 57 passed・6 ignored（実通信）／16 passed／2 passed。公開面のガードは `publish = true` とインライン `version` 併記で誤検知しない |
| `cargo clippy -p fandhe-ai-hf-hub --all-targets --locked -- -D warnings` | pass |
| `Cargo.lock` | 差分なし（依存の追加・更新なし） |
| 多パッケージ dry-run（§8.1 と同形。`RELEASE_CRATES` と同じ 8 件の `-p`） | 全 8 件が Packaging → Verifying → `aborting upload due to dry run` に到達（既公開の 0.13.0 でも error にならず完走） |
| `cargo deny --locked check advisories bans licenses sources` | 全項目 ok（新しい allow 識別子は不要） |
| `scripts/check-forbidden-deps.sh lock-all`・`scripts/check-workflow-runner-policy.sh check` | ok |

`actionlint` は手元に未導入のため**未実行**。ワークフローの変更は名前・件数表記と
リスト要素の追加だけで、ジョブ・トリガー・permissions・runner・environment は不変
（ruleset の required checks に影響しない）。

### 14.4 Phase 11（実公開）の前提（本 PR の範囲外）

- #3847（README・クレート doc の「1 段目は `publish = false`」の記述更新、
  `docs/compat-api-scope.md` §0 の限定例外、facade 側ガード）のマージ
  （#3847 で実施済み。ガードは `facade_does_not_depend_on_hf_hub`）。
- 0.14.0 への lockstep バンプ（§4。hf-hub の facade 依存の `version` 併記を含む）。
- environment `crates-io-release` の承認。
- CLAUDE.md・README・`site/` の「7 クレート」「非公開の hf-hub」表記の更新は #3775（#3775 で更新済み）。

> **追補（2026-11-05・v0.14.0 公開完了。#3872）**: 上記の前提を経て `fandhe-ai-hf-hub` 0.14.0 を
> 初回公開した（`release-all.yml` `mode: publish` run 42034541697。sparse index で 0.14.0・
> yanked=false を確認済み。詳細は §10 の追補）。

> **追補（2026-11-14・v0.15.0 公開完了。#4175）**: `fandhe-ai-hf-hub` 0.15.0 を公開した
> （通常の lockstep 公開。初回公開ではない。`release-all.yml` `mode: publish` run 43598095320。
> sparse index で 0.15.0・yanked=false を確認済み。詳細は §10 の追補）。

## 15. 8 クレート目 `fandhe-ai-backend-rocm` の公開準備と検証記録（#3774）

所有者の承認（#3771 の回答 <https://github.com/Fandhe-AI/fandhe-ai/issues/3771#issuecomment-6554565469>、
2026-11-01）の Q2「`fandhe-ai-backend-rocm` を 0.14.0 で crates.io に公開する」を受け、
公開できる状態に整えた。**本節の時点では公開準備のみで、実 `cargo publish`・版の 0.14.0 への
バンプ・framework-compare のピン更新は未実施**である（Phase 11 で所有者が明示的に指示・承認したときだけ行う）。
`libloading`（第 12 区分・`=0.9.0`）の版・用途条件は変えない。

### 15.1 依存グラフ上の位置づけ

`backend-rocm` の `[dependencies]` は `fandhe-ai-tensor-core`・`fandhe-ai-backend-cpu`（どちらも公開済み）
と `libloading`。`[dev-dependencies]` はない。facade は現時点で `backend-rocm` に依存しない
（通常依存にするのは #3853）。3 節のトポロジカル順は次のとおり更新される。

```
① fandhe-ai-tensor-core
       │
       ├──▶ ② fandhe-ai-autodiff / fandhe-ai-backend-cpu /
       │       fandhe-ai-backend-cuda / fandhe-ai-backend-metal /
       │       fandhe-ai-onnx-interop（順不同）
       │            │
       │            └──▶ ②″ fandhe-ai-backend-rocm（backend-cpu の公開後）
       │
       └──▶ ③ fandhe-ai
```

`RELEASE_CRATES`（`release-all.yml`）と `release.yml` の `crate` の選択肢には `fandhe-ai-backend-cpu` の
直後・`fandhe-ai-backend-cuda` の前に追加した（列挙順は cargo の動作に影響しない。承認の
「backend-cpu の後・facade の前」に合わせた並び）。`hf-hub`（#3773）が公開されれば facade に依存する
ため 9 番目になる。

### 15.2 公開メタデータの内容

`crates/backend-rocm/Cargo.toml` を 7 節までの公開クレートと同型へ整備した: `publish = true`、
英語 `description`（「Experimental」を明示）、`repository.workspace`、`readme = "README.md"`、
`keywords`／`categories`（backend-cuda と同じ検証済み slug）、`LICENSE-APACHE`・`LICENSE-MIT` の同梱、
`fandhe-ai-tensor-core`・`fandhe-ai-backend-cpu` への `version = "=0.13.0"` 併記（2 箇所増）。
版は 0.13.0 のまま（lockstep のバンプは Phase 11）。バンプ時にこの 2 箇所を更新し忘れると、
`cargo publish` が依存先の版を解決できず fail-closed で検出される。非公開クレートの一覧は
`guardrail`・`self-repair`・`bench-harness`・`docs-site`・`hf-hub` になる。

### 15.3 名前の空きの実測（読み取りのみ・GET）

`docs/crates-io-naming-decision.md`「8 件目」に記録した（2026-11-01 06:58 UTC。いずれも HTTP 404）。

### 15.4 検証記録（実測。2026-11-01・ROCm 非搭載の Linux）

- `bash scripts/check-rocm-absent.sh assert`: `OK: ROCm の構成物は検出されませんでした（非搭載を確認）`
  （ビルドの前に実行）。
- `cargo build -p fandhe-ai-backend-rocm --locked`・`cargo test -p fandhe-ai-backend-rocm --locked`・
  `cargo clippy -p fandhe-ai-backend-rocm --all-targets --locked -- -D warnings`・
  `RUSTDOCFLAGS="-D warnings" cargo doc -p fandhe-ai-backend-rocm --no-deps --locked`・`cargo fmt --all --check`: すべて green
  （`*_real_device.rs` は `#[ignore]` のまま）。
- `cargo package --list --allow-dirty -p fandhe-ai-backend-rocm --locked`: `README.md`・`LICENSE-APACHE`・
  `LICENSE-MIT`・`Cargo.toml`・`Cargo.lock`・`src/**`・`tests/**`（計 105 ファイル）。`build.rs` なし。意図しないファイルの混入なし。
- 8 パッケージ一括 dry-run（`cargo publish --dry-run --allow-dirty --locked -p fandhe-ai-tensor-core -p fandhe-ai-autodiff
  -p fandhe-ai-backend-cpu -p fandhe-ai-backend-rocm -p fandhe-ai-backend-cuda -p fandhe-ai-backend-metal
  -p fandhe-ai-onnx-interop -p fandhe-ai`。`--allow-dirty` は未コミット状態で実測したため）: exit 0。8 件すべてが
  Packaging → Verifying → `aborting upload due to dry run` まで進んだ。既公開の 7 クレートの 0.13.0 は
  `already exists on crates.io index` の警告（想定内。§13.3 と同じ）。
- 正規化後の `Cargo.toml`: 内部依存 2 件が `=0.13.0`、`libloading` が `=0.9.0`、`build = false`、`links` なし。
- `cargo tree -p fandhe-ai-backend-rocm -e normal --locked --target all` は lock 既存の crate のみ。
  `cargo tree -p fandhe-ai -e normal --locked` に `backend-rocm` は出ない。`Cargo.lock` の差分なし（依存の追加・版更新なし）。
- `cargo deny --locked check advisories bans licenses sources`: `advisories ok, bans ok, licenses ok, sources ok`
  （`publish = true` 後も wildcards に当たらない）。`scripts/check-forbidden-deps.sh lock-all`・
  `scripts/check-workflow-runner-policy.sh check`: ok。`cargo test -p fandhe-ai --test api_surface --locked`
  （facade が `backend-rocm` に通常依存しない保留ガードを含む）: green。
- 単一クレートの dry-run（`-p fandhe-ai-backend-rocm` のみ）: 成功（依存先 2 件は crates.io の 0.13.0 を取得して Verifying〈ビルド〉まで通り、`aborting upload due to dry run`）。

### 15.5 ROCm 非搭載でのビルド成立（公開物でも保たれること）

dry-run の Verifying 段は、展開した `.crate` を ROCm 非搭載の環境（上記 assert で確認済み）でビルドしており、
8 件目の `fandhe-ai-backend-rocm` も成功した。`build.rs` も `#[link]` も持たず、`libloading` で
実行時にロードするだけなので、公開物でも ROCm 非搭載でビルドできる。CI の `build-no-cuda-toolkit` ジョブは変更していない。

### 15.6 libloading の扱い

第 12 区分（`=0.9.0`・利用クレートは `backend-rocm` のみ）は不変。公開物の通常依存に入る。
追加の依存・新しい allow 識別子はない（`docs/license-matrix.md` 追加確認〈#3774〉）。

### 15.7 実公開の前に確認すること（Phase 11）

`RELEASE_CRATES`（現在は `release.yml` の `crate: all` の一覧。12 節）に含めたまま次の `release-all`（現在は `crate: all`）を `mode: publish` で dispatch すると 0.14.0 として公開される。
承認の条件（`docs/backend-rocm-device-exposure-decision.md` §10）により、dispatch の前に
**#3159・#3867 の実機 parity が pass していること**を確かめる。両方とも**未実測**（本節の時点）である。
未実測のままなら公開せず所有者へ戻し、`RELEASE_CRATES` から一時的に外すかを判断してもらう。

### 15.8 facade の通常依存化（#3852）

#3852 で `fandhe-ai`（facade）が `fandhe-ai-backend-rocm` を素の `[dependencies]` に持つようになった（承認: <https://github.com/Fandhe-AI/fandhe-ai/issues/3771#issuecomment-6554565469>）。
§15.1 の「facade は現時点で backend-rocm に依存しない（#3853）」と §15.4 の「`cargo tree -p fandhe-ai` に backend-rocm は出ない」は、この時点で古くなった。更新後の依存の向き:

```
① tensor-core, autodiff, backend-cpu → ②″ backend-rocm → ③ fandhe-ai（backend-cuda・backend-metal・onnx-interop も依存）→ hf-hub
```

- 公開順は変わらない（backend-rocm は fandhe-ai より前）。外部 crate の増減はない（`libloading =0.9.0` は既に cudarc 経由で入っている）。
- **単体の dry-run／publish の注意**: 公開物の manifest から path が外れ、crates.io に `fandhe-ai-backend-rocm 0.13.0` が無い間は、`release.yml`（単体クレートの再実行・復旧経路）で `fandhe-ai` を dry-run／publish すると失敗する。`release-all.yml` の一括 dry-run は workspace 内の兄弟を解決するので通る（#3852 で `cargo publish --dry-run --locked --allow-dirty` を 9 クレート一括で実行し通ることを確認）。
- **Phase 11 への申し送り**: #3159・#3867 が未実測のまま backend-rocm を `RELEASE_CRATES` から一時的に外す場合は、facade の依存も同時に外す必要がある（外さないと facade の publish が失敗する）。判断は所有者。

> **追補（2026-11-05・v0.14.0 公開完了。#3872）**: #3159・#3867 の ROCm 実機 parity は
> **未実測のままで、本節の条件は満たしていない**。MI300X の実機 parity は未実測のまま所有者が保留とし、
> 所有者の明示指示（2026-11-05・チャットでの明示指示。原文「ok / MI300X は保留で公開して大丈夫です」。
> 記録コメント: <https://github.com/Fandhe-AI/fandhe-ai/issues/3872#issuecomment-6658988726>）により、
> 条件を満たしたのではなく**所有者の判断による例外として**、backend-rocm を `RELEASE_CRATES` に残したまま
> `fandhe-ai-backend-rocm` 0.14.0 を公開した（初回公開。`release-all.yml` run 42034541697）。
> 実機 parity の追跡は #3159・#3867 に残る。

> **追補（2026-11-14・v0.15.0 公開完了。#4175）**: `fandhe-ai-backend-rocm` 0.15.0 を公開した
> （通常の lockstep 公開。初回公開ではない。`release-all.yml` run 43598095320）。ROCm 実機 parity は
> **未実測のまま**で、本節の条件（#3159・#3867 の ROCm 実機 parity pass）は満たしていない。
> 2026-11-14 の所有者判断で MI300X を今は使わないことになり、Phase 5（#4169）はツリーから外した。
> 公開は所有者の明示指示（2026-11-14・チャットでの明示指示。原文「ok」。#4175 の承認）に基づく。

## 変更履歴

- 2027-01-01（v0.19.0 公開完了）: `release.yml`（`crate: all`・`version: 0.19.0`・`mode: publish`・
  `expected_sha` `fac9623930da8e7b7aeec2a2e5f2eff0b5d89992`〈#5374 のマージ。版上げは #5364〉。
  run 53125838358。事前の dry-run は run 53124924772〈成功〉と、版上げ直後のコミットでの run 52474680739
  〈成功〉。先の publish の run 53125714654 は `expected_sha` の渡し忘れで入力検証が失敗し、何も公開して
  いない）で公開対象 9 クレートの v0.19.0 の公開を完了した（9 クレートとも sparse index で
  `0.19.0`・`yanked=false` を確認済み）。認証は Trusted Publishing（`auth: oidc`）。注釈付きタグ
  `v0.19.0` は `fac962393`（タグ object `85a571f96fc1798746a755e3995381647144e5c5`）。§10 の追補に記録した。
  framework-compare のピン `=0.17.1` は変えていない。

- 2026-12-29（v0.19.0 マイナーリリース・バンプ）: 公開対象 9 クレートを lockstep で
  0.18.3 → 0.19.0 に上げた（準備だけ。公開するかは所有者の判断待ち）。目的は、文章分類のモデルと学習器
  `fandhe_ai::models::{TextCnnConfig, TextCnn, TextCnnTrainer}`（#5331）と、Metal の学習の完了待ちの削減
  （#5035）を公開版へ届けること。facade の公開 API を足すため版は 0.19.0（既存の署名の変更はない）。
  変えたもの: ルート `Cargo.toml` の `workspace.version`、内部依存の `version = "=0.19.0"` 16 箇所、
  ルート `Cargo.lock`（workspace メンバー 13 件の版だけ）、`scripts/bench/oss-gemm-compare/Cargo.lock`
  （path 依存のメンバー 5 件の版だけ）、テスト fixture の独立 crate の `Cargo.lock` 2 件、各 crate README の
  依存例。外部依存の版・checksum・source の変更はない。framework-compare のピン `=0.17.1` は変えていない
  （承認なし）。移行ノート `docs/migration/0.19.0.md` を新設した。`release.yml` の実行（dry-run を含む）と
  注釈付きタグ `v0.19.0` は未実施。（追補: 2027-01-01 に `release.yml` run 53125838358 で公開し、
  注釈付きタグ `v0.19.0` を `fac962393` に付けた。上の「v0.19.0 公開完了」の項）

- 2026-12-21（v0.18.3 公開完了）: `release.yml`（`crate: all`・`version: 0.18.3`・`mode: publish`・
  `expected_sha` `d918b8359c90ed46eb88dedbe07d465fc3f516f8`〈#5321 の版上げ PR のマージ〉。run 50794549206。事前の
  dry-run は run 50793810301〈成功〉）で公開対象 9 クレートの v0.18.3 の公開を完了した（9 クレートとも
  sparse index で `0.18.3`・`yanked=false` を確認済み）。認証は Trusted Publishing（`auth: oidc`）。注釈付きタグ
  `v0.18.3` は `d918b8359`（タグ object `7d997c65c46e0d89ca4be173efd1b849db7e0491`）。§10 の追補に記録した。
  framework-compare のピン `=0.17.1` は変えていない。

- 2026-12-21（v0.18.3 パッチリリース・バンプ）: 公開対象 9 クレートを lockstep で
  0.18.2 → 0.18.3 に上げた（所有者の公開指示 2026-12-21）。目的は、v0.18.2 以降の facade の変更
  （Metal の `fit_on` が `TransformerEncoderLayer` を受け付ける #5320〈MSE・SGD の範囲〉、公開の融合 Op で
  C3 型モデルを手組みする example `text_cnn_masked_max` と site のガイド節 #5317）と、Metal 再生の
  encode legacy 経路の削除（#5318。内部クレート・数値は不変）を公開版へ届けること。facade の公開 API の
  形の変更・破壊的変更はないため版は 0.18.3。変えたもの: ルート `Cargo.toml` の `workspace.version`、
  内部依存の `version = "=0.18.3"` 16 箇所、ルート `Cargo.lock`（workspace メンバー 13 件の版だけ）、
  `scripts/bench/oss-gemm-compare/Cargo.lock`（path 依存のメンバー 5 件の版だけ）、テスト fixture の
  独立 crate の `Cargo.lock` 2 件、各 crate README の依存例。外部依存の版・checksum・source の変更はない。
  framework-compare のピン `=0.17.1` は変えていない（承認なし）。学習 step の再生は非公開・既定 OFF の
  まま。移行ノート `docs/migration/0.18.3.md` を新設した。公開（`release.yml`）と注釈付きタグ
  `v0.18.3` の結果は、公開完了の記録に残す。（追補: 2026-12-21 に `release.yml` run 50794549206 で公開し、
  注釈付きタグ `v0.18.3` を `d918b8359` に付けた。上の「v0.18.3 公開完了」の項）

- 2026-12-21（v0.18.2 公開完了）: `release.yml`（`crate: all`・`version: 0.18.2`・`mode: publish`・
  `expected_sha` `184fdf8292469d8a72a7e8e27d85ce7f9a0579d0`〈#5313 のマージ〉。run 50755229654。事前の
  dry-run は run 50754593656〈成功〉）で公開対象 9 クレートの v0.18.2 の公開を完了した（9 クレートとも
  sparse index で `0.18.2`・`yanked=false` を確認済み）。認証は Trusted Publishing（`auth: oidc`）。注釈付きタグ
  `v0.18.2` は `184fdf829`（タグ object `0f186245bfb1bbb96c1387f94639a8ed7ca6dd51`）。§10 の追補に記録した。
  framework-compare のピン `=0.17.1` は変えていない。

- 2026-12-21（v0.18.2 パッチリリース・バンプ）: 公開対象 9 クレートを lockstep で
  0.18.1 → 0.18.2 に上げた（所有者の指示 2026-12-21）。目的は、v0.18.1 以降の記録と再生の Metal 経路の
  高速化（融合逆伝播の dX 合流 #5311・次 step の dropout マスクの前倒し #5310）を公開版へ届けること。
  facade の公開 API の追加・破壊的変更はないため版は 0.18.2。変えたもの: ルート `Cargo.toml` の
  `workspace.version`、内部依存の `version = "=0.18.2"` 16 箇所、ルート `Cargo.lock`（workspace メンバー
  13 件の版だけ）、`scripts/bench/oss-gemm-compare/Cargo.lock`（path 依存のメンバー 5 件の版だけ）、テスト
  fixture の独立 crate の `Cargo.lock` 2 件、各 crate README の依存例。外部依存の版・checksum・source の
  変更はない。framework-compare のピン `=0.17.1` は変えていない（承認なし）。記録と再生は非公開・既定 OFF の
  まま含まれ、公開 API からは使えない。移行ノート `docs/migration/0.18.2.md` を新設した。publish と
  注釈付きタグ `v0.18.2` は未実施。（追補: 2026-12-21 に
  `release.yml` run 50755229654 で公開し、注釈付きタグ `v0.18.2` を `184fdf829` に付けた。上の「v0.18.2 公開完了」の項）

- 2026-12-19（v0.18.1 公開完了）: `release.yml`（`crate: all`・`version: 0.18.1`・`mode: publish`・
  `expected_sha` `fe9d9511b32e0b3768ec07913e115156f172eb04`〈#5279 のマージ〉。run 50471963929。事前の
  dry-run は run 50470263216〈成功〉）で公開対象 9 クレートの v0.18.1 の公開を完了した（9 クレートとも
  sparse index で `0.18.1`・`yanked=false` を確認済み）。認証は Trusted Publishing（`auth: oidc`）。注釈付きタグ
  `v0.18.1` は `fe9d9511b`（タグ object `fe333fc3b`）。§10 の追補に記録した。framework-compare のピン
  `=0.17.1` は変えていない。

- 2026-12-19（v0.18.1 パッチリリース・バンプ）: 公開対象 9 クレートを lockstep で
  0.18.0 → 0.18.1 に上げた（所有者の指示 2026-12-19）。目的は、v0.18.0 以降の Metal の性能改善
  （`Var::conv1d_relu_masked_max` と Embedding の逆伝播。#5155・#5156・#5158・#5159・#5162・#5164）を
  公開版へ届けること。facade の公開 API の追加・破壊的変更はないため版は 0.18.1。変えたもの: ルート
  `Cargo.toml` の `workspace.version`、内部依存の `version = "=0.18.1"` 16 箇所、ルート `Cargo.lock`
  （workspace メンバー 13 件の版だけ）、`scripts/bench/oss-gemm-compare/Cargo.lock`（path 依存の
  メンバー 5 件の版だけ）、テスト fixture の独立 crate の `Cargo.lock` 2 件、各 crate README の依存例。
  外部依存の版・checksum・source の変更はない。framework-compare のピン `=0.17.1` は変えていない
  （承認なし）。記録と再生（段 2a）は非公開・既定 OFF のまま含まれ、公開 API からは使えない。移行ノート
  `docs/migration/0.18.1.md` を新設した。publish と注釈付きタグ `v0.18.1` は未実施。（追補: 2026-12-19 に
  `release.yml` run 50471963929 で公開し、注釈付きタグ `v0.18.1` を `fe9d9511b` に付けた。上の「v0.18.1 公開完了」の項）

- 2026-12-12（v0.18.0 公開完了）: `release.yml`（`crate: all`・`version: 0.18.0`・`mode: publish`・
  `expected_sha` `be9a4ffd6b1ca3f875e51f923e3252d2b7b3e572`〈#5143 のマージ〉。run 48978216162。事前の
  dry-run は run 48976682321〈成功〉）で公開対象 9 クレートの v0.18.0 の公開を完了した（9 クレートとも
  sparse index で `0.18.0`・`yanked=false` を確認済み）。認証は Trusted Publishing（`auth: oidc`）。注釈付きタグ
  `v0.18.0` は `be9a4ffd6`（タグ object `49c150c9b`）。§10 の追補に記録した。framework-compare のピン
  `=0.17.1` は変えていない。

- 2026-12-11（v0.17.3 公開完了）: `release.yml`（`crate: all`・`version: 0.17.3`・`mode: publish`・
  `expected_sha` `b2b4d631b567f034561d4005bd5ab1f5bdc4dca5`〈#5048 のマージ〉。run 48587379980。事前の
  dry-run は run 48586444941〈成功〉）で公開対象 9 クレートの v0.17.3 の公開を完了した（9 クレートとも
  sparse index で `0.17.3`・`yanked=false` を確認済み）。認証は Trusted Publishing（`auth: oidc`）。
  `fandhe-ai-hf-hub = "=0.17.3"` だけを依存に持つ空の crate で `cargo generate-lockfile` が成功し、
  `serde 1.0.230` に解決されることを確認した。注釈付きタグ `v0.17.3` は `b2b4d631b`（タグ object
  `3c6b5b8bf`）。§10 の追補に記録した。framework-compare のピン `=0.17.1` は変えていない。

- 2026-12-09（v0.17.2 公開完了）: `release.yml`（`crate: all`・`version: 0.17.2`・`mode: publish`・
  `expected_sha` `3fb515cf66e4a4c9145d9fb938adca4d63c2a070`〈#5027 のマージ〉。run 48304295657。事前の
  dry-run は run 48302983742〈成功〉）で公開対象 9 クレートの v0.17.2 の公開を完了した（9 クレートとも
  sparse index で `"vers":"0.17.2"` を確認済み）。認証は Trusted Publishing（`auth: oidc`）。注釈付きタグ
  `v0.17.2` は `3fb515cf6`（タグ object `44b65769f`）。§10 の追補に記録した。framework-compare のピン
  `=0.17.1` は所有者判断で変えていない。

- 2026-12-07（v0.17.1 公開完了）: `release.yml`（`crate: all`・`version: 0.17.1`・`mode: publish`・
  `expected_sha` `4b171afc37bd7572a2984fc8e565209c701013a4`〈#4948 のマージ〉。run 47812904910。事前の
  dry-run は run 47812161796〈成功〉）で公開対象 9 クレートの v0.17.1 の公開を完了した（9 クレートとも
  sparse index で `"vers":"0.17.1"` を確認済み。`fandhe-ai-hf-hub 0.17.1` の依存は `serde_json`
  `=1.0.157`）。認証は Trusted Publishing（`auth: oidc`）。注釈付きタグ `v0.17.1` は `4b171afc3`
  （タグ object `8676a2286`）。§10 の追補に記録した。framework-compare のピン `=0.15.0` は変えていない
  （更新は別 PR で扱う）。

- 2026-12-07（v0.17.0 公開完了・v0.16.0 のタグの後付け）: `release.yml`（`crate: all`・`mode: publish`・
  `expected_sha` `cd517903c9beedf2a5bd15bb5befea4391a3ed65`〈#4941 のマージ〉。run 47785496052。事前の
  dry-run は run 47782960815〈成功〉）で公開対象 9 クレートの v0.17.0 の公開を完了した（9 クレートとも
  sparse index で `"vers":"0.17.0"` を確認済み）。認証は Trusted Publishing（`auth: oidc`）で、この経路での
  初めての実公開。注釈付きタグ `v0.17.0` は `cd517903c`（タグ object `1b27d1a51`）。あわせて、2026-12-01 に
  公開済みでタグが未付与だった v0.16.0 に注釈付きタグ `v0.16.0` を `bf0cf3dcf`（タグ object `e4ee220d9`）へ
  後付けした（公開済み `.crate` の `.cargo_vcs_info.json` の `sha1` で確認）。§10 の追補に記録した。
  framework-compare のピン `=0.15.0` は変えていない（更新は別 PR で扱う）。

- 2026-12-07（Fandhe-AI/actions#421）: `release.yml` の認証を `auth: token`（org secret
  `CARGO_REGISTRY_TOKEN`）から crates.io の Trusted Publishing（`auth: oidc`）へ切り替えた。
  `release` ジョブの permissions を `contents: read` と `id-token: write` にし、`secrets:` の受け渡しを
  外した。公開 9 クレートの登録は所有者が Fandhe-AI/actions#420 で済ませた。新規クレートの初回公開の
  手順（9.6 節）を足し、9 節冒頭・9.1・9.4・12.2・12.3 を合わせた。それより前の節・追補・本節の過去の
  項目にある `CARGO_REGISTRY_TOKEN` は当時の記録として残す。

- 2026-12-06（Fandhe-AI/actions#413）: 公開ワークフローを Fandhe-AI/actions の再利用ワークフロー
  `crates-release.yml`（当時は 40 桁 SHA 固定。2026-12-11 に `@latest` へ変更）の呼び出しに移し、`release-all.yml` を `release.yml` の
  `crate: all` に統合した。§9 を `expected_sha` を渡す手順に書き直し、§11 の手順 3・§12・§15.7 を
  合わせた。認証は従来どおり `CARGO_REGISTRY_TOKEN`（org secret）。それより前の節・追補・
  本節の過去の項目にある `release-all.yml`・`RELEASE_CRATES` は当時の記録として残す。

- 2026-12-06（#4864）: §4 のバンプ手順に手順 4（テスト fixture の独立 crate の
  `Cargo.lock` の再生成）を足し、§11 の手順 1 から参照した。0.3.0 から 0.16.0 までの
  バンプでこの 2 つの lock が追随しておらず、#4858 で揃えた。再発は CI の
  deps-forbidden ジョブ（`scripts/check-fixture-locks.sh`）で検知する。

- 2026-11-14（v0.15.0 公開完了。#4175）: `release-all.yml`（`mode: publish`・`version: 0.15.0`
  run 43598095320。事前 dry-run-only run 43591985948〈main `97182300d`〉。公開 ref は main
  `22a475e2df0cfcbf5854d827a79ddc1e7df4a4b9`＝#4303 のマージ）で公開対象 9 クレートの v0.15.0 の
  公開を完了した（9 クレートとも sparse index で 0.15.0・yanked=false を確認済み）。注釈付きタグ
  `v0.15.0` は `22a475e2d`（タグ object `d8b3536e8`）。§10・§14.4・§15.7 の追補に記録した。
  framework-compare のピン `=0.14.0` は変えていない（更新は #4176）。

- 2026-11-14（v0.15.0 ピン更新。#4176）: 所有者の承認（2026-11-14・チャットでの明示指示。
  原文「ok」。#4176）により framework-compare の承認ピンを `fandhe-ai =0.14.0` → `=0.15.0` へ
  更新した（`Cargo.lock` は自社 8 クレートの版・checksum のみ。外部依存の増減なし。`deny.toml` の
  allow は変更なし）。§10 に追補を記録した。

- 2026-11-05（v0.14.0 公開完了。#3872）: `release-all.yml`（`mode: publish`・`version: 0.14.0`
  run 42034541697。事前 dry-run-only run 42003820472〈main `c5c39c112`〉。main
  `b6ae8170168c768c1fca152dae4173975b0a53d1`＝#4061 のマージ）で公開対象 9 クレートの
  v0.14.0 の公開を完了した（9 クレートとも sparse index で 0.14.0・yanked=false を確認済み）。
  `fandhe-ai-hf-hub`・`fandhe-ai-backend-rocm` は本版が初回公開で、crates.io 公開済みは 9 クレートに
  なった。注釈付きタグ `v0.14.0` は `b6ae81701`。backend-rocm は §15.7 の条件（#3159・#3867 の
  ROCm 実機 parity pass）を満たさないまま、所有者の判断による例外として公開した。§10 の追補と
  §14.4・§15.7 の追補に記録した。framework-compare のピン `=0.13.0` は変えていない（更新は #3873）。

- 2026-11-05（v0.14.0 リリースサイクル・バンプ。#3871）: 公開対象 9 クレートを lockstep で
  0.13.0 → 0.14.0 に上げた。変えたもの: ルート `Cargo.toml` の `workspace.version`、
  内部依存の `version = "=0.14.0"` 16 箇所（0.13.0 のバンプでは 12 箇所。backend-rocm 2・
  facade の rocm 1・hf-hub 1 が増えた）、ルート `Cargo.lock`（workspace メンバー 13 件の版だけ）、
  `scripts/bench/oss-gemm-compare/Cargo.lock`（path 依存のメンバー 5 件の版だけ）。外部依存の
  版・checksum・source の変更はない。framework-compare のピン `=0.13.0` は変えていない
  （更新は #3873）。移行ノート `docs/migration/0.14.0.md` を確定した。publish と注釈付きタグ
  `v0.14.0` は未実施（#3872。backend-rocm は §15.7 の条件〈#3159・#3867 の ROCm 実機 parity〉が
  未充足のまま）。ローカルの多パッケージ dry-run: `cargo publish --dry-run --locked`（§8.1 と同じ形・9 クレート同時・worktree 内 target）で 9 件すべてが Packaging → Verifying → `aborting upload due to dry run` に到達（exit 0）。workflow の `mode: dry-run-only` はマージ後に実行する（未実施）。

- 2026-11-14（v0.15.0 リリースサイクル・バンプ。#4174）: 公開対象 9 クレートを lockstep で
  0.14.0 → 0.15.0 に上げた。変えたもの: ルート `Cargo.toml` の `workspace.version`、
  内部依存の `version = "=0.15.0"` 16 箇所、ルート `Cargo.lock`（workspace メンバー 13 件の版だけ）、
  `scripts/bench/oss-gemm-compare/Cargo.lock`（path 依存のメンバー 5 件の版だけ）。外部依存の
  版・checksum・source の変更はない。framework-compare のピン `=0.14.0` は変えていない
  （更新は #4176）。移行ノート `docs/migration/0.15.0.md` を新設した。publish と注釈付きタグ
  `v0.15.0` は未実施（#4175）。workflow の `mode: dry-run-only`（`version=0.15.0`）はマージ後に main で起動する（未実施）。

- 2026-12-01（v0.16.0 リリースサイクル・バンプ）: 公開対象 9 クレートを lockstep で
  0.15.0 → 0.16.0 に上げた。変えたもの: ルート `Cargo.toml` の
  `workspace.version`、内部依存の `version = "=0.16.0"` 16 箇所、ルート `Cargo.lock`
  （workspace メンバー 13 件の版だけ）、`scripts/bench/oss-gemm-compare/Cargo.lock`（path 依存の
  メンバー 5 件の版だけ）。外部依存の版・checksum・source の変更はない。framework-compare のピン
  `=0.15.0` は変えていない（ピン更新は別の所有者承認）。移行ノート `docs/migration/0.16.0.md` を
  確定した。2026-12-01 に旧 `crates.io release (all crates)` ワークフローの run 46588440699
  （head `bf0cf3dcf`）で 9 クレートとも crates.io に公開済み。注釈付きタグ `v0.16.0` は未付与で
  後追いの予定。（追補: 2026-12-07 に注釈付きタグ `v0.16.0` を `bf0cf3dcf` へ
  後付けした。上の「v0.17.0 公開完了・v0.16.0 のタグの後付け」の項）

- 2026-12-07（v0.17.0 リリースサイクル・バンプ）: 公開対象 9 クレートを lockstep で
  0.16.0 → 0.17.0 に上げた。変えたもの: ルート `Cargo.toml` の `workspace.version`、
  内部依存の `version = "=0.17.0"` 16 箇所、ルート `Cargo.lock`（workspace メンバー 13 件の版だけ）、
  `scripts/bench/oss-gemm-compare/Cargo.lock`（path 依存のメンバー 5 件の版だけ）、テスト fixture
  の独立 crate の `Cargo.lock` 2 件（`scripts/check-fixture-locks.sh` で検査）、各 crate README の依存例。
  外部依存の版・checksum・source の変更はない。framework-compare のピン `=0.15.0` は変えていない
  （ピン更新は別の所有者承認）。移行ノート `docs/migration/0.17.0.md` を新設した。
  publish と注釈付きタグ `v0.17.0` は未実施。（追補: 2026-12-07 に `release.yml` run 47785496052 で
  公開し、注釈付きタグ `v0.17.0` を `cd517903c` に付けた。上の「v0.17.0 公開完了・v0.16.0 のタグの後付け」の項）

- 2026-12-07（v0.17.1 パッチリリース・バンプ）: 公開対象 9 クレートを lockstep で
  0.17.0 → 0.17.1 に上げた。目的は `serde_json` の修正版（`=1.0.157`。RUSTSEC-2026-0649・
  RUSTSEC-2026-0650。#4945 で main に取り込み済み）を公開版へ届けること（所有者承認 2026-12-07）。
  あわせて、Metal の bias 融合バッチ GEMM の実機テストと doc の追記（#4947。イシュー #4942）を含める
  （同日の所有者の指示。テストと doc だけで本番の挙動は変えない）。
  公開済み 0.17.0 では `fandhe-ai-hf-hub` が `serde_json =1.0.151` を通常依存に持ち、利用者が
  脆弱な版に固定される（facade・autodiff・onnx-interop は dev 依存のみ）。変えたもの: ルート
  `Cargo.toml` の `workspace.version`、内部依存の `version = "=0.17.1"` 16 箇所、ルート `Cargo.lock`
  （workspace メンバー 13 件の版だけ）、`scripts/bench/oss-gemm-compare/Cargo.lock`（path 依存の
  メンバー 5 件の版だけ）、テスト fixture の独立 crate の `Cargo.lock` 2 件、各 crate README の依存例。
  本バンプでの外部依存の版・checksum・source の変更はない（`serde_json` は #4945 で更新済み）。
  framework-compare のピン `=0.15.0` は変えていない。移行ノート `docs/migration/0.17.1.md` を新設した。
  publish と注釈付きタグ `v0.17.1` は未実施。（追補: 2026-12-07 に `release.yml` run 47812904910 で
  公開し、注釈付きタグ `v0.17.1` を `4b171afc3` に付けた。上の「v0.17.1 公開完了」の項）

- 2026-12-09（v0.17.2 パッチリリース・バンプ）: 公開対象 9 クレートを lockstep で
  0.17.1 → 0.17.2 に上げた。目的は v0.17.1 以降の性能改善（C3 学習経路。#4975・#4977〜#4980・
  #5014〜#5018）と relu の融合修正（#5025）を公開版へ届けること（所有者の指示 2026-12-09
  「release してください」。版は 0.17.2 を所有者が選択）。facade の公開 API
  （`crates/facade/src`）は 0.17.1 から変更がない。変えたもの: ルート `Cargo.toml` の
  `workspace.version`、内部依存の `version = "=0.17.2"` 16 箇所、ルート `Cargo.lock`
  （workspace メンバー 13 件の版だけ）、`scripts/bench/oss-gemm-compare/Cargo.lock`（path 依存の
  メンバー 5 件の版だけ）、テスト fixture の独立 crate の `Cargo.lock` 2 件、各 crate README の依存例。
  本バンプでの外部依存の版・checksum・source の変更はない。framework-compare のピン
  `=0.17.1`（0.17.1 公開後に #4950 で `=0.15.0` から更新）は所有者判断で今回は上げていない。移行ノート `docs/migration/0.17.2.md` を新設した。
  publish と注釈付きタグ `v0.17.2` は未実施。（追補: 2026-12-09 に `release.yml` run 48304295657 で
  公開し、注釈付きタグ `v0.17.2` を `3fb515cf6` に付けた。上の「v0.17.2 公開完了」の項）

- 2026-12-11（v0.17.3 パッチリリース・バンプ）: 公開対象 9 クレートを lockstep で
  0.17.2 → 0.17.3 に上げた。目的は、crates.io で yank された `serde 1.0.229` に代えて完全固定を
  `=1.0.230` へ上げた修正（#5037）を公開版へ届けること。公開済み `fandhe-ai-hf-hub 0.17.2` は
  `serde =1.0.229` を通常依存に持ち、`Cargo.lock` に 1.0.229 が無い環境では依存を解決できない
  （autodiff・onnx-interop は dev 依存のみ）。facade の公開 API（`crates/facade/src`）は 0.17.2 から
  変更がない。変えたもの: ルート `Cargo.toml` の `workspace.version`、内部依存の
  `version = "=0.17.3"` 16 箇所、ルート `Cargo.lock`（workspace メンバー 13 件の版だけ）、
  `scripts/bench/oss-gemm-compare/Cargo.lock`（path 依存のメンバー 5 件の版だけ）、テスト fixture の
  独立 crate の `Cargo.lock` 2 件、各 crate README の依存例。本バンプでの外部依存の版・checksum・
  source の変更はない（`serde` は #5037 で更新済み）。framework-compare のピン `=0.17.1` は変えていない。
  移行ノート `docs/migration/0.17.3.md` を新設した。publish と注釈付きタグ `v0.17.3` は未実施。（追補: 2026-12-11 に
  `release.yml` run 48587379980 で公開し、注釈付きタグ `v0.17.3` を `b2b4d631b` に付けた。上の「v0.17.3 公開完了」の項）

- 2026-12-12（v0.18.0 マイナーリリース・バンプ）: 公開対象 9 クレートを lockstep で
  0.17.3 → 0.18.0 に上げた（所有者承認 2026-12-12）。目的は、公開メソッド
  `Var::conv1d_relu_masked_max`（#5134）と、v0.17.3 以降の Metal・CPU の性能改善を公開版へ届けること。
  公開メソッドを 1 つ足すため版は 0.18.0。facade の公開面の破壊的変更はない。変えたもの: ルート
  `Cargo.toml` の `workspace.version`、内部依存の `version = "=0.18.0"` 16 箇所、ルート `Cargo.lock`
  （workspace メンバー 13 件の版だけ）、`scripts/bench/oss-gemm-compare/Cargo.lock`（path 依存の
  メンバー 5 件の版だけ）、テスト fixture の独立 crate の `Cargo.lock` 2 件、各 crate README の依存例。
  外部依存の版・checksum・source の変更はない。framework-compare のピン `=0.17.1` は変えていない
  （承認なし）。段 2a（#5060・#5061・#5056・#5044）と #3159 は含めない。移行ノート
  `docs/migration/0.18.0.md` を新設した。publish と注釈付きタグ `v0.18.0` は未実施。（追補: 2026-12-12 に
  `release.yml` run 48978216162 で公開し、注釈付きタグ `v0.18.0` を `be9a4ffd6` に付けた。上の「v0.18.0 公開完了」の項）

- 2026-11-04（#3852）: facade が backend-rocm を通常依存に持つようにしたことを §15.8 に記録した。単体 dry-run の注意と Phase 11 への申し送りを含む。

- 2026-11-01（#3775）: CLAUDE.md・README・`site/`・`Cargo.toml` コメント・`.claude/agents` の
  公開クレート表記を、公開済み 7・公開対象 9 に合わせた。`.claude/rules/ci.md` の
  「公開 7 クレート」は所有者確認待ちで未変更。
- 2026-11-01（#3773）: `fandhe-ai-hf-hub` の公開準備（`publish = true`・メタデータ・
  `RELEASE_CRATES`／release.yml への追加）と検証を §14 に記録した。実公開は未実施。

- 2026-11-01（8 クレート目 backend-rocm の公開準備。#3774）: §15 を追加した。公開準備のみで、publish・版の 0.14.0 へのバンプは未実施。

- 2026-11-05（v0.14.0 ピン更新。#3873）: 所有者の承認（2026-11-05・チャットでの明示指示。
  記録コメント: <https://github.com/Fandhe-AI/fandhe-ai/issues/3873#issuecomment-6659367020>）により
  framework-compare の承認ピンを `fandhe-ai =0.13.0` → `=0.14.0` へ更新した（`Cargo.lock` は
  自社 7 クレートの版・checksum と自社 `fandhe-ai-backend-rocm` の新規 1 件のみ。外部依存の
  増減なし。`deny.toml` の allow は変更なし）。§10 に追補を記録した。
- 2026-10-31（v0.13.0 公開完了）: `release-all.yml`（`mode: publish` run 41168270894。
  事前 dry-run〈verify〉run 41168022860。main `db2b385fb`）で公開 7 クレートの v0.13.0
  公開を完了した（7 クレート sparse index 反映確認済み）。注釈付きタグ `v0.13.0` は
  `db2b385fb`。§10 に追補を記録した。
- 2026-10-31（v0.13.0 ピン更新）: 所有者の承認（2026-10-31 の所有者発言〈チャットでの
  明示指示。issue コメントの URL はない〉）により framework-compare の承認ピンを
  `fandhe-ai =0.12.0` → `=0.13.0` へ更新した（`Cargo.lock` は自社 7 クレートの版・
  checksum のみ変更。外部依存の増減なし。`deny.toml` の allow は変更なし）。§10 に追補を
  記録した。
- 2026-10-31（v0.13.0 リリースサイクル・バンプ）: 公開 7 クレートを lockstep で
  0.12.0 → 0.13.0 へ上げた（`workspace.version`・内部依存 12 箇所・ルート
  `Cargo.lock`・`scripts/bench/oss-gemm-compare/Cargo.lock`）。所有者の明示指示
  （2026-10-31「0.13.0 で公開してください。framework-compare のピン =0.13.0 も承認します。」）
  による。公開クレート集合は 7 のまま。framework-compare の承認ピンは本バンプでは変えず、
  公開後に別 PR で `=0.13.0` へ上げる。公開日・タグ `v0.13.0` は公開完了後に記録する。
- 2026-10-27（0.12.0 の対戦成績・対応表の生成器とテンプレート。イシュー #3274）:
  `docs/perf/logs/framework-compare-0.12.0-remeasure/scoreboard/` に生成器とテンプレートを追加し、
  対応表の fandhe-ai 列をタグ `v0.12.0` 基準で確定した（`crates/` の差は版数文字列のみ。
  `docs/perf/framework-compare-feature-matrix-0.12.0.md` §8）。0.12.0 の計測が未了のため、
  スコアボードの生成と公開は未実施。
- 2026-10-27（0.12.0 対応表の所有者判断の反映。イシュー #3274）:
  所有者コメント `#issuecomment-6435074095` に基づき、対応表の件数と行判定を確定した
  （相互運用は「部分的」・A3-e・A3-f・C4・C8 は対象外へ・9 行すべてが「部分的」。
  `docs/perf/framework-compare-feature-matrix-0.12.0.md` §8.5）。公開先は 0.12.0 用の新規 Artifact
  （0.11.0 版は上書きせず GitHub Pages にも載せない）。HTML は #3273 の実測待ちで未生成。
- 2026-10-27（v0.12.0 公開完了）: `release-all.yml`（`mode: publish` run 40392236921。
  main `e23417cb4`）で公開 7 クレートの v0.12.0 公開を完了した（crates.io で 7 クレート
  反映確認済み）。注釈付きタグ `v0.12.0` は `e23417cb4`。§10 に追補を記録した。
- 2026-10-27（v0.12.0 ピン更新）: 所有者の承認（#3271 issuecomment-6426224103）により
  framework-compare の承認ピンを `fandhe-ai =0.11.0` → `=0.12.0` へ更新した
  （`Cargo.lock` は自社 7 クレートに加え外部 crate 20 件を追加。`deny.toml` に
  `CDLA-Permissive-2.0` を追加）。§10 に追補を記録した。
- 2026-10-27（v0.12.0 リリースサイクル・バンプ）: 公開 7 クレートを lockstep で
  0.11.0 → 0.12.0 へ上げた（`workspace.version`・内部依存 12 箇所・ルート
  `Cargo.lock`・`scripts/bench/oss-gemm-compare/Cargo.lock` の 5 行。イシュー #3270）。
  #3245 は案 2 で決着済みのため `backward_device_param_store`／`Gradients` の契約変更は
  含まない。公開クレート集合は 7 のまま（`hf-hub` の公開は
  `docs/hf-hub-integration-design.md` §9.3 の 2 段目が未承認）。framework-compare の
  承認ピン（`fandhe-ai =0.11.0`）は本バンプでは変えない（#3271）。公開日・タグ
  `v0.12.0` は公開完了後に記録する。
- 2026-10-09（v0.11.0 公開完了）: `.github/workflows/release-all.yml`（`mode: publish`
  run 37933003465。事前 dry-run〈verify〉run 37925912879）で公開 7 クレートの v0.11.0
  公開を完了した（7 クレート sparse index 反映確認済み）。タグ `v0.11.0` は
  コミット `6b14fdb4` へ注釈付きで付与し push 済み。公開日はこの時点で記録した。
  framework-compare の承認ピン（`fandhe-ai =0.10.0`）は未更新で、ユーザー承認待ち
  （§10 追補 2026-10-09 を参照）。
- 2026-10-10（v0.11.0 ピン更新）: 所有者の明示指示（2026-10-10「ok」）により、
  framework-compare の承認ピンを `fandhe-ai =0.10.0` → `=0.11.0` へ更新した
  （`Cargo.lock` は自社 7 クレートの版・checksum のみ変更。外部依存の増減なし）。
  §10 に追補を記録した。
- 2026-10-09（v0.11.0 リリースサイクル）: 公開 7 クレートの `workspace.version` を
  0.10.0 → 0.11.0 へ lockstep バンプした（0.10.0 公開〈2026-10-03〉以降の 213
  コミット。#2499 ツリー〈対応表「部分的」の引き上げ〉: Phase 1〜4 の facade 公開と
  新規実装・Phase 7〜9〈関数型 AD〈vjp・hvp・vmap・jvp・jacfwd〉・
  speculative decoding〈greedy〉・連続バッチング第 1 段階・テキスト変換
  `fandhe_ai::text`〉。§11 手順 1）。内部依存 `version = "=0.11.0"`（6 クレート・
  12 箇所）・ルート `Cargo.lock`（`cargo update -w --offline`）・
  `scripts/bench/oss-gemm-compare/Cargo.lock`（`fandhe-ai-*` 4 クレート・
  `bench-harness` のみ狙い撃ち）を更新した。公開日は公開完了後に記録する。
  framework-compare の承認ピン（`fandhe-ai =0.10.0`）は本バンプでは更新せず、
  公開完了後にユーザー承認を得て別途更新する。
- 2026-10-03（v0.10.0 ピン更新）: `.github/workflows/release-all.yml`（run
  37112020053）で v0.10.0 の crates.io 公開が完了した（7 クレート反映確認済み。
  `fandhe-ai-onnx-interop` は初回公開＝13 節の公開準備の実 publish 完了）ことを
  受け、framework-compare の承認ピン（`.claude/rules/deps-policy.md` 第 9
  区分）を `fandhe-ai =0.9.0` → `=0.10.0` へ更新した（ユーザー指示「最新の
  crate を release し、html の値を測り直して」〈2026-10-03〉に基づく公開・
  ピン更新承認）。リリースタグ `v0.10.0` はコミット `e8d91bc6` として付与済み。
  `git diff v0.10.0..HEAD -- crates/` は空。§10 に追補を記録した。
- 2026-10-03（v0.10.0 リリースサイクル）: 公開 7 クレートの `workspace.version` を
  0.9.0 → 0.10.0 へ lockstep バンプした（0.9.0 公開〈2026-09-17〉以降の 274
  コミット。#2058 ツリーの対応表穴埋め・Windows ビルド対応〈#2481 ツリー〉・
  各バックエンドの opt-in 性能改善候補と A/B 基盤。目的は framework-compare の
  対戦成績を `fandhe-ai =0.10.0` で再計測すること。ユーザー指示「最新の crate を
  release し、html の値を測り直して」〈2026-10-03〉。§11 手順 1）。内部依存
  `version = "=0.10.0"`（6 クレート・12 箇所。#2017・#2036 で facade →
  onnx-interop・onnx-interop → autodiff が加わり 0.9.0 時の 9 箇所から増えた）・
  ルート `Cargo.lock`（`cargo update -w --offline`）・
  `scripts/bench/oss-gemm-compare/Cargo.lock`（`fandhe-ai-*` 4 クレート・
  `bench-harness` のみ狙い撃ち）を更新した。`fandhe-ai-onnx-interop` は本版が
  初回公開となる（13 節）。framework-compare の承認ピン更新（`=0.9.0` →
  `=0.10.0`）は公開完了後に §10 追補へ記録する。
- 2026-09-18（#2036）: `fandhe-ai-onnx-interop` の `[dependencies]` へ
  `fandhe-ai-autodiff`（`version = "=0.9.0"` 併記）を追加し、
  `onnx::export_nn`（`nn::Module` 層列 -> `ExportNode`／`Graph`。facade
  未接続）を実装した。13.5 節に依存グラフの更新を記録した（`env.
  RELEASE_CRATES` の公開順序自体への影響なし）。
- 2026-09-17（#2017）: `fandhe-ai`（facade）の `[dependencies]` へ
  `fandhe-ai-onnx-interop`（`version = "=0.9.0"` 併記）を追加し、ONNX
  import（`fandhe_ai::interop::onnx::{OnnxModel, OnnxValue, OnnxError}`）
  を facade 公開した。13.4 節に依存グラフの更新を記録した（`env.
  RELEASE_CRATES` の公開順序自体への影響なし）。
- 2026-09-17（#1963）: `onnx-interop` を `fandhe-ai-onnx-interop` として
  7 クレート目の公開対象へ追加する公開準備を実施した（実 publish は未実施。
  次回リリースサイクルでユーザーが実行）。13 節として rename・依存グラフ
  上の位置づけ（1・2・4・6 節の 6 クレート時点の記述との差分）・公開前検証
  実測を記録した（1〜9 節本文は当時の 6 クレート記述のまま不変。7 クレート
  構成での差分は 13 節を正とする）。`.github/workflows/release-all.yml` の
  `env.RELEASE_CRATES`・`release.yml` の `crate` choice 入力にも追加した。
- 2026-09-17（v0.9.0 リリースサイクル）: 公開 6 クレートの `workspace.version` を
  0.8.0 → 0.9.0 へ lockstep バンプした（0.8.0 公開〈2026-09-09〉以降の 203
  コミット——#1570 ツリー〈spec REQ-9 Tier 1／2 の機能網羅〉・同期境界最適化
  〈#1555／#1559／#1563／#1566／#1580／#1688／#1689〉・VJP 転置入口〈#1213／
  #1214／#1215〉・reduction カーネル是正〈#1893／#1894〉——の公開前提。ユーザー
  指示「v0.9.0 を出してから、再計測してください」〈2026-09-17〉。§11 手順 1）。
  内部依存 `version = "=0.9.0"`（9 箇所）・ルート `Cargo.lock`（`cargo update -w
  --offline`）・`scripts/bench/oss-gemm-compare/Cargo.lock`（`fandhe-ai-*` 4
  クレート・`bench-harness` のみ狙い撃ち更新）を同時に更新した。`release-all.yml`
  の `mode: dry-run-only` → `publish`・environment 承認・タグ付与・framework-compare
  の承認ピン更新（`=0.8.0` → `=0.9.0`）は公開完了後に §10 追補へ記録する。
- 2026-09-17（v0.9.0 ピン更新）: `.github/workflows/release-all.yml`（run
  35136585936）で v0.9.0 の crates.io 公開が完了した（`verify` →
  environment `crates-io-release` 承認 → `publish` の順に success・6
  クレート crates.io 反映確認済み）ことを受け、framework-compare の承認
  ピン（`.claude/rules/deps-policy.md` 第 9 区分）を `fandhe-ai =0.8.0`
  → `=0.9.0` へ更新した（ユーザー指示「v0.9.0 を出してから、再計測して
  ください」〈2026-09-17〉に基づく公開・ピン更新承認）。リリースタグ
  `v0.9.0` はコミット `88c79317` として付与済み。`git diff v0.9.0..HEAD
  -- crates/` は空（facade 差分なし）。§10 に追補を記録した。
- 2026-09-10（#1487）: `.github/workflows/release-all.yml`（run 34417008617）
  で v0.8.0 の crates.io 公開が完了した（#1486 コメントに記録）ことを受け、
  framework-compare の承認ピン（`.claude/rules/deps-policy.md` 第 9 区分）を
  `fandhe-ai =0.7.0` → `=0.8.0` へ更新し（ユーザー承認: #1486 完了報告
  〈v0.8.0 公開のユーザー承認 2026-09-10〉・イシュー #1487 の承認節）、
  旧 `bench_fandhe_pin_guard.sh`（借用ビュー readout API のピン未収録
  ガード。#1438 で導入）を撤去した。§10 に追補を記録した。
- 2026-09-10（#1486・親 Phase #1473・ルート #1468）: 公開 6 クレートの
  `workspace.version` を 0.7.0 → 0.8.0 へ lockstep バンプした（#1269 完了後の
  引き継ぎ改善〈PR #1451 CPU GEMM 2D 動的分配の本番結線・PR #1450/#1452 借用
  ビュー readout の既定経路化・PR #1494 CUDA ホストステージング Pinned 既定化・
  PR #1496/#1500 Metal split-K 本番結線・PR #1492 resident GradStaging 読み出し
  API・PR #1502 CPU 出力並列ゼロ埋めの本番既定確定〉の公開前提。§11 手順 1）。内部依存
  `version = "=0.8.0"`（9 箇所）・ルート `Cargo.lock`（`cargo update -w --offline`）・
  `scripts/bench/oss-gemm-compare/Cargo.lock`（`fandhe-ai-*` 4 クレート・
  `bench-harness` のみ狙い撃ち更新）を同時に更新した。`release-all.yml` は
  `mode: dry-run-only` までを実行する（run ID はイシュー #1486 コメントに記録）。
  **v0.8.0 の crates.io 公開（`mode: publish`・environment 承認）はユーザーの
  明示指示待ちで未実施**であり、公開後に §10 追補・framework-compare の承認ピン
  更新（`fandhe-ai =0.7.0` → `=0.8.0`。イシュー #1487）・リリースタグ付与を別途
  行う。
- 2026-09-06（v0.7.0 リリースサイクル）: `release-all.yml` で公開 6 クレートの
  v0.7.0 を crates.io へ公開完了（run ID は §10 追補を参照）。§10 追補に記録した。
  framework-compare の承認ピンをイシュー #1185（ブロッカーとして名指し）に
  対するユーザー指示「#1185 公開してください」（2026-09-06）に基づき
  `fandhe-ai =0.6.0` → `=0.7.0` へ更新した（`.claude/rules/deps-policy.md`
  第 9 区分・`docs/framework-compare-harness-decision.md`）。
- 2026-09-02（v0.6.0 リリースサイクル）: `release-all.yml`（run 33503500987）で
  公開 6 クレートの v0.6.0 を crates.io へ公開完了。リリースタグ `v0.6.0`
  （`8863b09`）を付与済み。§10 追補に記録した。framework-compare の承認ピンを
  v0.6.0 リリースサイクルの一環でユーザー承認を得て `fandhe-ai =0.5.0` →
  `=0.6.0` へ更新した（`.claude/rules/deps-policy.md` 第 9 区分・
  `docs/framework-compare-harness-decision.md`）。
- 2026-08-31（#1011 ツリー）: `release-all.yml`（run 33388884217）で公開 6
  クレートの v0.5.0 を crates.io へ公開完了。リリースタグ `v0.5.0`（`a5e465d`）
  を付与済み。§10 追補に記録した。framework-compare の承認ピンをイシュー
  #1011 のユーザー承認を得て `fandhe-ai =0.4.0` → `=0.5.0` へ更新した
  （`.claude/rules/deps-policy.md` 第 9 区分・`docs/framework-compare-harness-decision.md`）。
- 2026-08-29（#981）: `release-all.yml` を `dry-run-only` → `publish` の
  2 段でユーザー操作により dispatch し、公開 6 クレートの v0.4.0 を
  crates.io へ公開完了（dry-run run
  https://github.com/Fandhe-AI/fandhe-ai/actions/runs/33229751049・
  publish run
  https://github.com/Fandhe-AI/fandhe-ai/actions/runs/33230033581）。
  crates.io 6 クレート `0.4.0` 反映・docs.rs 6 クレート
  `doc_status: true` を実測確認し §10 追補に記録した。リリースタグ
  `v0.4.0` は未付与（記録用・§11 手順 4 はユーザー判断）。
- 2026-08-29（#980）: 公開 6 クレートの `workspace.version` を 0.3.0 → 0.4.0
  へ lockstep バンプした（`DeviceParamStore` によるデバイス常駐パラメータ
  更新 API〈#954〉・`fandhe_ai::optim`〈#961/#972〉・CUDA/Metal コンテキスト
  初期化キャッシュ〈#946/#948〉等、公開 API 追加を伴うため 0.x 系ルールで
  minor 桁を上げた）。内部依存 `version = "=0.3.0"`（4 節・9 箇所）を
  `"=0.4.0"` へ更新し、`cargo metadata --locked` の fail-closed 照合で
  漏れゼロを確認した。cargo 1.96.0 で 8.1 節の多パッケージ dry-run
  （`cargo publish --dry-run --locked -p fandhe-ai-tensor-core -p
  fandhe-ai-autodiff -p fandhe-ai-backend-cpu -p fandhe-ai-backend-cuda -p
  fandhe-ai-backend-metal -p fandhe-ai`）を再実測し、6 件すべてが
  Packaging → Verifying → `warning: aborting upload due to dry run` まで
  成功した。実公開（`release-all.yml` の dispatch）は対象外（後続 #981）。
- 2026-08-23（ユーザー指示・対応 issue なし）: 公開 6 クレートを 1 回の
  `workflow_dispatch` でまとめてリリースする `.github/workflows/release-all.yml`
  を新設し、release.yml（単一クレート・障害復旧用）との使い分け・6 パッケージ
  一括 `cargo publish` の根拠・前提条件・既知の制約を 12 節として追記した。
- 2026-08-23（#886）: CLAUDE.md・`.claude/rules/ci.md` への公開構成反映に
  あわせ、4 節（版数バンプ）・9 節（release ワークフロー運用）を通しの
  リリース手順としてまとめ、公開完了後のタグ付け手順（注釈付きタグ
  `vX.Y.Z`・記録用で CI トリガーではない）を 11 節として新規追記した。
- 2026-08-23（#885）: 初回公開実行を試行したが、前提条件ゲート（#880 未マージ・
  environment `crates-io-release` 未設定）が未充足であったため実公開
  （`mode: publish`）を実行せず保留し、実測結果を 10 節として記録した。
- 2026-08-23（#884）: release ワークフロー（`.github/workflows/release.yml`。
  workflow_dispatch + `CARGO_REGISTRY_TOKEN` 方式）による公開手順を新節（§9）
  として追記した。ワークフロー本体の設計・セキュリティ考慮は
  `.github/workflows/release.yml` 冒頭コメントを正とし、本節では運用手順の
  みを記録する。
- 2026-08-22（#881）: 本ドキュメント新規作成。PR #891（#880 系）で先行実施
  済みだった公開クレート間 `[dependencies]` の version 併記（codex-review
  P1 指摘対応）を正式方針として確定し、`[dev-dependencies]` については
  version を外す方針（strip 方式）を新たに確定した。
- 2026-08-22（#881・同日追補）: `[patch.crates-io]` 一時設定による
  `cargo package` 実測で strip 方針（2 節）を裏付け、内部依存 version
  箇所数の誤記（10 → 9）を修正し、`tensor-core` の `Cargo.toml` 実測
  （非公開クレートへの依存なし・依存連鎖の起点であること）を確認した。
- 2026-08-22（#881・PR #893 codex-review P1 対応）: 公開 6 クレートが
  ルート `[workspace.package]` の `publish = false` を `publish.workspace =
  true` 経由でそのまま継承しており、本ドキュメントが確定する公開順序
  どおりに `cargo publish` しても公開禁止で失敗する矛盾を修正した。公開
  6 クレートの `Cargo.toml` へ `publish = true` を明示する変更を反映し、
  7 節として本方針を追記した。
- 2026-08-22（#883）: `cargo publish --dry-run`／`cargo package` の実行検証・
  rustdoc 警告解消（`cargo doc --workspace --no-deps` の全 351 箇所解消。
  機械抽出できた 343 箇所＋モジュール doc 内の位置情報なし警告 8 箇所）・
  LICENSE ファイルの per-crate 同梱・docs.rs ビルド成立性確認の結果を
  8 節として追記した。backend-metal の `[package.metadata.docs.rs]` 追加は
  docs.rs のターゲットサポート未確証のため見送り、別途確認する
  out-of-scope 事項とした。ci.yml の macOS ターゲット分 rustdoc ゲート step
  は既存の「cargo build（macOS ターゲット）」step と同じ理由（guardrail の
  `[[bin]]` によるクロスリンク失敗の懸念）で `--workspace` にせず、cfg 分岐で
  警告集合が実際に変わる `fandhe-ai-backend-metal`・`fandhe-ai-backend-cpu`
  の 2 クレートに限定した。
