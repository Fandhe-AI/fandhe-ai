---
paths:
    - ".github/workflows/**"
    - "scripts/check-workflow-runner-policy.sh"
    - "scripts/check-workflow-runner-policy.py"
    - "scripts/check-fixture-locks.sh"
    - "rust-toolchain.toml"
---

# CI 規約

## runner（GitHub ホステッド既定。#457 Phase 1・イシュー #464 で public 区分へ反転）

- **CI ジョブは GitHub ホステッドランナー（`runs-on: ubuntu-latest` 等の標準スペック）を既定とする**。`runs-on: self-hosted`・larger runner（有料の大型ホステッドランナー）は使わない。本規約は組織 runner 方針（可視性で runner を決める: public は GitHub ホステッド／private は self-hosted）の **public 側**の適用であり、正は Fandhe-AI/actions の `docs/runner-policy.md`（本節では書き写さずドリフト防止）
- **CI 品質ゲート系ジョブにおける self-hosted の例外は次の 2 つだけ（いずれもユーザー承認済み。別枠で、互いの条件を広げない）**。
  - **例外 1: ai-review の review ジョブ（承認: codex は 2026-08-07、antigravity は 2026-12-05、local LLM は 2026-12-06）**: ai-review の reusable workflow（`ai-review-multi.yml`）の review ジョブ（provider: codex・antigravity・local LLM）。provider ごとの self-hosted の専用 runner（非 root・sudo なし・docker.sock なし・PAT なし・1 ランナー 1 provider。ラベルは provider 名、local LLM は `llm`）を使い、review ジョブの runner は呼び出し先が provider ごとに持つ（本リポの wrapper は指定しない）。適用条件・例外が及ばない範囲は Fandhe-AI/actions の `ai-review/docs/runner-exception.md` を正とし、本節では書き写さない。例外 1 が許すのは review ジョブだけで、provider ごとの専用 runner は `preflight`・`post_feedback`・`ai-review-gate` には使わない。
  - **例外 2: ai-review の gate / preflight / post_feedback と、軽量の job は light-public（`gha-light-public`）可（承認済み 2026-12-09〔ai-review の gate など〕・2026-12-10〔軽量の job〕）**: review ジョブの専用 runner とは**別枠の限定的な許可**で、org のセルフホストの軽量ランナー（public 用。ラベル `gha-light-public`）で動かしてよい。対象は次の 2 つ。(a) ai-review の `preflight`・PR コメント投稿ジョブ（`post_feedback`）・集約の判定 `ai-review-gate`（資格情報に触れず PR のコードを checkout・実行しないジョブ）。wrapper に書く値は `post-feedback-runner: gha-light-public`（preflight と post_feedback）と `gate-runner: gha-light-public`（gate）の 2 つだけ（指定は任意。ホステッドのままでもよい）。(b) 条件（Fandhe-AI/actions の `docs/runner-policy.md` §3）を満たす軽量の job の `runs-on: gha-light-public`（単独のラベル。`[self-hosted, gha-light-public]` の配列・式展開は不可）。どの job を移すかは job の中身を見て決め、ビルド・テスト・Docker・sudo・apt・`GITHUB_TOKEN` 以外の secrets・公開や release のような影響の大きい書き込みを伴う job は移さない。`runner`・`runner-label` など他の runner 宣言は従来どおり GitHub ホステッドだけ。適用条件は §3 を正とし、本節では書き写さない（詳細は「ai-review」節）。
- 実機（CUDA/Metal）依存ジョブは本節の例外規定と別枠であり、`docs/runner-policy.md` の例外整理に従い将来 self-hosted で追加しうる（詳細は「実機依存」節）
- runner 種別に依らず、ハングしたジョブが runner を無期限占有するのを防ぐため**全ジョブに `timeout-minutes` を必ず設定する**（reusable workflow 呼び出しジョブは共通側の各ジョブが timeout を持つため呼び出し側での設定は不要）
- **逆戻り防止の機械検査（イシュー #472）**: `self-hosted` の再導入を CI 常時実行で検知する `scripts/check-workflow-runner-policy.sh`（`ci.yml` の `runner-policy` ジョブ・`Makefile` の `runner-policy` ターゲットと共用する単一ソース。本体は追加依存なしの `scripts/check-workflow-runner-policy.py`）を設けている。`.github/workflows/` 配下の非コメント行で `runner-label` 等が許容形（標準 GitHub ホステッドランナーの安定ラベルの明示 allowlist。`-latest` ラベルとバージョン固定ラベルの固定集合で、正はスクリプト側の `ALLOWED_RUNNER_VALUES`。`self-hosted`・larger runner・arm 系／preview 系ラベルはすべて対象外）のいずれとも完全一致しなければ fail-closed で違反とする（除外リスト方式は取らない。allowlist への追加はレビューを経て行う）。例外 1（review ジョブの専用 runner）は本リポ側ファイルに runner 宣言が現れないため自然に検査対象外となる。例外 2 は検査側で明示的に許容する（値は単独の `gha-light-public` の完全一致だけ。許すのは `.github/workflows/` 配下の workflow の `runs-on` と、`.github/workflows/ai-review.yml` の `post-feedback-runner`・`gate-runner`。配列・式展開・前方一致の別ラベル、他のキー〈`runner`・`runner-label` 等〉、`ai-review.yml` 以外での `post-feedback-runner`・`gate-runner`、`.github/workflows/` 配下でないファイルでは `gha-light-public` も違反。`self-hosted` の禁止は変わらない。`gate-runner` も検査対象のキー）。仕様詳細は同スクリプト冒頭コメントを正とし本節では二重管理しない。実機ジョブを将来 self-hosted で追加する場合は許容形をスクリプト側で明示的に更新する

## ベースライン品質ゲート（rust-base-ci reusable workflow）

fmt / clippy / test / cargo-deny の 4 ジョブ実体は Fandhe-AI/actions の **rust-base-ci reusable workflow** へ集約済み（イシュー #325・PR #344。local-llm-server と同型だった重複ジョブ定義の解消）。`.github/workflows/ci.yml` の `rust-ci` ジョブが `uses:` で呼び出す。

- **Fandhe-AI/actions 配下（reusable workflow・composite action）の `uses:` 参照は可変タグ `@latest` を使う**（#723 で SHA 固定から移行。共通側の `move-latest-tag.yml` が main push ごとに付け替えるため、共通側の変更取り込みに利用側 PR は不要。`@main` は引き続き禁止）。`release.yml` が呼ぶ `crates-release.yml` も例外にしない（2026-12-06 に SHA 固定の例外を置いたが、2026-12-11 のオーナー決定で撤回した。「release.yml」節）。サードパーティ actions の SHA 固定（「ワークフロー設計」節）は不変。注意: `gh run rerun --job`（ジョブ単位の再実行）は元 run がトリガーされた時点で解決済みの reusable workflow 参照を再利用し `@latest` を再解決しないため、共通側の変更を検証するには新たな push／PR を発生させる（Fandhe-AI/actions#130・#134 の実測 `rust-base-ci/cache-before-after-2026-09-17.md`）
- **呼び出しジョブに `permissions: contents: read` を明示する**。reusable workflow は呼び出し側が付与した以上の権限を持てないため、共通側ジョブが必要とする最小権限を呼び出し側でも付与する
- **`runner-label: ubuntu-latest` を明示指定する**（共通側 reusable workflow の入力既定値は `self-hosted` のため、public 区分への反転を明示するオーバーライドとして必須。実 yml の切替は Phase 2 #465 で完了済み。PR #618 実測で rust-ci〈fmt / clippy / test / deny・rust-base-ci-complete〉が ubuntu-latest 上で全 green、共通側 rust-toolchain-setup もホステッドで機能することを確認済みのため共通側 Fandhe-AI/actions への追加対応は不要と判断した）。**`deny-checks: advisories bans licenses sources`**（共通側既定に bans を追加するため明示指定。イシュー #353。advisories / bans の設定と実測根拠は deny.toml の該当節コメントを正とする）と **`test-timeout-minutes: 20`**（共通側既定 30 より短縮。#1917。ハング時の runner 占有を 20 分で打ち切る目的。通常ケース中央値 7〜8 分・cache miss でも 7 分前後という実測に基づく。既定値と異なるため明示指定は継続する）も明示指定する。それ以外の入力（fmt / clippy / deny の timeout・`cache-key-prefix` 等）は共通側の既定値が本リポジトリの意図と同一である限り指定しない（既定値との二重管理を避ける）。**PR の差分検査として `skip-globs`・`always-run-globs`・`affected-mode: observe` を指定する**（組織の CI 方針 Fandhe-AI/actions#227。共通側既定は差分検査なし）。`skip-globs` は fmt / clippy / test が読まないパスだけ（ルート直下の `*.md`・LICENSE 本文・`docs/` 配下の Markdown・`.claude/**`。`.claude/hooks/**`・`.claude/settings*.json` は `always-run-globs` で常に全体実行）で、PR の変更がすべて一致したときだけ cargo の step を省く（ジョブは success・deny は省かない・PR 以外のイベントと判定不能は全体実行）。`affected-mode` は判定をログに出すだけの `observe` に留め、`cargo test` の範囲は変えない（依存グラフに現れない入力を共通側が判定できないため。根拠と対象パスは `ci.yml` の `rust-ci` ジョブのコメントを正とする）。**`cache: true` を明示指定する**（#622。共通側既定 `false` は self-hosted の永続 workspace 前提のため、ホステッド〈使い捨て VM〉向けのオーバーライドとして必須）。**`cache-save: ${{ github.ref == 'refs/heads/main' }}` も指定する**（Fandhe-AI/actions#165 で追加された入力。共通側既定 `true` のままだと PR が refs/pull スコープへ同内容の blob を重複保存するため、本リポ固有ジョブと同じく main の push のみ保存にする。`github-actions.md`「キャッシュ方針」）。キー構成・restore-keys は共通側実装（`fed9c07d` 実測: ジョブ別キー分離・`hashFiles('**/Cargo.lock')`・prefix 前方一致の restore-keys・保存タイミングは `actions/cache` 既定・ブランチスコープによる fork PR 汚染防止）を正とし本規約では二重管理しない。共通側は clippy／test ジョブの cache 有効時に `CARGO_INCREMENTAL=0`・保存前の workspace メンバー成果物 prune・キーへの版セグメント（`-clippy-v3-`／`-test-v3-`。`restore-keys` は `v3` → `v2` の順）を行う。非後退判定は利用側 `rust-ci / cargo test` ジョブ合計時間（復元＋コンパイル＋保存）の exact hit 同士で行う（基準 7m41s〈v1・n=11 中央値〉。実測記録は #1918）。build 系 3 ジョブ向けに #466 で確立したキャッシュ設計と同方針であり、`cache-key-prefix` は同一 self-hosted runner の複数リポジトリ共有時の衝突回避用のためホステッド（リポジトリスコープの Actions cache）では不要と判断し既定のまま指定しない。#466 設計との差分（target キーが `rust-toolchain.toml` を含まない・`cargo-deny` バイナリ非キャッシュ等）の許容判断は `ci.yml` の `rust-ci` ジョブコメントを正とする
- **`concurrency` は reusable workflow のトップレベルでは機能しない**ため、従来どおり呼び出し側 ci.yml 冒頭の `concurrency` 設定が同一 ref の直列化・キャンセルを担う
- **前提: リポジトリルートの `rust-toolchain.toml`**（channel = "stable"、components = ["rustfmt", "clippy"]）。共通側の rust-toolchain-setup action が単一真実源として参照する（rustup 冪等セルフヒール・toolchain 同期・component 追加は共通側実装）。components に rustfmt / clippy を列挙するのは本リポジトリ固有の理由による: self-repair の検証ゲート（`crates/self-repair/src/verify_gates.rs`）はリポジトリ外の sandbox（rust-toolchain.toml が及ばない一時ディレクトリ）で cargo clippy を起動するため、clippy component を持たない stable が runner に居ると rust-ci の test ジョブが落ちる（PR #344 CI 実測）。開発コンテナ（Dockerfile。ベースイメージは rust:1.88）にも stable を rustfmt / clippy / aarch64-apple-darwin target ごとイメージビルド時に事前導入してある（root 所有 RUSTUP_HOME への stable 自動インストールが dev ユーザーの権限エラーになるのを回避。この整合を壊さない）
- **Cargo.toml / deny.toml の有無判定（`detect` ステップ）は共通側の各ジョブが実施する**（不在時はステップをスキップしジョブは success のまま）。呼び出し側での判定は不要
- cargo-deny のバージョン固定導入・`deny-checks` 入力の fail-closed 検証など実装詳細は Fandhe-AI/actions の `.github/workflows/rust-base-ci.yml` および `rust-base-ci/README.md` を正とし、本規約では二重管理しない

## ai-review（PR 自動レビュー）

本節は `.claude/rules/ci-ai-review.md` へ移した（`.github/workflows/ai-review.yml` の編集時に読み込まれる）。

## ワークフロー設計（Fandhe-AI/local-llm-server・fandhe-multi-platform と同一方針。本リポ固有ジョブに適用）

本リポ固有の build / build-no-cuda-toolkit / deps-forbidden / guardrail-regression / verification-gates ジョブは引き続き ci.yml で直接定義し、以下に従う。

- `permissions` はワークフロー既定を `contents: read` の最小とし、必要なジョブのみ個別に昇格する
- サードパーティ actions は**コミット SHA に固定**する（タグ参照禁止。`actions/checkout@<sha>` 等）
- checkout 後に GITHUB_TOKEN を使わないジョブは `persist-credentials: false` を指定する。ホステッドランナーはジョブごとに使い捨ての VM だが、ai-review の専用 runner（例外 1）は永続環境のため、認証情報を workspace に残さない多層防御として維持する（self-hosted の軽量ランナー〈例外 2。`gha-light-public`〉も同じ扱い）
- **fork PR 対策（新規。public 化に伴い fork PR が現実化するため明文化）**: fork PR へ secrets を露出するトリガー（`pull_request_target`・secrets を渡す `workflow_run` 等）を新規に追加しない。ai-review の専用 runner（例外 1）と軽量ランナー（例外 2）に対する fork PR 実行拒否等の多層防御を弱体化しない（`main-red-notify.yml` の `workflow_run` は secrets を使わず PR のコードを動かさないため当たらない。条件は「main-red-notify.yml」節）
- `concurrency` で同一 ref の重複実行を直列化・キャンセルする
- **グローバル状態を汚す処理を workflow に書かない**。ツール導入は「未導入の場合のみ導入する」冪等セルフヒール（Ensure rustup / Ensure component パターン）とする。ホステッドランナーへの実体移行後（Phase 2）は使い捨て VM のため常に新規導入側へ倒れるが、導入ステップ（バージョン固定・検証）は弱体化しない
- branch protection の required status check は**設計上**集約ジョブ（`ci-complete`）を核とし、needs の result を明示検査して fail-closed で判定する。`rust-ci`（reusable workflow 呼び出し）の result は共通側の全ジョブ（fmt / clippy / test / deny / rust-base-ci-complete）を集約した結果になるため、`ci-complete` の needs に含めれば共通側の失敗も fail-closed に伝播する
  - **required contexts の重複列挙（正式構成。#629 で確定）**: 本リポジトリは classic branch protection ではなく repository ruleset（`main-protection`・id `20587668`。`gh api repos/.../branches/main/protection` は 404 になり `gh api repos/.../rulesets` で確認する）を使う。`enforcement: active`・`bypass_actors: []`・`current_user_can_bypass: "never"`・`strict_required_status_checks_policy: false`（マージ前に PR を base の最新へ追従させることは求めない。統合の確認はマージ後の main への push の全体検査で行い、main の最新の run が成功以外で終わったときは `main-red-notify.yml` が Issue で知らせる）で、`required_status_checks` に `ci-complete` は含まれている。実際の一覧には `ci-complete` に加え、`ci.yml` 内で `ci-complete` の `needs` に既に含まれるジョブ（`rust-ci / cargo fmt --check`・`rust-ci / cargo clippy`・`rust-ci / cargo test`・`rust-ci / cargo deny check`・`rust-ci / rust-base-ci-complete`・`cargo build (linux / aarch64-apple-darwin)`・`cargo build / test (CUDA toolkit 非搭載検証)`・`forbidden dependencies check`・`guardrail 2 層検証（REQ-4/REQ-5）`・`検証ゲート（build/test/clippy）`・`workflow runner policy check`）が個別にも required として重複列挙されている。一方 `ai-review / ai-review-gate`（`ai-review.yml` が呼ぶ `ai-review-multi.yml` の集約ジョブ）は `ci.yml` 外の別 workflow のチェックのため `needs` で `ci-complete` に集約できず、個別 required 化が必須（設計上の想定内）。ai-review の provider ごとの context（`ai-review / codex / *` 等）は required にしない（下の項）。
  - **重複列挙を維持する決定（#629）**: `ci.yml` 内ジョブの重複列挙は `ci-complete` のみへ整理せず、**正式な構成として維持する**。理由は fail-closed 判定をより厳格にする方向の重複という安全側の性質に加え、`implement-issue-tree`（`.claude/skills/implement-issue-tree/SKILL.md` の G0 ゲート）が「HEAD の合格判定対象となる全チェック context の required 化（client-only チェックの不在）」を自動マージの前提条件としているため。G0 は「HEAD sha 上で report される check-run / commit status のうち required に含まれないものが 0 件であること」を検査する（`.claude/skills/implement-issue-tree/SKILL.md` の合格判定対象チェック context の required 化）。`ci-complete` のみへ整理すると、`ci.yml` 内の個別ジョブは引き続き HEAD へ check-run を report し続ける一方 required からは外れるため client-only context（report されるが required ではない状態）が生じ、G0 が fail-closed で `blocked` 判定になる。よって重複列挙は自動マージ運用を成立させるための正式構成であり、今後の整理対象ではない
  - **ai-review の provider 別 context だけは required に列挙せず `coveredChecks` で宣言する（Fandhe-AI/agent-cli-skills#1126、2026-12-06 オーナー決定）**: 上の「全 context の required 化」は ai-review の provider 別チェック（`ai-review / codex / *`・`ai-review / antigravity / *`・`ai-review / local-llm / *`）を含めて読まない。provider の追加・削除は `Fandhe-AI/actions` 側の変更だけで起き、列挙すると追随のたびに ruleset の PUT が要るため。これらは implement-issue-tree の args `coveredChecks` で「gate が代表するチェック」として宣言し、G0 の client-only と checks 段の判定から外す。それ以外のジョブを `coveredChecks` で外さない
    - autoMerge で実行するときの宣言: `"externalChecks": []` と `"coveredChecks": [{"gate": {"app": "github-actions", "context": "ai-review / ai-review-gate"}, "covers": ["ai-review / codex / *", "ai-review / antigravity / *", "ai-review / local-llm / *"]}]`（`externalChecks` には ruleset の required のうち integration_id が 15368 以外の外部 app の context を載せる。現在は該当なし）
    - `coveredChecks` を持つ版の implement-issue-tree が入るまでは、上の条件のとおり G0 が client-only で止まる。その間は main が全チェック pass・各 AI レビューに指摘なし・未解決スレッド 0 を確認し、`--match-head-commit` を付けて手動でマージする
    - 除外が効く条件: gate が required に App ID 束縛で載り、HEAD で success し、PR が `.github` を変えていないとき。どれかを満たさなければ従来どおり辞退する（fail-closed）。宣言の無い実行と、`coveredChecks` を持たない版の implement-issue-tree（スキルは `update-external.yml` の「エージェントスキルを最新に更新」PR で入る）でも止まる
    - 除外の根拠は人の判断: gate（`ai-review-multi.yml@latest` の中）は codex・antigravity を `needs` で代表し、local LLM は `needs` に入れず gate のステップが結果を読んで P0/P1 のときだけ落とす（未完了・失敗・時間切れなどは未実施として通す）ため、`ai-review / local-llm / *` を gate が代表する宣言は成り立つ。gate の `needs` の中身は呼び出し先の版で変わり、G0 は検出できない。その変更は Fandhe-AI/actions 側のレビューと `multi-gate.test.mjs` で扱う
  - **運用上の注意（ジョブ追加・リネーム時）**: `ci.yml` にジョブを追加する、または既存ジョブの `name:`（チェック context 名）を変更する場合は、`ci-complete` の `needs`・完遂判定への追加に加えて **ruleset `main-protection`（20587668）の required contexts の更新も必要**（人間承認が要る運用上の GitHub 設定変更のため、`gh api` の PATCH 等は実装 Agent が単独で行わない）。更新を怠ると、追加ジョブは client-only context として G0 を fail-closed に倒し、リネームは旧 context 名が report されなくなり ruleset 側の required check が永久に pending 化してマージ不能になる
- Cargo.toml 未追加の間は各ジョブの `detect` ステップで判定し cargo 系ステップをスキップする（ジョブは success のまま）。`jobs.<id>.if` は checkout 前に評価され `hashFiles` が使えないため、ステップ単位の `if:` で判定する

## 依存禁止検査（TASK-1.2）

- 依存禁止リスト（`burn` 系一式・`cubecl`・`candle`・`tch`・`ndarray`。deps-policy.md）の混入は CI で機械検査する。検査は `Cargo.lock` を対象とし fail-closed で判定する
- 同じ deps-forbidden ジョブで、`crates/` 配下のテスト fixture（空 `[workspace]` の独立 crate）の `Cargo.lock` を `scripts/check-fixture-locks.sh`（`cargo metadata --locked`）で検査する。root の `--locked` ビルドの対象外のため、`workspace.version` を上げると path 依存の版ずれがここで失敗する。是正手順は `docs/crates-io-publishing-order.md` §4

## 実機依存

- CUDA 実機（DGX Spark GB10）・Metal 実機依存のテスト・ベンチは `#[ignore]` 分離を前提とし、通常 CI ジョブでは実行しない。実機ジョブを将来追加する場合は `docs/runner-policy.md` の例外整理に従い runner ラベルで対象 runner を明示する（例外の無断拡大は不可）

## release.yml（crates.io publish。イシュー #884・Fandhe-AI/actions#413）

本節は `.claude/rules/ci-release.md` へ移した（`.github/workflows/release.yml` の編集時に読み込まれる）。

## update-external.yml

- `.github/workflows/update-external.yml` は Fandhe-AI/rust-ai-library-v1 の同名ワークフローをほぼ変更せず流用する（docs/spec サブモジュール・.claude/skills の自動追従）。改変時は upstream と差分が出た理由をコメントに残す

## main-red-notify.yml

本節は `.claude/rules/ci-main-red-notify.md` へ移した（`.github/workflows/main-red-notify.yml` の編集時に読み込まれる）。

## 秘密情報

- workflow に API キー・トークンをハードコードしない。`secrets.*` / `vars.*` 経由のみとする
- runner 上に認証情報・キャッシュを残す処理を追加しない（ai-review の専用 runner は永続環境のためとくに注意する）
