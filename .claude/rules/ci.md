# CI 規約

## runner（GitHub ホステッド既定。#457 Phase 1・イシュー #464 で public 区分へ反転）

- **CI ジョブは GitHub ホステッドランナー（`runs-on: ubuntu-latest` 等の標準スペック）を既定とする**。`runs-on: self-hosted`・larger runner（有料の大型ホステッドランナー）は使わない。本規約は組織 runner 方針（可視性で runner を決める: public は GitHub ホステッド／private は self-hosted）の **public 側**の適用であり、正は Fandhe-AI/actions の `docs/runner-policy.md`（本節では書き写さずドリフト防止）
- **CI 品質ゲート系ジョブにおける唯一の例外**: ai-review reusable workflow の `review` ジョブ（`runner` 入力が空の場合、`provider` 名がそのまま runner ラベルへフォールバックする設計のため、本リポジトリは `provider: codex` により実質既定値 `codex`。codex-home 方式の認証情報を runner 上に配置する構成のため self-hosted な codex 専用 runner を使用）。例外は `review` ジョブに閉じ、`preflight`・PR コメント投稿ジョブ（`post_feedback`）は共通の `post-feedback-runner` 入力に従い資格情報に触れないため `ubuntu-latest` を明示指定する（詳細は「ai-review」節）。実機（CUDA/Metal）依存ジョブは本節の例外規定と別枠であり、`docs/runner-policy.md` の例外整理に従い将来 self-hosted で追加しうる（詳細は「実機依存」節）
- runner 種別に依らず、ハングしたジョブが runner を無期限占有するのを防ぐため**全ジョブに `timeout-minutes` を必ず設定する**（reusable workflow 呼び出しジョブは共通側の各ジョブが timeout を持つため呼び出し側での設定は不要）
- **逆戻り防止の機械検査（イシュー #472）**: `self-hosted` の再導入を CI 常時実行で検知する `scripts/check-workflow-runner-policy.sh`（`ci.yml` の `runner-policy` ジョブ・`Makefile` の `runner-policy` ターゲットと共用する単一ソース。本体は追加依存なしの `scripts/check-workflow-runner-policy.py`）を設けている。`.github/workflows/` 配下の非コメント行で `runner-label` 等が許容形（標準 GitHub ホステッドランナーの安定ラベルの明示 allowlist。`-latest` ラベルとバージョン固定ラベルの固定集合で、正はスクリプト側の `ALLOWED_RUNNER_VALUES`。`self-hosted`・larger runner・arm 系／preview 系ラベルはすべて対象外）のいずれとも完全一致しなければ fail-closed で違反とする（除外リスト方式は取らない。allowlist への追加はレビューを経て行う）。codex 専用 runner の例外（上記）は本リポ側ファイルに runner 宣言が現れないため自然に検査対象外となる。仕様詳細は同スクリプト冒頭コメントを正とし本節では二重管理しない。実機ジョブを将来 self-hosted で追加する場合は許容形をスクリプト側で明示的に更新する

## ベースライン品質ゲート（rust-base-ci reusable workflow）

fmt / clippy / test / cargo-deny の 4 ジョブ実体は Fandhe-AI/actions の **rust-base-ci reusable workflow** へ集約済み（イシュー #325・PR #344。local-llm-server と同型だった重複ジョブ定義の解消）。`.github/workflows/ci.yml` の `rust-ci` ジョブが `uses:` で呼び出す。

- **Fandhe-AI/actions 配下（reusable workflow・composite action）の `uses:` 参照は可変タグ `@latest` を使う**（#723 で SHA 固定から移行。共通側の `move-latest-tag.yml` が main push ごとに付け替えるため、共通側の変更取り込みに利用側 PR は不要。`@main` は引き続き禁止）。**例外は `release.yml` が呼ぶ `crates-release.yml` だけ**で、40 桁のコミット SHA で固定し、更新は `release.yml` の PR で行う（「release.yml」節）。サードパーティ actions の SHA 固定（「ワークフロー設計」節）は不変。注意: `gh run rerun --job`（ジョブ単位の再実行）は元 run がトリガーされた時点で解決済みの reusable workflow 参照を再利用し `@latest` を再解決しないため、共通側の変更を検証するには新たな push／PR を発生させる（Fandhe-AI/actions#130・#134 の実測 `rust-base-ci/cache-before-after-2026-09-17.md`）
- **呼び出しジョブに `permissions: contents: read` を明示する**。reusable workflow は呼び出し側が付与した以上の権限を持てないため、共通側ジョブが必要とする最小権限を呼び出し側でも付与する
- **`runner-label: ubuntu-latest` を明示指定する**（共通側 reusable workflow の入力既定値は `self-hosted` のため、public 区分への反転を明示するオーバーライドとして必須。実 yml の切替は Phase 2 #465 で完了済み。PR #618 実測で rust-ci〈fmt / clippy / test / deny・rust-base-ci-complete〉が ubuntu-latest 上で全 green、共通側 rust-toolchain-setup もホステッドで機能することを確認済みのため共通側 Fandhe-AI/actions への追加対応は不要と判断した）。**`deny-checks: advisories bans licenses sources`**（共通側既定に bans を追加するため明示指定。イシュー #353。advisories / bans の設定と実測根拠は deny.toml の該当節コメントを正とする）と **`test-timeout-minutes: 20`**（共通側既定 30 より短縮。#1917。ハング時の runner 占有を 20 分で打ち切る目的。通常ケース中央値 7〜8 分・cache miss でも 7 分前後という実測に基づく。既定値と異なるため明示指定は継続する）も明示指定する。それ以外の入力（fmt / clippy / deny の timeout・`cache-key-prefix` 等）は共通側の既定値が本リポジトリの意図と同一である限り指定しない（既定値との二重管理を避ける）。**PR の差分検査として `skip-globs`・`always-run-globs`・`affected-mode: observe` を指定する**（組織の CI 方針 Fandhe-AI/actions#227。共通側既定は差分検査なし）。`skip-globs` は fmt / clippy / test が読まないパスだけ（ルート直下の `*.md`・LICENSE 本文・`docs/` 配下の Markdown・`.claude/**`。`.claude/hooks/**`・`.claude/settings*.json` は `always-run-globs` で常に全体実行）で、PR の変更がすべて一致したときだけ cargo の step を省く（ジョブは success・deny は省かない・PR 以外のイベントと判定不能は全体実行）。`affected-mode` は判定をログに出すだけの `observe` に留め、`cargo test` の範囲は変えない（依存グラフに現れない入力を共通側が判定できないため。根拠と対象パスは `ci.yml` の `rust-ci` ジョブのコメントを正とする）。**`cache: true` を明示指定する**（#622。共通側既定 `false` は self-hosted の永続 workspace 前提のため、ホステッド〈使い捨て VM〉向けのオーバーライドとして必須）。**`cache-save: ${{ github.ref == 'refs/heads/main' }}` も指定する**（Fandhe-AI/actions#165 で追加された入力。共通側既定 `true` のままだと PR が refs/pull スコープへ同内容の blob を重複保存するため、本リポ固有ジョブと同じく main の push のみ保存にする。`github-actions.md`「キャッシュ方針」）。キー構成・restore-keys は共通側実装（`fed9c07d` 実測: ジョブ別キー分離・`hashFiles('**/Cargo.lock')`・prefix 前方一致の restore-keys・保存タイミングは `actions/cache` 既定・ブランチスコープによる fork PR 汚染防止）を正とし本規約では二重管理しない。共通側は clippy／test ジョブの cache 有効時に `CARGO_INCREMENTAL=0`・保存前の workspace メンバー成果物 prune・キーへの版セグメント（`-clippy-v3-`／`-test-v3-`。`restore-keys` は `v3` → `v2` の順）を行う。非後退判定は利用側 `rust-ci / cargo test` ジョブ合計時間（復元＋コンパイル＋保存）の exact hit 同士で行う（基準 7m41s〈v1・n=11 中央値〉。実測記録は #1918）。build 系 3 ジョブ向けに #466 で確立したキャッシュ設計と同方針であり、`cache-key-prefix` は同一 self-hosted runner の複数リポジトリ共有時の衝突回避用のためホステッド（リポジトリスコープの Actions cache）では不要と判断し既定のまま指定しない。#466 設計との差分（target キーが `rust-toolchain.toml` を含まない・`cargo-deny` バイナリ非キャッシュ等）の許容判断は `ci.yml` の `rust-ci` ジョブコメントを正とする
- **`concurrency` は reusable workflow のトップレベルでは機能しない**ため、従来どおり呼び出し側 ci.yml 冒頭の `concurrency` 設定が同一 ref の直列化・キャンセルを担う
- **前提: リポジトリルートの `rust-toolchain.toml`**（channel = "stable"、components = ["rustfmt", "clippy"]）。共通側の rust-toolchain-setup action が単一真実源として参照する（rustup 冪等セルフヒール・toolchain 同期・component 追加は共通側実装）。components に rustfmt / clippy を列挙するのは本リポジトリ固有の理由による: self-repair の検証ゲート（`crates/self-repair/src/verify_gates.rs`）はリポジトリ外の sandbox（rust-toolchain.toml が及ばない一時ディレクトリ）で cargo clippy を起動するため、clippy component を持たない stable が runner に居ると rust-ci の test ジョブが落ちる（PR #344 CI 実測）。開発コンテナ（Dockerfile。ベースイメージは rust:1.88）にも stable を rustfmt / clippy / aarch64-apple-darwin target ごとイメージビルド時に事前導入してある（root 所有 RUSTUP_HOME への stable 自動インストールが dev ユーザーの権限エラーになるのを回避。この整合を壊さない）
- **Cargo.toml / deny.toml の有無判定（`detect` ステップ）は共通側の各ジョブが実施する**（不在時はステップをスキップしジョブは success のまま）。呼び出し側での判定は不要
- cargo-deny のバージョン固定導入・`deny-checks` 入力の fail-closed 検証など実装詳細は Fandhe-AI/actions の `.github/workflows/rust-base-ci.yml` および `rust-base-ci/README.md` を正とし、本規約では二重管理しない

## ai-review（PR 自動レビュー）

`.github/workflows/ai-review.yml`（旧 `.github/workflows/codex-review.yml`）は Fandhe-AI/actions の ai-review reusable workflow を `@latest` で呼び出す薄い wrapper（イシュー #326・PR #350 で codex-review として導入、その後 ai-review〈provider: codex〉へ移行。fandhe-backend / local-llm-server と同型）。ジョブ ID `codex` の下で `provider: codex` を指定して呼び出し、子ジョブとして `codex / preflight`・`codex / review`・`codex / post_feedback` の 3 つが HEAD へ報告される（ruleset の required status checks はこの 3 つを登録する。preflight 失敗時は後続が skipped になり、skipped は required check を満たすため preflight も必ず required にする）。

- **Fandhe-AI/actions への `uses:` 参照は可変タグ `@latest` を使う**（他の reusable workflow・composite action と同じ方針、「ベースライン品質ゲート」節参照）
- runner は**ジョブごとに分かれる**: `review` ジョブは `runner` を指定しない（空の場合 `provider` 名へフォールバックするため実質既定値 `codex`。codex-home 方式の認証情報を持つ self-hosted 専用 runner が「runner」節の唯一の例外）。`preflight`・`post_feedback` は共通の `post-feedback-runner` 入力に従う（`preflight` 専用の入力はない）。**`post-feedback-runner` は `ubuntu-latest` を明示指定する**（資格情報に触れないため public 区分の既定に従う。入力が空の場合の reusable workflow 側既定値はリポジトリ可視性依存〈private なら `self-hosted`〉のため、public 区分でも明示指定を省略しない）
- `skip-branch-prefixes: chore/skills-update-,chore/submodule-update-` を指定し、update-external.yml が生成する日次同期 PR の review をスキップする（上流取り込みそのもので当該 PR では直せないため。判定はブランチ名接頭辞のみで行う受容済み残留リスク。詳細は Fandhe-AI/actions の `ai-review/README.md` 参照）
- 有効化スイッチは Actions variable `CODEX_HOME_DIR`（org 側供給あり。未設定なら `review` / `post_feedback` ジョブが skip される fail-closed 設計）
- レビュー基準は `.github/ai-review/prompts/review.md`（カスタム版、イシュー #376。旧 `.github/codex/prompts/review.md` から移植）と `AGENTS.md`（リポジトリ観点の正。両者の優先度定義が矛盾する場合は AGENTS.md を優先）を正とする。CLAUDE.md・`.claude/rules/` から抽出したリポジトリ固有基準（P0/P1 格上げ項目）を両ファイルへ整合させて反映する方式。規約側（deps-policy / coding-rust / security / ci）を変更した際は prompt・AGENTS.md 双方との乖離を確認する。制御ファイルは PR の base コミットから読まれるため、変更はマージ後の PR から反映される（当の PR 自身のレビューには反映されない）

## ワークフロー設計（Fandhe-AI/local-llm-server・fandhe-multi-platform と同一方針。本リポ固有ジョブに適用）

本リポ固有の build / build-no-cuda-toolkit / deps-forbidden / guardrail-regression / verification-gates ジョブは引き続き ci.yml で直接定義し、以下に従う。

- `permissions` はワークフロー既定を `contents: read` の最小とし、必要なジョブのみ個別に昇格する
- サードパーティ actions は**コミット SHA に固定**する（タグ参照禁止。`actions/checkout@<sha>` 等）
- checkout 後に GITHUB_TOKEN を使わないジョブは `persist-credentials: false` を指定する。ホステッドランナーはジョブごとに使い捨ての VM だが、codex 専用 runner（唯一の self-hosted 例外）は永続環境のため、認証情報を workspace に残さない多層防御として維持する
- **fork PR 対策（新規。public 化に伴い fork PR が現実化するため明文化）**: fork PR へ secrets を露出するトリガー（`pull_request_target`・secrets を渡す `workflow_run` 等）を新規に追加しない。codex 専用 runner（永続環境）に対する fork PR 実行拒否等の多層防御を弱体化しない（`main-red-notify.yml` の `workflow_run` は secrets を使わず PR のコードを動かさないため当たらない。条件は「main-red-notify.yml」節）
- `concurrency` で同一 ref の重複実行を直列化・キャンセルする
- **グローバル状態を汚す処理を workflow に書かない**。ツール導入は「未導入の場合のみ導入する」冪等セルフヒール（Ensure rustup / Ensure component パターン）とする。ホステッドランナーへの実体移行後（Phase 2）は使い捨て VM のため常に新規導入側へ倒れるが、導入ステップ（バージョン固定・検証）は弱体化しない
- branch protection の required status check は**設計上**集約ジョブ（`ci-complete`）を核とし、needs の result を明示検査して fail-closed で判定する。`rust-ci`（reusable workflow 呼び出し）の result は共通側の全ジョブ（fmt / clippy / test / deny / rust-base-ci-complete）を集約した結果になるため、`ci-complete` の needs に含めれば共通側の失敗も fail-closed に伝播する
  - **required contexts の重複列挙（正式構成。#629 で確定）**: 本リポジトリは classic branch protection ではなく repository ruleset（`main-protection`・id `20587668`。`gh api repos/.../branches/main/protection` は 404 になり `gh api repos/.../rulesets` で確認する）を使う。`enforcement: active`・`bypass_actors: []`・`current_user_can_bypass: "never"`・`strict_required_status_checks_policy: false`（マージ前に PR を base の最新へ追従させることは求めない。統合の確認はマージ後の main への push の全体検査で行い、main の最新の run が成功以外で終わったときは `main-red-notify.yml` が Issue で知らせる）で、`required_status_checks` に `ci-complete` は含まれている。実際の一覧には `ci-complete` に加え、`ci.yml` 内で `ci-complete` の `needs` に既に含まれるジョブ（`rust-ci / cargo fmt --check`・`rust-ci / cargo clippy`・`rust-ci / cargo test`・`rust-ci / cargo deny check`・`rust-ci / rust-base-ci-complete`・`cargo build (linux / aarch64-apple-darwin)`・`cargo build / test (CUDA toolkit 非搭載検証)`・`forbidden dependencies check`・`guardrail 2 層検証（REQ-4/REQ-5）`・`検証ゲート（build/test/clippy）`・`workflow runner policy check`）が個別にも required として重複列挙されている。一方 `codex / preflight`・`codex / review`・`codex / post_feedback`・`Cursor Bugbot` は `ci.yml` 外の別 workflow／外部 app のチェックのため `needs` で `ci-complete` に集約できず、個別 required 化が必須（設計上の想定内）。
  - **重複列挙を維持する決定（#629）**: `ci.yml` 内ジョブの重複列挙は `ci-complete` のみへ整理せず、**正式な構成として維持する**。理由は fail-closed 判定をより厳格にする方向の重複という安全側の性質に加え、`implement-issue-tree`（`.claude/skills/implement-issue-tree/SKILL.md` の G0 ゲート）が「HEAD の合格判定対象となる全チェック context の required 化（client-only チェックの不在）」を自動マージの前提条件としているため。G0 は「HEAD sha 上で report される check-run / commit status のうち required に含まれないものが 0 件であること」を検査する（`.claude/skills/implement-issue-tree/SKILL.md` の合格判定対象チェック context の required 化）。`ci-complete` のみへ整理すると、`ci.yml` 内の個別ジョブは引き続き HEAD へ check-run を report し続ける一方 required からは外れるため client-only context（report されるが required ではない状態）が生じ、G0 が fail-closed で `blocked` 判定になる。よって重複列挙は自動マージ運用を成立させるための正式構成であり、今後の整理対象ではない
  - **運用上の注意（ジョブ追加・リネーム時）**: `ci.yml` にジョブを追加する、または既存ジョブの `name:`（チェック context 名）を変更する場合は、`ci-complete` の `needs`・完遂判定への追加に加えて **ruleset `main-protection`（20587668）の required contexts の更新も必要**（人間承認が要る運用上の GitHub 設定変更のため、`gh api` の PATCH 等は実装 Agent が単独で行わない）。更新を怠ると、追加ジョブは client-only context として G0 を fail-closed に倒し、リネームは旧 context 名が report されなくなり ruleset 側の required check が永久に pending 化してマージ不能になる
- Cargo.toml 未追加の間は各ジョブの `detect` ステップで判定し cargo 系ステップをスキップする（ジョブは success のまま）。`jobs.<id>.if` は checkout 前に評価され `hashFiles` が使えないため、ステップ単位の `if:` で判定する

## 依存禁止検査（TASK-1.2）

- 依存禁止リスト（`burn` 系一式・`cubecl`・`candle`・`tch`・`ndarray`。deps-policy.md）の混入は CI で機械検査する。検査は `Cargo.lock` を対象とし fail-closed で判定する
- 同じ deps-forbidden ジョブで、`crates/` 配下のテスト fixture（空 `[workspace]` の独立 crate）の `Cargo.lock` を `scripts/check-fixture-locks.sh`（`cargo metadata --locked`）で検査する。root の `--locked` ビルドの対象外のため、`workspace.version` を上げると path 依存の版ずれがここで失敗する。是正手順は `docs/crates-io-publishing-order.md` §4

## 実機依存

- CUDA 実機（DGX Spark GB10）・Metal 実機依存のテスト・ベンチは `#[ignore]` 分離を前提とし、通常 CI ジョブでは実行しない。実機ジョブを将来追加する場合は `docs/runner-policy.md` の例外整理に従い runner ラベルで対象 runner を明示する（例外の無断拡大は不可）

## release.yml（crates.io publish。イシュー #884・Fandhe-AI/actions#413）

`.github/workflows/release.yml` は公開 9 クレートの crates.io 公開を担う唯一のワークフロー。処理の本体は Fandhe-AI/actions の再利用ワークフロー `crates-release.yml`（package / build / verify / publish。設計の正は同リポジトリの `docs/crates-release.md`）で、`release.yml` は入力・権限・直列化・リポジトリ固有の検査だけを持つ。手順の正は `docs/crates-io-publishing-order.md` §9・§11・§12 とし、本節では CI 規約上の位置づけのみを記す。

- **トリガーは `workflow_dispatch` のみ**（タグ push トリガーは不採用。#884・#885）。認証は `CARGO_REGISTRY_TOKEN`（#884 のユーザー指示で OIDC ではなくトークンを採用。OIDC〈Trusted Publishing〉への移行は Fandhe-AI/actions のツリー #394 の Phase 3 で扱う）。入力は `crate`（公開 9 クレートの choice と `all`）・`version`・`mode`（既定 `dry-run-only`）・`expected_sha`。旧 `release-all.yml` は `crate: all` に統合した。Trusted Publishing の登録はファイル名 `release.yml` と environment `crates-io-release` で照合されるため、公開のワークフローを別ファイルに分けず、どちらの名前も変えない
- **`uses:` は 40 桁のコミット SHA で固定する（「ベースライン品質ゲート」節の `@latest` 規約の例外）**: 可変参照だと、共通側の変更が次の公開から本リポジトリの公開権限（現在はトークンを持つ publish ジョブ、OIDC へ移った後は呼ばれる側を区別しない Trusted Publishing）のまま動く（同設計 §7.2）。SHA の更新は `release.yml` の PR で行い、共通側の差分をレビューする。`@latest` への統一を求めない
- **権限**: トップレベルは `permissions: {}`。`release` ジョブ（`uses:`）の permissions がそのまま共通側の publish ジョブの権限になる（publish は自分では宣言しない。同設計 §7.5）ため、`auth: token` の間は `contents: read` だけにし、`id-token: write` などを足さない（`auth: oidc` へ移るときに `id-token: write` を足す）。`ref-guard` ジョブは `permissions: {}`
- **`mode: publish` の承認境界**: `ref-guard` ジョブが main 以外の ref からの `mode: publish` を明示的に失敗させ（`release` ジョブは `needs` で待つ）、共通側が `expected_sha` と実行コミットの一致を検査する。publish ジョブは environment `crates-io-release`（required reviewers・deployment branch は main のみ。GitHub 側の設定で、本ワークフロー自体では代替できない）の承認を経る
- **秘密情報**: `CARGO_REGISTRY_TOKEN`（org secret）は `secrets:` で名指しして渡す（`secrets: inherit` は使わない）。呼び出し側は dry-run を含む全 run で共通側へ渡し、共通側が publish ジョブの公開ステップにだけ入れる（environment の承認が守るのは publish ジョブで、org secret 自体ではない）。値をログ・docs に書かない
- **PR の required status checks（ruleset `main-protection`）には含めない**: `workflow_dispatch` 専用のため PR 上では起動されず、required 化すると当該チェックが永久に pending 化しマージ不能になる

## update-external.yml

- `.github/workflows/update-external.yml` は Fandhe-AI/rust-ai-library-v1 の同名ワークフローをほぼ変更せず流用する（docs/spec サブモジュール・.claude/skills の自動追従）。改変時は upstream と差分が出た理由をコメントに残す

## main-red-notify.yml

- `.github/workflows/main-red-notify.yml` は、`ci.yml`（name: `CI`）の main への push の run が success 以外で終わったら Issue で知らせ、success に戻ったら close する。Fandhe-AI/actions の `main-red-issue` action を `@latest` で呼ぶ wrapper で、判定・Issue の管理（ラベル `main-red:<workflow_id>`）・前提条件は上流の `main-red-issue/README.md` を正とする
- **新規 workflow を作らない（`github-actions.md` のチェックリスト）の例外**: `workflow_run` は監視する workflow の完了で別の workflow として起動する仕組みのため、`ci.yml` へのジョブ追加では作れない。`ci.yml` のジョブではないため `ci-complete` の `needs` に入れず、ruleset の required status checks にも登録しない（`workflow_run` の check-run は既定ブランチの commit に付き、PR の HEAD には出ない。品質ゲートではなく通知）
- **権限**: トップレベルは `permissions: {}` とし、ジョブにだけ `actions: read`・`contents: read`・`issues: write` を付ける（Issue の起票・close とラベルの作成に `issues: write`、監視する workflow の run の一覧に `actions: read`、ブランチの ref の確認に `contents: read`。`github.token` だけを使い PAT は使わない）。`guardrail-regression-schedule.yml` などの `report` ジョブと同じく、Issue の操作に限って昇格する
- **fork PR 対策（上の「ワークフロー設計」節）との関係**: `workflow_run` は `pull_request_target` と同じく既定ブランチの定義と権限で動くトリガーだが、この workflow は checkout も artifact の取得もせず（PR のコードを動かさない）、`secrets.*` を参照せず、`github.token`（ジョブ単位の上記 3 権限）だけを使い、ジョブの `if` で同じリポジトリの main への push の run に限る（fork PR の run は event が `pull_request` のため起動しない）。「secrets を渡す `workflow_run`」には当たらない。この条件（checkout しない・secrets を使わない・`if` で絞る）を崩さない
- `concurrency` は付けない（同じ group の待機枠の置き換えで新しい run の完了通知が取り消され、取りこぼすため）。`runs-on: ubuntu-latest`・`timeout-minutes: 5`
- 監視する workflow の ID（`327853482`）は、ジョブの `if` と `workflow-id` の両方に固定値で書く（`workflows:` は名前で購読するため）。`ci.yml` の作り直しで ID が変わったら両方を書き換え、`ci.yml` の `name:` を変えたら `workflows:` と `workflow-name` も合わせる。ID は `gh api repos/Fandhe-AI/fandhe-ai/actions/workflows/ci.yml --jq '.id, .name, .path'` で読む
- 前提: `ci.yml` の `on.push` は `branches` で絞り、`tags` / `tags-ignore` を付けない（タグの push の run を見分けられないため）。`ci.yml` の push には `paths` / `paths-ignore` を付けない（main への push は Markdown のみの変更でも全体を検査する。組織の CI 方針 Fandhe-AI/actions#227）ため、main への push は必ず CI の run ができ、その最新の run の結果で判定する

## 秘密情報

- workflow に API キー・トークンをハードコードしない。`secrets.*` / `vars.*` 経由のみとする
- runner 上に認証情報・キャッシュを残す処理を追加しない（codex 専用 runner は永続環境のためとくに注意する）
