---
paths:
    - ".github/workflows/ai-review.yml"
    - ".github/ai-review/prompts/review.md"
---

# CI 規約（ai-review）

本ファイルは `ci.md` から節ごと移したもの。本文中の節名の参照（「runner」「ベースライン品質ゲート」「ワークフロー設計」節など）は `.claude/rules/ci.md` の節を指す。

## ai-review（PR 自動レビュー）

`.github/workflows/ai-review.yml`（旧 `.github/workflows/codex-review.yml`）は Fandhe-AI/actions の `ai-review-multi.yml` を `@latest` で呼び出す薄い wrapper（イシュー #326・PR #350 で codex-review として導入、その後 ai-review〈provider: codex〉を経て、複数 provider の同時レビュー〈ai-review-multi〉へ移行。fandhe-backend / local-llm-server と同型）。ジョブ ID `ai-review` の下で呼び出し、provider ごとの子ジョブ（`ai-review / codex / review` 等。codex・antigravity と、local LLM の `ai-review / local-llm / *`）と集約ジョブ `ai-review / ai-review-gate` が HEAD へ報告される。**ruleset の required は `ai-review / ai-review-gate`（integration_id 15368）1 本だけ**（オーナー決定 2026-12-06・12-07）。gate は `needs` で codex・antigravity の成功を集約し、両方がレビューを実行して通ったときだけ成功する（fork の PR と `skip-branch-prefixes` の一致は除く）。local LLM は `needs` には入れず、gate のステップが同じ run の local-llm の結果（総括レビュー末尾の隠しマーカー）を最大 30 分待って読み、判定に含める。gate を落とすのは local LLM が最後まで完走して P0/P1 を出したときだけで、時間切れ・接続不可・未完了・失敗・取り消し・skipped・`local-llm: false`・結果が読めない・codex と antigravity の終了後 30 分以内に結果が出ないときは「未実施」として通す（2026-12-08 オーナー決定。Fandhe-AI/actions#512）。provider ごとの context は required に入れない（G0 との関係と `coveredChecks` の宣言は「ワークフロー設計」節の重複列挙の項）。

- **Fandhe-AI/actions への `uses:` 参照は可変タグ `@latest` を使う**（他の reusable workflow・composite action と同じ方針、「ベースライン品質ゲート」節参照）
- runner は**ジョブごとに分かれる**: review ジョブ（codex・antigravity・local LLM）は wrapper で runner を指定しない（呼び出し先が provider ごとの self-hosted 専用 runner〈ラベルは provider 名、local LLM は `llm`〉を持つ。「runner」節の例外 1）。`preflight`・`post_feedback` は共通の `post-feedback-runner` 入力に、集約の `ai-review-gate` は別入力の `gate-runner` に従う（`preflight` 専用の入力はない。gate は `post-feedback-runner` に従わず、`gate-runner` が空なら public は `ubuntu-latest`）。**`post-feedback-runner` は明示指定する**（`gate-runner` はホステッドのままなら省略してよい）。値は `ubuntu-latest`（GitHub ホステッド。資格情報に触れないため public 区分の既定）または `gha-light-public`（org のセルフホストの軽量ランナー〈public 用〉。「runner」節の例外 2。承認済み 2026-12-09。条件は Fandhe-AI/actions の `docs/runner-policy.md` §3 が正）。これは review ジョブの専用 runner の例外とは別枠で、wrapper のこの 2 入力に書く `gha-light-public` は gate / preflight / post_feedback に限った許可であり、review ジョブの runner や `runner`・`runner-label` は広げない（軽量の job の `runs-on` は例外 2 の (b)）。入力が空の場合の reusable workflow 側既定値はリポジトリ可視性依存〈private なら `self-hosted`〉のため、public 区分でも明示指定を省略しない
- `skip-branch-prefixes: chore/skills-update-,chore/submodule-update-` を指定し、update-external.yml が生成する日次同期 PR の review をスキップする（上流取り込みそのもので当該 PR では直せないため。判定はブランチ名接頭辞のみで行う受容済み残留リスク。詳細は Fandhe-AI/actions の `ai-review/README.md` 参照）
- 資格情報は各 provider のランナー内の決まったパスから読むため、有効化用の Actions variable / secret の設定は要らない（wrapper の冒頭コメント参照。旧 `CODEX_HOME_DIR` は使わない）
- レビュー基準は `.github/ai-review/prompts/review.md`（カスタム版、イシュー #376。旧 `.github/codex/prompts/review.md` から移植）と `AGENTS.md`（リポジトリ観点の正。両者の優先度定義が矛盾する場合は AGENTS.md を優先）を正とする。CLAUDE.md・`.claude/rules/` から抽出したリポジトリ固有基準（P0/P1 格上げ項目）を両ファイルへ整合させて反映する方式。規約側（deps-policy / coding-rust / security / ci）を変更した際は prompt・AGENTS.md 双方との乖離を確認する。制御ファイルは PR の base コミットから読まれるため、変更はマージ後の PR から反映される（当の PR 自身のレビューには反映されない）
