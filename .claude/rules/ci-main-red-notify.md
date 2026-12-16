---
paths:
    - ".github/workflows/main-red-notify.yml"
---

# CI 規約（main-red-notify.yml）

本ファイルは `ci.md` から節ごと移したもの。本文中の節名の参照（「runner」「ベースライン品質ゲート」「ワークフロー設計」節など）は `.claude/rules/ci.md` の節を指す。

## main-red-notify.yml

- `.github/workflows/main-red-notify.yml` は、`ci.yml`（name: `CI`）の main への push の run が success 以外で終わったら Issue で知らせ、success に戻ったら close する。Fandhe-AI/actions の `main-red-issue` action を `@latest` で呼ぶ wrapper で、判定・Issue の管理（ラベル `main-red:<workflow_id>`）・前提条件は上流の `main-red-issue/README.md` を正とする
- **新規 workflow を作らない（`github-actions.md` のチェックリスト）の例外**: `workflow_run` は監視する workflow の完了で別の workflow として起動する仕組みのため、`ci.yml` へのジョブ追加では作れない。`ci.yml` のジョブではないため `ci-complete` の `needs` に入れず、ruleset の required status checks にも登録しない（`workflow_run` の check-run は既定ブランチの commit に付き、PR の HEAD には出ない。品質ゲートではなく通知）
- **権限**: トップレベルは `permissions: {}` とし、ジョブにだけ `actions: read`・`contents: read`・`issues: write` を付ける（Issue の起票・close とラベルの作成に `issues: write`、監視する workflow の run の一覧に `actions: read`、ブランチの ref の確認に `contents: read`。`github.token` だけを使い PAT は使わない）。`guardrail-regression-schedule.yml` などの `report` ジョブと同じく、Issue の操作に限って昇格する
- **fork PR 対策（`ci.md` の「ワークフロー設計」節）との関係**: `workflow_run` は `pull_request_target` と同じく既定ブランチの定義と権限で動くトリガーだが、この workflow は checkout も artifact の取得もせず（PR のコードを動かさない）、`secrets.*` を参照せず、`github.token`（ジョブ単位の上記 3 権限）だけを使い、ジョブの `if` で同じリポジトリの main への push の run に限る（fork PR の run は event が `pull_request` のため起動しない）。「secrets を渡す `workflow_run`」には当たらない。この条件（checkout しない・secrets を使わない・`if` で絞る）を崩さない
- `concurrency` は付けない（同じ group の待機枠の置き換えで新しい run の完了通知が取り消され、取りこぼすため）。`runs-on: gha-light-public`（軽量の job。「runner」節の例外 2。2026-12-10。checkout も secrets も使わず `github.token` で Issue を操作するだけのため）・`timeout-minutes: 5`
- 監視する workflow の ID（`327853482`）は、ジョブの `if` と `workflow-id` の両方に固定値で書く（`workflows:` は名前で購読するため）。`ci.yml` の作り直しで ID が変わったら両方を書き換え、`ci.yml` の `name:` を変えたら `workflows:` と `workflow-name` も合わせる。ID は `gh api repos/Fandhe-AI/fandhe-ai/actions/workflows/ci.yml --jq '.id, .name, .path'` で読む
- 前提: `ci.yml` の `on.push` は `branches` で絞り、`tags` / `tags-ignore` を付けない（タグの push の run を見分けられないため）。`ci.yml` の push には `paths` / `paths-ignore` を付けない（main への push は Markdown のみの変更でも全体を検査する。組織の CI 方針 Fandhe-AI/actions#227）ため、main への push は必ず CI の run ができ、その最新の run の結果で判定する
