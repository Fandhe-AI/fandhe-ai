---
paths:
    - ".github/workflows/release.yml"
---

# CI 規約（release.yml）

本ファイルは `ci.md` から節ごと移したもの。本文中の節名の参照（「runner」「ベースライン品質ゲート」「ワークフロー設計」節など）は `.claude/rules/ci.md` の節を指す。

## release.yml（crates.io publish。イシュー #884・Fandhe-AI/actions#413）

`.github/workflows/release.yml` は公開 9 クレートの crates.io 公開を担う唯一のワークフロー。処理の本体は Fandhe-AI/actions の再利用ワークフロー `crates-release.yml`（package / build / verify / precheck〔dry-run のときだけ〕/ publish〔publish のときだけ〕。設計の正は同リポジトリの `docs/crates-release.md`）で、`release.yml` は入力・権限・直列化・リポジトリ固有の検査だけを持つ。手順の正は `docs/crates-io-publishing-order.md` §9・§11・§12 とし、本節では CI 規約上の位置づけのみを記す。

- **トリガーは `workflow_dispatch` のみ**（タグ push トリガーは不採用。#884・#885）。認証は crates.io の Trusted Publishing（`auth: oidc`。#884 ではトークンを採用していたが、Fandhe-AI/actions のツリー #394 の Phase 3〈Fandhe-AI/actions#421〉で OIDC に移した）。crates.io 側の登録（owner `Fandhe-AI`・repository `fandhe-ai`・workflow `release.yml`・environment `crates-io-release`）は公開 9 クレートにある。Trusted Publishing は既存のクレートにしか登録できないため、新規クレートの初回公開は `release.yml` では行えず、所有者の手順（`docs/crates-io-publishing-order.md` §9.6）による。入力は `crate`（公開 9 クレートの choice と `all`）・`version`・`mode`（既定 `dry-run-only`）・`expected_sha`。旧 `release-all.yml` は `crate: all` に統合した。Trusted Publishing の登録はファイル名 `release.yml` と environment `crates-io-release` で照合されるため、公開のワークフローを別ファイルに分けず、どちらの名前も変えない
- **`uses:` は `@latest`**: `Fandhe-AI/actions` への参照は「ベースライン品質ゲート」節と同じく `@latest` で、例外はない（2026-12-06 に置いた 40 桁 SHA 固定の例外は、2026-12-11 のオーナー決定「Fandhe-AI org のものは安全とする」で撤回した）。共通側の変更は次の公開からそのまま取り込まれるため、公開前に dry-run（`mode: dry-run-only`）で確かめる。共通側の tools は `job.workflow_sha`（呼び出し時に解決された SHA）から取得するので、`@latest` で呼んでも解決後の SHA で動く
- **`crates-io-owners`**: `release` の `with:` に crates.io の owner の集合（今は 9 クレートとも user の `aLiz-Nancy` だけ）を渡す。Trusted Publishing は crates.io の owner を確かめないため、共通側が publish の認証より前に、対象の全 owner がこの集合に含まれることを照合する（Fandhe-AI/actions の `docs/crates-release.md` §7.7。`auth: oidc` の `mode: publish` では必須で、空だと dry-run の `release / precheck` も失敗する）。crates.io の owner を変えたら同じ PR で更新する
- **dry-run の `release / precheck`**: `mode: dry-run-only` のときだけ動き、publish ジョブの認証より前の検査を実 cargo で流す（`contents: read` だけ・トークンと environment なし。Fandhe-AI/actions#541・#543）。dry-run の run のジョブは `release / package`・`release / build (ubuntu-latest)`・`release / verify`・`release / precheck` が success、`release / publish` が skipped になる。全件が公開済みの版の dry-run は verify と precheck が失敗する（仕様どおり）
- **権限**: トップレベルは `permissions: {}`。`release` ジョブ（`uses:`）の permissions がそのまま共通側の publish ジョブの権限になる（publish は自分では宣言しない。同設計 §7.5）ため、`auth: oidc` に合わせて `contents: read` と `id-token: write` だけにし、ほかの権限を足さない。`id-token: write` は `release` ジョブにだけ付け、`ref-guard` ジョブ（`permissions: {}`）などほかのジョブには付けない。渡し忘れると共通側の publish ジョブが認証より前に固定文で失敗する
- **`mode: publish` の承認境界**: `ref-guard` ジョブが main 以外の ref からの `mode: publish` を明示的に失敗させ（`release` ジョブは `needs` で待つ）、共通側が `expected_sha` と実行コミットの一致を検査する。publish ジョブは environment `crates-io-release`（required reviewers・deployment branch は main のみ。GitHub 側の設定で、本ワークフロー自体では代替できない）の承認を経る
- **秘密情報**: `release.yml` は secret を渡さない（`secrets:` も `secrets: inherit` も書かない）。公開に使う crates.io のトークンは、共通側の publish ジョブが ID トークンと交換して得る短期トークン（30 分有効）で、公開のステップにだけ入る。org secret `CARGO_REGISTRY_TOKEN` は参照しない（削除と旧トークンの失効は所有者の作業で、Fandhe-AI/actions#422 で扱う）。トークンの値をログ・docs に書かない
- **PR の required status checks（ruleset `main-protection`）には含めない**: `workflow_dispatch` 専用のため PR 上では起動されず、required 化すると当該チェックが永久に pending 化しマージ不能になる
