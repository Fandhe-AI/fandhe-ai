#!/usr/bin/env bash
#
# self-hosted runner の逆戻り防止を fail-closed で検査する呼び出し面（イシュー #472）。
# `.github/workflows/` の全ジョブは runs-on: ubuntu-latest が前提
# （.claude/rules/ci.md「runner（GitHub ホステッド既定）」節。軽量の job の `runs-on` と
# ai-review wrapper の gate / preflight / post_feedback だけは単独の `gha-light-public` 可）で、
# self-hosted の再導入を
# 機械的に検知する。契約検査パターン（scripts/check-forbidden-deps.sh と同じ: 単一ソースの
# スクリプト + scripts/testdata/ fixture + self-test + ci.yml ジョブと Makefile の共用）に従う。
#
# 検査本体は scripts/check-workflow-runner-policy.py（python3 標準ライブラリのみ・自前 YAML
# サブセットパーサー）。grep/パターン照合ではなく実 YAML パーサーを採るのは、テキスト照合では
# YAML 表記トリック（エスケープ済みキー `"runs-on"`・複数行 double-quoted キー・フローマッピング
# 内キー・明示キー `?`・引用文字列内 `#` によるコメント切り捨て誤動作等）で迂回できるため。
# デコード後の構造を検査すれば表記揺れはパーサーが正規化し、構造的に遮断できる。
# PyYAML 等の外部依存は使わない（依存の追加はユーザー承認必須〈deps-policy.md〉であり、
# 「ubuntu-latest 標準搭載」前提は fail-closed の趣旨に反する）。
# 検査方針（許容形リスト = 標準 GitHub ホステッドランナーの安定ラベルの明示 allowlist
# 〈ALLOWED_RUNNER_VALUES。`-latest` ラベルとバージョン固定ラベルの固定集合〉との完全一致・
# runs-on / runner-label / runner / post-feedback-runner / post-feedback-runner-label /
# gate-runner を対象・ai-review の例外の扱い・`gha-light-public` の許可〈承認済み 2026-12-09・
# 2026-12-10。`.github/workflows/` 配下の `runs-on` と、`ai-review.yml` の post-feedback-runner /
# gate-runner に限る〉）の詳細は
# .py 冒頭を参照。
#
# 呼び出し元:
#   - .github/workflows/ci.yml の runner-policy ジョブ（self-test → check の順で呼ぶ）
#   - Makefile の runner-policy ターゲット（CI と同一判定をローカル再現）
#
# サブコマンド:
#   check      .github/workflows/ 配下の *.yml・*.yaml を対象に runner 宣言を検査する
#   self-test  scripts/testdata/ の固定 fixture に対しポジティブ（clean は pass）・
#              ネガティブ（違反・トリック fixture は fail）判定を行い、検査ロジック自体の
#              退行を検出する（受け入れ条件「self-hosted 再導入で CI が fail する」の機械検証）
#
# fail-closed の前提: python3 が利用不可の場合は検査をスキップせず失敗させる
# （GitHub ホステッドランナー〈ubuntu-latest〉には標準搭載。外部パッケージの導入は一切不要）。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECKER="${SCRIPT_DIR}/check-workflow-runner-policy.py"

usage() {
  echo "usage: $0 {check|self-test}" >&2
  exit 2
}

# fail-closed: 検査本体の実行手段が無い場合、スキップして成功にせず失敗させる。
ensure_python() {
  if ! command -v python3 >/dev/null 2>&1; then
    echo "::error::python3 が見つかりません。runner 契約検査は実行できないため失敗とします（fail-closed）。python3 を導入してください。" >&2
    return 1
  fi
  if [ ! -f "${CHECKER}" ]; then
    echo "::error::検査本体（${CHECKER}）が見つかりません（fail-closed）" >&2
    return 1
  fi
}

check() {
  python3 "${CHECKER}" check
}

self_test() {
  local testdata="${SCRIPT_DIR}/testdata"
  # ポジティブ fixture: 許容形リスト（標準ホステッドランナーの明示 allowlist
  # 〈ALLOWED_RUNNER_VALUES〉のいずれかとの完全一致）のみで構成され pass すること
  # （コメント内の self-hosted 言及・引用文字列内の `#` を誤検出しないことの検証を
  # 兼ねる）。
  local clean_fixtures=(
    "${testdata}/workflow-runner-clean.yml"
    # ai-review wrapper の post-feedback-runner / gate-runner に限る gha-light-public
    "${testdata}/runner-light-public/ok/.github/workflows/ai-review.yml"
    # .github/workflows/ 配下の workflow の runs-on に限る単独の gha-light-public（軽量の job）
    "${testdata}/runner-light-public/ok-runs-on/.github/workflows/lightweight.yml"
  )
  # ネガティブ fixture: いずれも fail すること。素直な違反（forbidden）・許容形外
  # （unknown: larger runner・ブロックシーケンス・式展開）に加え、YAML 表記トリックによる
  # 迂回（trick-*。キー重複による禁止宣言の後勝ち上書き〈trick-duplicate-*〉を含む）と
  # YAML パース不能（invalid: fail-closed の検証）を含む。
  local violation_fixtures=(
    "${testdata}/workflow-runner-forbidden.yml"
    "${testdata}/workflow-runner-unknown.yml"
    "${testdata}/workflow-runner-trick-escaped-key.yml"
    "${testdata}/workflow-runner-trick-flow-mapping.yml"
    "${testdata}/workflow-runner-trick-multiline-key.yml"
    "${testdata}/workflow-runner-trick-comment-in-string.yml"
    "${testdata}/workflow-runner-trick-duplicate-block-key.yml"
    "${testdata}/workflow-runner-trick-duplicate-flow-key.yml"
    "${testdata}/workflow-runner-trick-duplicate-quoted-key.yml"
    "${testdata}/workflow-runner-invalid.yml"
    # gha-light-public（ai-review wrapper の gate / preflight / post_feedback 用は承認済み
    # 2026-12-09、軽量の job 用は 2026-12-10）の許容形は次の 2 つだけ: .github/workflows/ 配下の
    # workflow の runs-on（単独の文字列の完全一致）と、.github/workflows/ai-review.yml の
    # post-feedback-runner / gate-runner。それ以外のキー・値（配列・式展開・前方一致の別ラベル・
    # private 用の gha-light）・ファイル・パスはすべて違反（fail-closed）。
    "${testdata}/workflow-runner-light-public-other-file.yml"
    "${testdata}/runner-light-public/not-workflows-dir/ai-review.yml"
    "${testdata}/runner-light-public/runs-on-array/.github/workflows/ci.yml"
    "${testdata}/runner-light-public/runs-on-single-array/.github/workflows/ci.yml"
    "${testdata}/runner-light-public/runs-on-expression/.github/workflows/ci.yml"
    "${testdata}/runner-light-public/runs-on-prefix/.github/workflows/ci.yml"
    "${testdata}/runner-light-public/runs-on-private-label/.github/workflows/ci.yml"
    "${testdata}/runner-light-public/runs-on-with-self-hosted/.github/workflows/ci.yml"
    "${testdata}/runner-light-public/not-workflows-dir-runs-on/ci.yml"
    "${testdata}/runner-light-public/wrapper-keys-in-ci/.github/workflows/post-feedback.yml"
    "${testdata}/runner-light-public/runner-label-in-ci/.github/workflows/ci.yml"
    "${testdata}/runner-light-public/runner/.github/workflows/ai-review.yml"
    "${testdata}/runner-light-public/runner-label/.github/workflows/ai-review.yml"
    "${testdata}/runner-light-public/post-feedback-label/.github/workflows/ai-review.yml"
    "${testdata}/runner-light-public/gate-runner-bad-value/.github/workflows/ai-review.yml"
  )
  local failed=0
  local f

  for f in "${clean_fixtures[@]}" "${violation_fixtures[@]}"; do
    if [ ! -f "${f}" ]; then
      echo "NG: self-test fixture が見つかりません（${f}）" >&2
      return 1
    fi
  done

  for f in "${clean_fixtures[@]}"; do
    if python3 "${CHECKER}" check-file "${f}" >/dev/null; then
      echo "self-test OK: ${f#"${testdata}"/} は pass する"
    else
      echo "self-test NG: ${f#"${testdata}"/} が誤って fail した（検査ロジックが誤検出している）" >&2
      failed=1
    fi
  done

  for f in "${violation_fixtures[@]}"; do
    if python3 "${CHECKER}" check-file "${f}" >/dev/null 2>&1; then
      echo "self-test NG: ${f#"${testdata}"/} が誤って pass した（検査ロジックが退行している）" >&2
      failed=1
    else
      echo "self-test OK: ${f#"${testdata}"/} は fail する"
    fi
  done

  if [ "${failed}" -ne 0 ]; then
    return 1
  fi
  echo "OK: self-test すべて pass"
}

main() {
  local subcommand="${1:-}"
  case "${subcommand}" in
    check)
      ensure_python
      check
      ;;
    self-test)
      ensure_python
      self_test
      ;;
    *)
      usage
      ;;
  esac
}

main "$@"
