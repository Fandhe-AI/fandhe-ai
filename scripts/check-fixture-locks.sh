#!/usr/bin/env bash
# crates/ 配下の独立 crate（空 [workspace] で切り離したテスト fixture）の Cargo.lock が、
# path 依存先の workspace クレートの現行 version と一致しているかを検査する。
#
# これらの lock はルートの `--locked` ビルドの対象外で、fixture のテストも一時コピーで
# `--locked` なしの cargo を走らせるため、workspace.version を上げても古い version 行が
# 残ったまま気付けない。ここではコミット済みの manifest をその場で `cargo metadata --locked`
# で解決し、lock を書き換えずに版ずれだけを検知する。
#
# 是正: 案内された manifest に対し
#   cargo metadata --manifest-path <manifest> --format-version 1 > /dev/null
# を実行し、再生成された Cargo.lock（path 依存の version 行だけが動く）をコミットする。
# 手順の正は docs/crates-io-publishing-order.md §4。
#
# 呼び出し元: .github/workflows/ci.yml の deps-forbidden ジョブ、scripts/ci-checks.sh deps-forbidden
# usage: check-fixture-locks.sh（引数なし）
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./lib.sh
source "${DIR}/lib.sh"
reject_args "$(basename "$0")" "$@"

# git 管理下の lock だけを対象にする（ローカルの target/ 等に生じた写しを拾わない）。
locks="$(git ls-files -- 'crates/**/Cargo.lock')"
[ -n "${locks}" ] || die "crates/ 配下に独立 crate の Cargo.lock が見つからない（fixture の移動・削除なら本スクリプトの対象も見直す）"

status=0
while IFS= read -r lock; do
  manifest="$(dirname "${lock}")/Cargo.toml"
  log "検査: ${manifest}"
  if ! cargo metadata --locked --manifest-path "${manifest}" --format-version 1 >/dev/null; then
    echo "::error file=${lock}::${lock} が path 依存先の workspace クレートの version とずれている。'cargo metadata --manifest-path ${manifest} --format-version 1 > /dev/null' で再生成してコミットする（docs/crates-io-publishing-order.md §4）"
    status=1
  fi
done <<<"${locks}"
exit "${status}"
