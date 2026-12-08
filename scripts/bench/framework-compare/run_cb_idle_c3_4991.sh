#!/usr/bin/env bash
# run_cb_idle_c3_4991.sh: 既存ログから cb-idle-4991 の per_cb.tsv・fixed.txt・summary.txt・corr.txt を再生成する。
# - 前提: リポジトリ内のどこからでも実行できる（先頭でルートへ移動）。新しい計測はしない。
# - 出力: docs/perf/logs/train-c3-breakdown-4701/cb-idle-4991/
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
D=docs/perf/logs/train-c3-breakdown-4701
O=$D/cb-idle-4991
S=scripts/bench/framework-compare/summarize_cb_idle_c3_4991.py
join() { local IFS=,; echo "$*"; }
b_add=$(join "$D"/label-trace-4989/ab/add-B-r*)
b_fill=$(join "$D"/label-trace-4989/ab/fill-B-r*)
a_add=$(join "$D"/label-trace-4989/ab/add-A-r*)
a_fill=$(join "$D"/label-trace-4989/ab/fill-A-r*)
p_add=$(join "$D"/gpu-trace-4972/plain/P0-add-r*)
p_fill=$(join "$D"/gpu-trace-4972/plain/P0-fill-r*)
py() { python3 -I -B "$S" "$@"; }
py percb 10 "add-B=$b_add" "fill-B=$b_fill" "add-A=$a_add" "fill-A=$a_fill" \
  "add-P0=$p_add" "fill-P0=$p_fill" >"$O/per_cb.tsv"
py fixed "$D/cmdbuf-fixed-cost-4990" >"$O/fixed.txt"
py explain 10 "$D/cmdbuf-fixed-cost-4990" "add-B=$b_add" "fill-B=$b_fill" \
  "ref:add-A=$a_add" "ref:fill-A=$a_fill" "ref:add-P0=$p_add" "ref:fill-P0=$p_fill" >"$O/summary.txt"
py corr 10 "add-B=$b_add" "fill-B=$b_fill" >"$O/corr.txt"
