#!/usr/bin/env bash
# イシュー #4990: cmdbuf_fixed_cost を 1 プロセス記録する（macOS・bash 3.2 互換）。
# - 使い方: run_cmdbuf_fixed_cost_4990.sh <bin> <outdir> <label> <plain|trace> <round> [--probe-empty]
# - 前提: 前後に ps_gate_c3_4833.sh を通す（当たれば終了コード 5）。xctrace は DEVELOPER_DIR をコマンド内の
#   環境変数だけで渡す。.trace は成否を問わず削除し、XML は匿名化して gzip する（run_gpu_trace_c3_4972.sh と同方針）。
set -euo pipefail

BIN=${1:?bin}
OUT=${2:?outdir}
LABEL=${3:?label}
MODE=${4:?mode}
ROUND=${5:?round}
PROBE=${6:-}
for v in "$BIN" "$OUT"; do
  case "$v" in /*) ;; *) echo "path must be absolute" >&2; exit 2 ;; esac
  case "$v" in *[\"\'\\]*|*$'\n'*) echo "bad path" >&2; exit 2 ;; esac
done
case "$LABEL" in *[!A-Za-z0-9._-]*|""|.|..) echo "bad label" >&2; exit 2 ;; esac
case "$MODE" in plain|trace) ;; *) echo "bad mode" >&2; exit 2 ;; esac
case "$ROUND" in *[!0-9]*|""|0) echo "bad round" >&2; exit 2 ;; esac
case "$PROBE" in ""|--probe-empty) ;; *) echo "bad arg" >&2; exit 2 ;; esac
[[ -x "$BIN" ]] || { echo "bin not executable" >&2; exit 2; }

DEV=/Applications/Xcode.app/Contents/Developer
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RUN="$OUT/$LABEL"
if [[ -e "$RUN" || -L "$RUN" ]]; then echo "run dir already exists: $RUN" >&2; exit 2; fi
mkdir -p "$OUT"
mkdir "$RUN"
TRACE="$RUN/rec.trace"
XT=$(mktemp -d "${TMPDIR:-/tmp}/cbfc4990.XXXXXX")
cleanup() { rm -rf "$TRACE" "$XT"; }
trap cleanup EXIT

me=$(id -un)
host=$(hostname -s)
cname=$(scutil --get ComputerName 2>/dev/null || true)
esc() { printf '%s' "$1" | sed -e 's/[][\.*^$+?(){}|#/\\]/\\&/g'; }
sed_args=(-e "s#/Users/[^/ \"]+#<home>#g")
[[ -z "$me" ]] || sed_args+=(-e "s#$(esc "$me")#<user>#g")
[[ -z "$host" ]] || sed_args+=(-e "s#$(esc "$host")#<host>#g")
[[ -z "$cname" ]] || sed_args+=(-e "s#$(esc "$cname")#<host>#g")
anon() { sed -E "${sed_args[@]}"; }

"$HERE/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "pre:$LABEL" 10 || { echo "ps gate fired (pre)" >&2; exit 5; }

args=(--round="$ROUND" --out="$RUN/cbs.jsonl")
[[ -z "$PROBE" ]] || args+=("$PROBE")

if [[ "$MODE" == "plain" ]]; then
  "$BIN" "${args[@]}" >"$RUN/record.log" 2>&1 || { anon <"$RUN/record.log" >&2; exit 3; }
else
  TMPDIR="$XT" DEVELOPER_DIR="$DEV" xcrun xctrace record --template 'Metal System Trace' \
    --time-limit 120s --output "$TRACE" --launch -- "$BIN" "${args[@]}" >"$RUN/record.log" 2>&1 || true
fi
anon <"$RUN/record.log" >"$RUN/record.log.anon"
mv "$RUN/record.log.anon" "$RUN/record.log"

"$HERE/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "post:$LABEL" 10 || { echo "ps gate fired (post)" >&2; exit 5; }

if [[ "$MODE" == "trace" ]]; then
  for s in metal-application-command-buffer-submissions metal-gpu-intervals metal-command-buffer-completed; do
    DEVELOPER_DIR="$DEV" xcrun xctrace export --input "$TRACE" \
      --xpath "/trace-toc/run[@number=\"1\"]/data/table[@schema=\"$s\"]" 2>"$RUN/export_$s.err" \
      | anon | gzip -9 >"$RUN/$s.xml.gz"
  done
  cat "$RUN"/export_*.err 2>/dev/null | anon >"$RUN/export.err.log" || true
  rm -f "$RUN"/export_*.err
fi
anon <"$RUN/cbs.jsonl" | gzip -9 >"$RUN/cbs.jsonl.gz"
rm -f "$RUN/cbs.jsonl"
{ echo "chip=$(sysctl -n machdep.cpu.brand_string)"; sw_vers | tr '\n' ' '; echo
  DEVELOPER_DIR="$DEV" xcrun xctrace version; echo "mode=$MODE round=$ROUND probe=${PROBE:-no}"
  date -u +%FT%TZ; } 2>&1 | anon >"$RUN/env_info.txt"
echo "done $LABEL"
