#!/usr/bin/env bash
# イシュー #4972: c3_train_breakdown を Metal System Trace（+ Thread Activity）で 1 回記録し、
# 必要な表だけを XML で export して匿名化・gzip する（macOS・bash 3.2 互換）。
# - 使い方: run_gpu_trace_c3_4972.sh <bin> <outdir> <label> <layer> <mode|none> <steps> <warmup>
# - xctrace は DEVELOPER_DIR をこのコマンド内の環境変数だけで渡す（xcode-select は変更しない）。
# - 前後に ps_gate_c3_4833.sh を通す。当たれば終了コード 5（trace は消す）。
# - .trace バンドルは未匿名のバイナリのため、成否を問わず EXIT trap で削除する。
# - 環境変数: C3_NO_THREAD_ACTIVITY=1（Thread Activity なし）・C3_EXTRA_TABLES（export する表を足す）。
set -euo pipefail

BIN=${1:?bin}
OUT=${2:?outdir}
LABEL=${3:?label}
LAYER=${4:?layer}
MODE=${5:?mode}
STEPS=${6:?steps}
WARMUP=${7:?warmup}
for v in "$BIN" "$OUT"; do
  case "$v" in
    /*) ;;
    *) echo "path must be absolute" >&2; exit 2 ;;
  esac
  case "$v" in
    *[\"\'\\]*|*$'\n'*) echo "bad path" >&2; exit 2 ;;
  esac
done
case "$LABEL" in *[!A-Za-z0-9._-]*|""|.|..) echo "bad label" >&2; exit 2 ;; esac
case "$LAYER" in 0|a|d) ;; *) echo "bad layer" >&2; exit 2 ;; esac
case "$MODE" in add|fill|none) ;; *) echo "bad mode" >&2; exit 2 ;; esac
case "$STEPS$WARMUP" in *[!0-9]*|"") echo "bad steps" >&2; exit 2 ;; esac
[[ -x "$BIN" ]] || { echo "bin not executable" >&2; exit 2; }

DEV=/Applications/Xcode.app/Contents/Developer
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RUN="$OUT/$LABEL"
# RUN は新規ディレクトリとして排他的に作る（既存パス・シンボリックリンクは trap 登録前に拒否し、
# 今回作っていないデータを EXIT trap が消さないようにする）。
if [[ -e "$RUN" || -L "$RUN" ]]; then echo "run dir already exists: $RUN" >&2; exit 2; fi
mkdir -p "$OUT"
mkdir "$RUN"
TRACE="$RUN/rec.trace"
# xctrace は記録のたびに数 GB の instruments*.ktrace を TMPDIR へ残すため、この記録専用の一時ディレクトリを
# TMPDIR として渡し、成否を問わず丸ごと消す（ほかの Instruments 記録の一時ファイルには触れない）。
XT=$(mktemp -d "${TMPDIR:-/tmp}/c3xt4972.XXXXXX")
cleanup() {
  rm -rf "$TRACE"
  rm -rf "$XT"
}
trap cleanup EXIT

me=$(id -un)
host=$(hostname -s)
cname=$(scutil --get ComputerName 2>/dev/null || true)
# 固定文字列として置換するため、ERE のメタ文字と区切り文字 # をエスケープして -e に渡す。
esc() { printf '%s' "$1" | sed -e 's/[][\.*^$+?(){}|#/\\]/\\&/g'; }
sed_args=(-e "s#/Users/[^/ \"]+#<home>#g")
[[ -z "$me" ]] || sed_args+=(-e "s#$(esc "$me")#<user>#g")
[[ -z "$host" ]] || sed_args+=(-e "s#$(esc "$host")#<host>#g")
[[ -z "$cname" ]] || sed_args+=(-e "s#$(esc "$cname")#<host>#g")
anon() { sed -E "${sed_args[@]}"; }

"$HERE/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "pre:$LABEL" 10 || { echo "ps gate fired (pre)" >&2; exit 5; }

args=(--device metal --layer "$LAYER" --seq-len 135 --steps "$STEPS" --warmup "$WARMUP" --out "$RUN/example.jsonl")
[[ "$MODE" == "none" ]] || args+=(--mask-mode "$MODE")

# C3_NO_THREAD_ACTIVITY=1: Thread Activity を足さず（観測負荷の切り分け用）、thread-state も export しない。
instr=(--instrument 'Thread Activity')
tables="metal-application-command-buffer-submissions metal-gpu-intervals metal-command-buffer-completed thread-state"
if [[ "${C3_NO_THREAD_ACTIVITY:-0}" == "1" ]]; then
  instr=()
  tables="metal-application-command-buffer-submissions metal-gpu-intervals metal-command-buffer-completed"
fi
# C3_EXTRA_TABLES: 既定の表に足して export する表名（空白区切り。#4989 はラベルを持つ metal-application-encoders-list を足す）。
# 表名と同じく英数字・- ・_ だけを許す。
case "${C3_EXTRA_TABLES:-}" in *[!A-Za-z0-9_\ -]*) echo "bad extra tables" >&2; exit 2 ;; esac
tables="$tables ${C3_EXTRA_TABLES:-}"
TMPDIR="$XT" DEVELOPER_DIR="$DEV" xcrun xctrace record --template 'Metal System Trace' ${instr[@]+"${instr[@]}"} \
  --time-limit 120s --output "$TRACE" --launch -- "$BIN" "${args[@]}" >"$RUN/record.log" 2>&1 || true
anon <"$RUN/record.log" >"$RUN/record.log.anon"
mv "$RUN/record.log.anon" "$RUN/record.log"

"$HERE/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "post:$LABEL" 10 || { echo "ps gate fired (post)" >&2; exit 5; }

for s in $tables; do
  case "$s" in *[!A-Za-z0-9_-]*) exit 2 ;; esac
  DEVELOPER_DIR="$DEV" xcrun xctrace export --input "$TRACE" \
    --xpath "/trace-toc/run[@number=\"1\"]/data/table[@schema=\"$s\"]" 2>"$RUN/export_$s.err" \
    | anon | gzip -9 >"$RUN/$s.xml.gz"
done
{ echo "chip=$(sysctl -n machdep.cpu.brand_string)"; sw_vers | tr '\n' ' '; echo
  DEVELOPER_DIR="$DEV" xcrun xctrace version; echo "layer=$LAYER mode=$MODE steps=$STEPS warmup=$WARMUP"
  date -u +%FT%TZ; } 2>&1 | anon >"$RUN/env_info.txt"
cat "$RUN"/export_*.err 2>/dev/null | anon >"$RUN/export.err.log" || true
rm -f "$RUN"/export_*.err
echo "done $LABEL"
