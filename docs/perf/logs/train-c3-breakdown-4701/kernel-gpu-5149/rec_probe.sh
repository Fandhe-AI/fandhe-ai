#!/usr/bin/env bash
# #5149: kernel_probe_5149 を Metal System Trace で 1 回記録し、表を XML で export して匿名化・gzip する。
# run_gpu_trace_c3_4972.sh と同じ作り（ps ゲート・TMPDIR の隔離・.trace は EXIT で削除）で、起動するのがプローブである点だけが違う。
# 使い方: rec_probe.sh <probe-bin> <outdir> <label>。PROBE_GAP_MS・PROBE_PREHEAT があればプローブへ渡す。環境変数 C3_SC に ps_gate_c3_4833.sh のあるディレクトリを渡す。
set -euo pipefail
BIN=${1:?bin}; OUT=${2:?outdir}; LABEL=${3:?label}
for v in "$BIN" "$OUT"; do
  case "$v" in /*) ;; *) echo "path must be absolute" >&2; exit 2 ;; esac
  case "$v" in *[\"\'\\]*|*$'\n'*) echo "bad path" >&2; exit 2 ;; esac
done
case "$LABEL" in *[!A-Za-z0-9._-]*|""|.|..) echo "bad label" >&2; exit 2 ;; esac
[[ -x "$BIN" ]] || { echo "bin not executable" >&2; exit 2; }
DEV=/Applications/Xcode.app/Contents/Developer
HERE=${C3_SC:?}
RUN="$OUT/$LABEL"
if [[ -e "$RUN" || -L "$RUN" ]]; then echo "run dir already exists: $RUN" >&2; exit 2; fi
mkdir -p "$OUT"; mkdir "$RUN"
TRACE="$RUN/rec.trace"
XT=$(mktemp -d "${TMPDIR:-/tmp}/c3xt5149.XXXXXX")
cleanup() { rm -rf "$TRACE"; rm -rf "$XT"; }
trap cleanup EXIT
me=$(id -un); host=$(hostname -s); cname=$(scutil --get ComputerName 2>/dev/null || true)
esc() { printf '%s' "$1" | sed -e 's/[][\.*^$+?(){}|#/\\]/\\&/g'; }
sed_args=(-e "s#/Users/[^/ \"]+#<home>#g")
[[ -z "$me" ]] || sed_args+=(-e "s#$(esc "$me")#<user>#g")
[[ -z "$host" ]] || sed_args+=(-e "s#$(esc "$host")#<host>#g")
[[ -z "$cname" ]] || sed_args+=(-e "s#$(esc "$cname")#<host>#g")
anon() { sed -E "${sed_args[@]}"; }
"$HERE/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "pre:$LABEL" 10 || { echo "ps gate fired (pre)" >&2; exit 5; }
TMPDIR="$XT" DEVELOPER_DIR="$DEV" xcrun xctrace record --template 'Metal System Trace' \
  --time-limit 120s --output "$TRACE" ${PROBE_GAP_MS:+--env "PROBE_GAP_MS=$PROBE_GAP_MS"} ${PROBE_PREHEAT:+--env "PROBE_PREHEAT=$PROBE_PREHEAT"} --launch -- "$BIN" >"$RUN/record.log" 2>&1 || true
anon <"$RUN/record.log" >"$RUN/record.log.anon"; mv "$RUN/record.log.anon" "$RUN/record.log"
"$HERE/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "post:$LABEL" 10 || { echo "ps gate fired (post)" >&2; exit 5; }
for s in metal-application-command-buffer-submissions metal-gpu-intervals metal-command-buffer-completed; do
  DEVELOPER_DIR="$DEV" xcrun xctrace export --input "$TRACE" \
    --xpath "/trace-toc/run[@number=\"1\"]/data/table[@schema=\"$s\"]" 2>"$RUN/export_$s.err" \
    | anon | gzip -9 >"$RUN/$s.xml.gz"
done
# 表の一覧（dispatch 単位の表があるかの確認用）。スキーマ名だけを残す。
DEVELOPER_DIR="$DEV" xcrun xctrace export --input "$TRACE" --toc 2>/dev/null \
  | grep -oE 'schema="[A-Za-z0-9_-]+"' | sort -u >"$RUN/toc_schemas.txt" || true
cat "$RUN"/export_*.err 2>/dev/null | anon >"$RUN/export.err.log" || true
rm -f "$RUN"/export_*.err
echo "done $LABEL"
