#!/usr/bin/env bash
# イシュー #4833: run_breakdown_train_c3_4701.sh の系列長を固定した版（系列長の選定〈RULE 2〉だけを省く）。
# - 用途: 改善後に RULE 2 の選ぶ T が変わったとき、改善前と同じ T で比べる。
# - 使い方: run_breakdown_train_c3_fixed_t_4833.sh <bin> <outdir> <rev-label> <seq-len>
# - round・負荷ゲート・順序の入れ替え・warmup 10・計測 60 step は元のランナーと同じ。bash 3.2 互換。
set -euo pipefail

BIN=${1:?bin}
OUT=${2:?outdir}
LABEL=${3:?label}
best=${4:?seq-len}
case "$best" in
  *[!0-9]*) echo "bad seq-len" >&2; exit 2 ;;
esac
case "$LABEL" in
  *[!A-Za-z0-9._-]*) echo "bad label" >&2; exit 2 ;;
esac
LOAD_MAX=3.0
WAIT_MAX=1800
ROUNDS=5
[[ -x "$BIN" ]] || { echo "bin not executable" >&2; exit 2; }
mkdir -p "$OUT"

chip=$(sysctl -n machdep.cpu.brand_string)
[[ "$chip" == "Apple M4" ]] || { echo "chip=$chip (Apple M4 のみ)" >&2; exit 1; }
{ echo "chip=$chip"; sw_vers | tr '\n' ' '; echo; echo "rev=$LABEL"; date -u +%FT%TZ; } >"$OUT/env_info.txt"

load1() { sysctl -n vm.loadavg | awk '{print $2}'; }
wait_load() {
  local waited=0 l
  while :; do
    l=$(load1)
    if [[ $(awk -v l="$l" -v m="$LOAD_MAX" 'BEGIN{print (l<m)?1:0}') == 1 ]]; then
      echo "load1=$l waited=${waited}s" >>"$OUT/load_gate.log"
      return 0
    fi
    if [[ $waited -ge $WAIT_MAX ]]; then
      echo "load gate timeout load1=$l" >>"$OUT/load_gate.log"
      exit 3
    fi
    sleep 30
    waited=$((waited + 30))
  done
}
snap() {
  # head による SIGPIPE が pipefail で終了扱いにならないよう、診断出力は失敗を無視する。
  { echo "== $1 $(date -u +%T)"; pmset -g therm 2>&1 | head -5; ps -axo pcpu,comm | sort -rn | head -5; } >>"$OUT/side_conditions.log" || true
}

echo "fixed_T=$best" >>"$OUT/calib.log"

r=1
while [[ $r -le $ROUNDS ]]; do
  wait_load
  snap "round$r pre"
  if [[ $((r % 2)) -eq 1 ]]; then devs="cpu metal"; else devs="metal cpu"; fi
  for dev in $devs; do
    for layer in 0 a b; do
      "$BIN" --device "$dev" --layer "$layer" --seq-len "$best" --steps 60 --warmup 10 --out "$OUT/r${r}_${dev}_${layer}.jsonl"
    done
  done
  snap "round$r post"
  r=$((r + 1))
done
echo "done" >"$OUT/DONE"
