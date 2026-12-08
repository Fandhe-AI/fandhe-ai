#!/usr/bin/env bash
# イシュー #4922: run_breakdown_train_c3_fixed_t_4833.sh の層 d（逆伝播の段別内訳）だけを回す版。
# - 用途: 層 0/A/B は別途 run_breakdown_train_c3_fixed_t_4833.sh で同じコミットから測り、差 R の分解は summarize_backward_breakdown_c3_4922.py が行う。
# - 使い方: run_backward_breakdown_c3_4922.sh <bin> <outdir> <rev-label> <seq-len>
# - C3_ROUND_GATE=1（既定 OFF。#4839）: 各 round の前後に ps_gate_c3_4833.sh を通し $OUT/gate_rounds.log へ残す。当たれば終了コード 5 で中断（DONE は書かない）。
# - C3_MASK_MODE=add|fill（既定 未設定。未設定ならバイナリへ --mask-mode を渡さない）: マスクの書き方を切り替える（#4971）。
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
MASK_MODE=${C3_MASK_MODE:-}
case "$MASK_MODE" in
  ""|add|fill) ;;
  *) echo "bad mask mode" >&2; exit 2 ;;
esac
LOAD_MAX=3.0
WAIT_MAX=1800
ROUNDS=5
[[ -x "$BIN" ]] || { echo "bin not executable" >&2; exit 2; }
mkdir -p "$OUT"

chip=$(sysctl -n machdep.cpu.brand_string)
[[ "$chip" == "Apple M4" ]] || { echo "chip=$chip (Apple M4 のみ)" >&2; exit 1; }
{ echo "chip=$chip"; sw_vers | tr '\n' ' '; echo; echo "rev=$LABEL"; date -u +%FT%TZ; } >"$OUT/env_info.txt"
[[ -z "$MASK_MODE" ]] || echo "mask_mode=$MASK_MODE" >>"$OUT/env_info.txt"
run_bin() {
  if [[ -n "$MASK_MODE" ]]; then "$BIN" "$@" --mask-mode "$MASK_MODE"; else "$BIN" "$@"; fi
}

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
ROUND_GATE=${C3_ROUND_GATE:-0}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
round_gate() {
  [[ "$ROUND_GATE" == "1" ]] || return 0
  "$HERE/ps_gate_c3_4833.sh" "$OUT/gate_rounds.log" "$1" || { echo "ps gate fired: $1" >&2; exit 5; }
}
snap() {
  # head による SIGPIPE が pipefail で終了扱いにならないよう、診断出力は失敗を無視する。
  { echo "== $1 $(date -u +%T)"; pmset -g therm 2>&1 | head -5; ps -axo pcpu,comm | sort -rn | head -5; } >>"$OUT/side_conditions.log" || true
}

echo "fixed_T=$best" >>"$OUT/calib.log"

r=1
while [[ $r -le $ROUNDS ]]; do
  wait_load
  round_gate "round$r pre"
  snap "round$r pre"
  if [[ $((r % 2)) -eq 1 ]]; then devs="cpu metal"; else devs="metal cpu"; fi
  for dev in $devs; do
    for layer in d; do
      run_bin --device "$dev" --layer "$layer" --seq-len "$best" --steps 60 --warmup 10 --out "$OUT/r${r}_${dev}_${layer}.jsonl"
    done
  done
  snap "round$r post"
  round_gate "round$r post"
  r=$((r + 1))
done
echo "done" >"$OUT/DONE"
