#!/usr/bin/env bash
# #5282 の Mac mini 側の駆動（PROCEDURE.txt の 3.）。型は ../replay-wait-spin/driver.sh（#5269）。
# 使い方: driver.sh <作業先> sanity   動作確認（値は使わない）。verify 4 本と各腕の trace 1 本
#         driver.sh <作業先> full     本計測（verify 4 本・5 round × 3 腕の trace・集計）
# - 前提: <作業先>/src に git archive の展開と build.sh の完了（<作業先>/bin/{base,split,xdiag}）。
# - hw-lock（$HOME/work/.fandhe-hw-lock。owner claude-5282）を全体で 1 回持つ。ほかの owner が持っていれば待つ（消さない）。
set -u
export PATH=$HOME/.cargo/bin:$PATH
B=$1; MODE=${2:-full}
S=$B/src; HERE=$S/docs/perf/logs/train-c3-breakdown-4701/replay-kernels-5282; SC=$S/scripts/bench/framework-compare
OUT=$B/out-$MODE; mkdir -p "$OUT/k" "$OUT/trace"; LOG=$OUT/driver.log
PYA=$HERE/kernels_5282.py; G2=$HOME/c3-yardstick/sc2/ps_gate_allusers.sh
export C3_SC=$SC C3_NO_THREAD_ACTIVITY=1 C3_EXTRA_TABLES=metal-application-encoders-list C3_FUSED_POOL=public
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER=claude-5282; i=0
while ! mkdir "$LOCK" 2>/dev/null; do
  i=$((i+1)); [ $i -ge 360 ] && { log "ABORT lock busy"; exit 4; }; sleep 10
done
echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"; log "lock acquired mode=$MODE"
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'log signal; exit 9' HUP INT TERM

# 腕ごとのバイナリ。xdiag の trace は環境変数を確実に渡すため、exec するだけの薄い wrapper を使う。
mkdir -p "$B/bin/xdiag-cycle"
printf '#!/bin/sh\nC3_5282_EXTRA=cycle exec "%s/bin/xdiag/c3_train_breakdown" "$@"\n' "$B" >"$B/bin/xdiag-cycle/c3_train_breakdown"
chmod +x "$B/bin/xdiag-cycle/c3_train_breakdown"
binof() { case $1 in base|split) echo "$B/bin/$1/c3_train_breakdown" ;; xdiag) echo "$B/bin/xdiag-cycle/c3_train_breakdown" ;; esac; }
FLAGS=(--replay on --replay-lowering b --replay-prefetch l2 --replay-wait spin)
cp "$SC/run_gpu_trace_c3_4972.sh" "$B/rec.sh" && patch "$B/rec.sh" <"$HERE/rec.sh.patch" >/dev/null || { log "ABORT patch rec.sh"; exit 7; }
{ echo "$(shasum -a 256 "$B/rec.sh" | cut -d' ' -f1)  rec.sh"
  echo "$(shasum -a 256 "$SC/ps_gate_c3_4833.sh" | cut -d' ' -f1)  ps_gate_c3_4833.sh (repo)"
  echo "$(shasum -a 256 "$G2" | cut -d' ' -f1)  ps_gate_allusers.sh (local)"; } >"$OUT/gate-sha256.txt"

calm() { local i=0 c; while :; do c=$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ {s+=$1} END{print s+0}')
  [ "$(awk -v c="$c" 'BEGIN{print (c<5)?1:0}')" = 1 ] && return 0; i=$((i+1)); [ $i -ge 180 ] && { log "ABORT spotlight"; exit 3; }; sleep 10; done; }
gates() { "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "$1" && "$G2" "$OUT/gate_outer2.log" "$1" 10; }
pre() { local i=0; while ! gates "pre $1"; do i=$((i+1)); log "gate fired pre $1"; [ $i -ge 40 ] && { log "ABORT gate"; exit 5; }; sleep 60; done; }
free() { df -g "$HOME" | awk 'NR==2{print $4}'; }
START=$(date -u +%s); MAX_ELAPSED=36000
elapsed_check() { [ $(( $(date -u +%s) - START )) -le $MAX_ELAPSED ] || { log "ABORT elapsed"; exit 11; }; }

# 0. 正しさ（verify 4 本）。xdiag-cycle は追加 dispatch ありのバイナリ（値は変わらない）。
fail=0
v() { # 名前 バイナリ 環境。事後ゲートが発火したら捨てて取り直す（最大 3 回）。bit 一致の成否は負荷に依らないが、規則どおり取り直す。
  local n=$1 bin=$2 e=$3 try=0 rc pass
  while :; do
    elapsed_check; calm; pre "verify $n"
    ( ulimit -n 4096; env $e "$bin" --device metal --layer 0 --seq-len 135 --fused-pool public "${FLAGS[@]}" --verify-replay 60 --out "$OUT/k/verify-replay-$n.jsonl" >"$OUT/k/verify-replay-$n.stdout" 2>&1 ); rc=$?
    pass=false; tail -n 1 "$OUT/k/verify-replay-$n.jsonl" | grep -q '"kind":"verify_replay".*"pass":true' && pass=true
    if gates "post verify $n"; then break; fi
    log "post gate fired verify $n try=$try"; try=$((try+1)); [ $try -ge 3 ] && { log "ABORT verify retries $n"; exit 5; }
  done
  log "verify $n rc=$rc pass=$pass"; { [ $rc -eq 0 ] && [ $pass = true ]; } || fail=1; }
v base "$B/bin/base/c3_train_breakdown" "X=1"
v split "$B/bin/split/c3_train_breakdown" "X=1"
v xdiag "$B/bin/xdiag/c3_train_breakdown" "X=1"
v xdiag-cycle "$B/bin/xdiag/c3_train_breakdown" "C3_5282_EXTRA=cycle"
[ $fail -eq 0 ] || { log "CORRECTNESS FAIL -> stop"; exit 10; }

trace_one() { # 腕 ラベル
  local arm=$1 lab=$2 try=0
  while :; do
    elapsed_check; [ "$(free)" -ge 10 ] || { log "ABORT disk"; exit 8; }
    calm; pre "trace $lab"; log "start trace $lab try=$try"
    if ( ulimit -n 4096; export C3_REPLAY=on C3_REPLAY_LOWERING=b C3_REPLAY_PREFETCH=l2 C3_REPLAY_WAIT=spin
         bash "$B/rec.sh" "$(binof "$arm")" "$OUT/trace" "$lab" 0 add 80 10 ) >>"$OUT/rec.log" 2>&1 && gates "post trace $lab"; then
      python3 -I "$PYA" extract "$OUT/trace/$lab" >>"$OUT/rec.log" 2>&1 || { log "ABORT extract $lab"; exit 5; }
      rm -f "$OUT/trace/$lab"/*.xml.gz; log "done trace $lab"; return 0
    fi
    log "discard trace $lab try=$try"; mkdir -p "$OUT/trace-discarded"; [ -d "$OUT/trace/$lab" ] && mv "$OUT/trace/$lab" "$OUT/trace-discarded/$lab-$try"
    try=$((try+1)); [ $try -ge 3 ] && { log "ABORT trace retries $lab"; exit 5; }
  done; }

if [ "$MODE" = sanity ]; then
  for a in base split xdiag; do trace_one "$a" "$a-r0"; done
  log "SANITY DONE"; echo done >"$OUT/ALLDONE"; exit 0
fi

# 1. 5 round × 3 腕。腕の順は round ごとに替える固定表。
order() { case $1 in
  1) echo "base split xdiag";; 2) echo "split xdiag base";; 3) echo "xdiag base split";;
  4) echo "xdiag split base";; 5) echo "split base xdiag";; esac; }
for r in 1 2 3 4 5; do for a in $(order "$r"); do trace_one "$a" "$a-r$r"; done; done
python3 -I "$PYA" aggregate "$OUT" >"$OUT/aggregate.txt" 2>&1 || { log "ABORT aggregate"; exit 7; }
log "ALL DONE"; echo done >"$OUT/ALLDONE"
