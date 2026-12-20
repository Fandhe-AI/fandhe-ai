#!/usr/bin/env bash
# #5288 の Mac mini 側の駆動（PROCEDURE.txt の 3.）。型は ../replay-kernels-5282/driver.sh。
# 使い方: driver.sh <作業先> verify        --verify-replay 60 を 8 腕（plain・split × base・p3・p4・p3p4）で流す
#         driver.sh <作業先> round <1..5>  その round の 8 腕の trace（腕の順は round ごとの固定表）
#         driver.sh <作業先> aggregate      集計して out/aggregate.txt へ
# - 前提: <作業先>/src に展開済み・build.sh の完了（<作業先>/bin/{plain,split}）。
# - 呼び出しごとに hw-lock（$HOME/work/.fandhe-hw-lock。owner claude-5288）を取る。ほかの owner が持っていれば待つ（消さない）。
set -u
export PATH=$HOME/.cargo/bin:$PATH
B=$1; MODE=${2:-}; ROUND=${3:-0}
S=$B/src; HERE=$S/docs/perf/logs/train-c3-breakdown-4701/proto-bwd-kernels-5288; SC=$S/scripts/bench/framework-compare
OUT=$B/out; mkdir -p "$OUT/k" "$OUT/trace"; LOG=$OUT/driver.log
PYA=$HERE/kernels_5288.py; G2=$HOME/c3-yardstick/sc2/ps_gate_allusers.sh
export C3_SC=$SC C3_NO_THREAD_ACTIVITY=1 C3_EXTRA_TABLES=metal-application-encoders-list C3_FUSED_POOL=public
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
if [ "$MODE" = aggregate ]; then
  python3 -I "$PYA" aggregate "$OUT" >"$OUT/aggregate.txt" 2>&1 || { log "ABORT aggregate"; exit 7; }
  log "aggregate done"; exit 0
fi
LOCK=$HOME/work/.fandhe-hw-lock; OWNER=claude-5288; i=0
while ! mkdir "$LOCK" 2>/dev/null; do
  i=$((i+1)); [ $i -ge 720 ] && { log "ABORT lock busy"; exit 4; }; sleep 10
done
echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"; log "lock acquired mode=$MODE round=$ROUND"
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'log signal; exit 9' HUP INT TERM

# 腕 = <b|s>-<変種>。b は plain バイナリ、s は split バイナリ。変種 base は引数を渡さない（出力不変の既定）。
binof() { case $1 in b-*) echo "$B/bin/plain/c3_train_breakdown" ;; s-*) echo "$B/bin/split/c3_train_breakdown" ;; esac; }
varof() { echo "${1#*-}"; }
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
START=$(date -u +%s); MAX_ELAPSED=14400
elapsed_check() { [ $(( $(date -u +%s) - START )) -le $MAX_ELAPSED ] || { log "ABORT elapsed"; exit 11; }; }

v() { # 腕。事後ゲートが発火したら捨てて取り直す（最大 3 回）。
  local arm=$1 var try=0 rc pass
  local extra
  extra=()
  var=$(varof "$arm"); [ "$var" = base ] || extra=(--replay-bwd-kernel "$var")
  while :; do
    elapsed_check; calm; pre "verify $arm"
    ( ulimit -n 4096; "$(binof "$arm")" --device metal --layer 0 --seq-len 135 --fused-pool public "${FLAGS[@]}" ${extra[@]+"${extra[@]}"} --verify-replay 60 --out "$OUT/k/verify-replay-$arm.jsonl" >"$OUT/k/verify-replay-$arm.stdout" 2>&1 ); rc=$?
    pass=false; tail -n 1 "$OUT/k/verify-replay-$arm.jsonl" | grep -q '"kind":"verify_replay".*"pass":true' && pass=true
    if gates "post verify $arm"; then break; fi
    log "post gate fired verify $arm try=$try"; try=$((try+1)); [ $try -ge 3 ] && { log "ABORT verify retries $arm"; exit 5; }
  done
  log "verify $arm rc=$rc pass=$pass"; { [ $rc -eq 0 ] && [ $pass = true ]; } || fail=1; }

trace_one() { # 腕 ラベル
  local arm=$1 lab=$2 try=0 var
  var=$(varof "$arm")
  while :; do
    elapsed_check; [ "$(free)" -ge 10 ] || { log "ABORT disk"; exit 8; }
    calm; pre "trace $lab"; log "start trace $lab try=$try"
    if ( ulimit -n 4096; export C3_REPLAY=on C3_REPLAY_LOWERING=b C3_REPLAY_PREFETCH=l2 C3_REPLAY_WAIT=spin
         if [ "$var" = base ]; then unset C3_REPLAY_BWD_KERNEL; else export C3_REPLAY_BWD_KERNEL=$var; fi
         bash "$B/rec.sh" "$(binof "$arm")" "$OUT/trace" "$lab" 0 add 80 10 ) >>"$OUT/rec.log" 2>&1 && gates "post trace $lab"; then
      python3 -I "$PYA" extract "$OUT/trace/$lab" >>"$OUT/rec.log" 2>&1 || { log "ABORT extract $lab"; exit 5; }
      rm -f "$OUT/trace/$lab"/*.xml.gz; log "done trace $lab"; return 0
    fi
    log "discard trace $lab try=$try"; mkdir -p "$OUT/trace-discarded"; [ -d "$OUT/trace/$lab" ] && mv "$OUT/trace/$lab" "$OUT/trace-discarded/$lab-$try"
    try=$((try+1)); [ $try -ge 3 ] && { log "ABORT trace retries $lab"; exit 5; }
  done; }

# 腕の順は round ごとに替える固定表（8 腕を 2 つずつ回し、5 round 目は逆順）。
order() { case $1 in
  1) echo "b-base b-p3 b-p4 b-p3p4 s-base s-p3 s-p4 s-p3p4";;
  2) echo "b-p4 b-p3p4 s-base s-p3 s-p4 s-p3p4 b-base b-p3";;
  3) echo "s-base s-p3 s-p4 s-p3p4 b-base b-p3 b-p4 b-p3p4";;
  4) echo "s-p4 s-p3p4 b-base b-p3 b-p4 b-p3p4 s-base s-p3";;
  5) echo "s-p3p4 s-p4 s-p3 s-base b-p3p4 b-p4 b-p3 b-base";;
  *) return 1;; esac; }

case $MODE in
  verify)
    fail=0
    for a in b-base b-p3 b-p4 b-p3p4 s-base s-p3 s-p4 s-p3p4; do v "$a"; done
    [ $fail -eq 0 ] || { log "CORRECTNESS FAIL -> stop"; exit 10; }
    log "VERIFY DONE" ;;
  round)
    ord=$(order "$ROUND") || { log "ABORT bad round"; exit 2; }
    for a in $ord; do trace_one "$a" "$a-r$ROUND"; done
    log "ROUND $ROUND DONE" ;;
  *) log "ABORT bad mode"; exit 2 ;;
esac
