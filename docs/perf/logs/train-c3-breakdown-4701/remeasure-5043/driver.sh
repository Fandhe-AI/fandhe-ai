#!/usr/bin/env bash
# #5043 の駆動（PROCEDURE.txt の 1〜3）。hw-lock を取り trap で解放する。
set -u
export PATH=$HOME/.cargo/bin:$PATH
H=$HOME; R=$H/c3-5043; OUT=$R/out; PY=$H/mlx-venv/bin/python
REVS="b2b4d631b d66d69ef7 93beee77d"
SC=$R/t-93beee77d/scripts/bench/framework-compare
LOG=$OUT/driver.log
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$H/work/.fandhe-hw-lock; OWNER="claude-5043-$$"
acquire() {
  local i=0
  while ! mkdir "$LOCK" 2>/dev/null; do
    i=$((i+1)); [ $i -ge 180 ] && { log "ABORT lock busy: $(cat $LOCK/owner 2>/dev/null)"; exit 4; }
    log "lock busy owner=$(cat $LOCK/owner 2>/dev/null) wait"; sleep 10
  done
  echo "$OWNER" > "$LOCK/owner"; log "lock acquired $OWNER"
}
release() { if [ "$(cat $LOCK/owner 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT
trap 'log "signal -> exit"; exit 9' HUP INT TERM
acquire
for s in $REVS; do
  log "build $s"
  ( cd "$R/t-$s" && cargo build --release -p fandhe-ai --example c3_train_breakdown >>"$OUT/build-$s.log" 2>&1 ) || { log "ABORT build $s"; exit 7; }
  shasum -a 256 "$R/t-$s/target/release/examples/c3_train_breakdown" | awk '{print $1}' | tee -a "$OUT/bin-sha256.txt"
done
[ "$(sort -u "$OUT/bin-sha256.txt" | wc -l | tr -d ' ')" = 3 ] || { log "ABORT bin sha not distinct"; exit 8; }
spotlight_wait() {
  local i=0 c
  while :; do
    c=$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ {s+=$1} END{print s+0}')
    [ "$(awk -v c="$c" 'BEGIN{print (c<5)?1:0}')" = 1 ] && return 0
    i=$((i+1)); [ $i -ge 180 ] && { log "ABORT spotlight"; exit 3; }
    sleep 10
  done
}
gate_wait() {
  local i=0
  while ! "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "$1"; do
    i=$((i+1)); log "gate fired at '$1' (wait $i)"; [ $i -ge 40 ] && { log "ABORT gate persistent"; exit 5; }
    sleep 60
  done
}
spotlight_wait; log "spotlight calm"
run_one() { # rev-index sha mode
  local idx=$1 s=$2 m=$3 d try=0
  while :; do
    d="$OUT/rev$idx-$s-$m-T135"; rm -rf "$d"
    spotlight_wait; gate_wait "pre rev$idx $m"
    log "start rev$idx $s $m try=$try"
    if C3_ROUND_GATE=1 C3_MASK_MODE=$m "$SC/run_breakdown_train_c3_fixed_t_4833.sh" "$R/t-$s/target/release/examples/c3_train_breakdown" "$d" "rev$idx-$s" 135 >>"$OUT/fc_run.log" 2>&1; then break; fi
    log "gate fired in rev$idx $m -> discard"; mv "$d" "$OUT/discarded-rev$idx-$m-try$try"; try=$((try+1)); [ $try -ge 3 ] && { log "ABORT retries"; exit 6; }
  done
  gate_wait "post rev$idx $m"; log "done rev$idx $s $m"
}
run_one 0 b2b4d631b add; run_one 1 d66d69ef7 add; run_one 2 93beee77d add
run_one 2 93beee77d fill; run_one 1 d66d69ef7 fill; run_one 0 b2b4d631b fill
MD=$OUT/mlx; mkdir -p "$MD"; cd "$H/mlx-c3"
r=1
while [ $r -le 5 ]; do
  if [ $((r % 2)) -eq 1 ]; then devs="cpu gpu"; else devs="gpu cpu"; fi
  spotlight_wait; gate_wait "pre mlx round$r"
  for dv in $devs; do for m in step step_compile; do
    "$PY" c3_bench.py --device $dv --mode $m >>"$MD/a_${dv}_${m}.jsonl" 2>>"$MD/err.log"
  done; done
  gate_wait "post mlx round$r"; r=$((r+1))
done
log "ALL DONE"; echo done > "$OUT/ALLDONE"
