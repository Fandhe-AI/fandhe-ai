#!/usr/bin/env bash
# #5063・#5064 の駆動（PROCEDURE.txt の 1〜3）。hw-lock を取り trap で解放する。
# 計測の前後に ps ゲートを通し、事後ゲートが発火したらその run（MLX は round）の値を捨てて取り直す。
set -u
export PATH=$HOME/.cargo/bin:$PATH
H=$HOME; R=$H/c3-5063; OUT=$R/out; PY=$H/mlx-venv/bin/python
REV0=a2fbb2573; REV1=e809fc132; REV2=882c05c79
REVS="$REV0 $REV1 $REV2"
SC=$R/t-$REV2/scripts/bench/framework-compare
LOG=$OUT/driver.log
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$H/work/.fandhe-hw-lock; OWNER="claude-5063-$$"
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
mkdir -p "$OUT"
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
# 事前ゲート: 発火したら静まるまで待つ（まだ測っていないので捨てる値はない）。
gate_pre() {
  local i=0
  while ! "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "pre $1"; do
    i=$((i+1)); log "gate fired at 'pre $1' (wait $i)"; [ $i -ge 40 ] && { log "ABORT gate persistent"; exit 5; }
    sleep 60
  done
}
# 事後ゲート: 発火したら 1 を返し、呼び出し側が直前の値を捨てて取り直す。
gate_post() { "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "post $1" || { log "gate fired at 'post $1' -> discard"; return 1; }; }
spotlight_wait; log "spotlight calm"
run_one() { # rev-index sha mode
  local idx=$1 s=$2 m=$3 d try=0
  while :; do
    d="$OUT/rev$idx-$s-$m-T135"; rm -rf "$d"
    spotlight_wait; gate_pre "rev$idx $m"
    log "start rev$idx $s $m try=$try"
    if C3_ROUND_GATE=1 C3_MASK_MODE=$m "$SC/run_breakdown_train_c3_fixed_t_4833.sh" "$R/t-$s/target/release/examples/c3_train_breakdown" "$d" "rev$idx-$s" 135 >>"$OUT/fc_run.log" 2>&1 \
      && gate_post "rev$idx $m"; then break; fi
    log "discard rev$idx $m try=$try"; mv "$d" "$OUT/discarded-rev$idx-$m-try$try"; try=$((try+1)); [ $try -ge 3 ] && { log "ABORT retries"; exit 6; }
  done
  log "done rev$idx $s $m"
}
run_one 0 $REV0 add; run_one 1 $REV1 add; run_one 2 $REV2 add
run_one 2 $REV2 fill; run_one 1 $REV1 fill; run_one 0 $REV0 fill
MD=$OUT/mlx; mkdir -p "$MD"; cd "$H/mlx-c3"
r=1; try=0
while [ $r -le 5 ]; do
  if [ $((r % 2)) -eq 1 ]; then devs="cpu gpu"; else devs="gpu cpu"; fi
  spotlight_wait; gate_pre "mlx round$r"
  T=$MD/tmp; rm -rf "$T"; mkdir -p "$T"
  for dv in $devs; do for m in step step_compile; do
    "$PY" c3_bench.py --device $dv --mode $m >>"$T/a_${dv}_${m}.jsonl" 2>>"$MD/err.log"
  done; done
  if gate_post "mlx round$r"; then
    for f in "$T"/*.jsonl; do cat "$f" >> "$MD/$(basename "$f")"; done; rm -rf "$T"; r=$((r+1)); try=0
  else
    mv "$T" "$MD/discarded-round$r-try$try"; try=$((try+1)); [ $try -ge 3 ] && { log "ABORT mlx retries"; exit 6; }
  fi
done
log "ALL DONE"; echo done > "$OUT/ALLDONE"
