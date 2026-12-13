#!/usr/bin/env bash
set -u
export PATH=$HOME/.cargo/bin:$PATH
B=$HOME/c3-5060; SRC=$B/src; OUT=$B/out; mkdir -p "$OUT/trace" "$OUT/plain"; LOG=$OUT/driver.log
export C3_SC=$SRC/scripts/bench/framework-compare C3_NO_THREAD_ACTIVITY=1
BIN=$SRC/target/release/examples/c3_train_breakdown
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER="claude-5060-$$"; i=0
while ! mkdir "$LOCK" 2>/dev/null; do i=$((i+1)); [ $i -ge 360 ] && { log "ABORT lock busy"; exit 4; }; sleep 10; done
echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"; log "lock acquired"
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'log signal; exit 9' HUP INT TERM
cd "$SRC" && cargo build --release --locked -p fandhe-ai --example c3_train_breakdown >"$OUT/build.log" 2>&1 || { log "ABORT build"; exit 7; }
log "built $(shasum -a 256 "$BIN" | cut -d' ' -f1)"
calm() { local i=0 c; while :; do c=$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ {s+=$1} END{print s+0}')
  [ "$(awk -v c="$c" 'BEGIN{print (c<5)?1:0}')" = 1 ] && return 0; i=$((i+1)); [ $i -ge 180 ] && { log "ABORT spotlight"; exit 3; }; sleep 10; done; }
free() { df -g "$HOME" | awk 'NR==2{print $4}'; }
for r in 1 2 3; do for a in public-a off-a off-b public-b; do
  [ "$(free)" -ge 10 ] || { log "ABORT disk"; exit 8; }
  calm; log "start trace r$r $a"
  C3_FUSED_POOL=${a%-*} bash "$B/rec.sh" "$BIN" "$OUT/trace" "${a%-*}-add-r$r-${a#*-}" 0 add 40 10 >>"$OUT/rec.log" 2>&1 || { log "ABORT trace r$r $a rc=$?"; exit 5; }
done; done
for r in 1 2 3; do for a in public off; do
  calm; "$C3_SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "pre plain r$r $a" || { log "ABORT gate"; exit 5; }
  "$BIN" --device metal --layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool $a --out "$OUT/plain/r$r-$a.jsonl" >/dev/null 2>&1 || { log "ABORT plain"; exit 5; }
  "$C3_SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "post plain r$r $a" || { log "ABORT gate"; exit 5; }
done; done
log "ALL DONE"
