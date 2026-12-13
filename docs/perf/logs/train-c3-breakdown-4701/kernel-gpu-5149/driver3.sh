#!/usr/bin/env bash
# #5149 の 3 回目: 休止 0 ms・先に順伝播 k=7 を 1500 回流して GPU のクロックを上げてから測る（2 回目は休止 0 ms でも前半のブロックのクロックが低かった）。
# プローブを 3 回記録する。記録なしの step は 2 回目で済んでいるので走らせない。
set -u
export PATH=$HOME/.cargo/bin:$PATH
B=$HOME/c3-5149; SRC=$B/src; OUT=$B/out3; mkdir -p "$OUT/probe" "$OUT/plain"; LOG=$OUT/driver.log
export C3_SC=$SRC/scripts/bench/framework-compare
BIN=$SRC/target/release/examples/c3_train_breakdown
PROBE=$SRC/target/release/examples/kernel_probe_5149
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER="claude-5149-$$"; i=0
while ! mkdir "$LOCK" 2>/dev/null; do i=$((i+1)); [ $i -ge 1080 ] && { log "ABORT lock busy"; exit 4; }; sleep 10; done
echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"; log "lock acquired"
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'log signal; exit 9' HUP INT TERM
cd "$SRC" && cargo build --release --locked -p fandhe-ai-backend-metal --example kernel_probe_5149 >"$OUT/build-probe.log" 2>&1 || { log "ABORT build probe"; exit 7; }
log "probe $(shasum -a 256 "$PROBE" | cut -d' ' -f1) bin $(shasum -a 256 "$BIN" | cut -d' ' -f1)"
calm() { local i=0 c; while :; do c=$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ {s+=$1} END{print s+0}')
  [ "$(awk -v c="$c" 'BEGIN{print (c<5)?1:0}')" = 1 ] && return 0; i=$((i+1)); [ $i -ge 180 ] && { log "ABORT spotlight"; exit 3; }; sleep 10; done; }
gate() { local i=0; while ! "$C3_SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "$1" 10; do i=$((i+1)); log "gate fired $1"; [ $i -ge 60 ] && { log "ABORT gate"; exit 5; }; sleep 30; done; }
probe() { local g=$1 l=$2 i=0; calm; gate "pre-outer $l"
  while ! PROBE_GAP_MS=$g bash "$B/rec_probe.sh" "$PROBE" "$OUT/probe" "$l" >>"$OUT/rec.log" 2>&1; do
    i=$((i+1)); log "probe $l failed (gate?)"; rm -rf "$OUT/probe/$l"; [ $i -ge 10 ] && { log "ABORT probe $l"; exit 5; }; sleep 60; done
  log "done probe $l"; }
for r in 1 2 3; do PROBE_PREHEAT=1500 probe 0 "g0p-r$r"; done
log "ALL DONE"; echo done >"$OUT/ALLDONE"
