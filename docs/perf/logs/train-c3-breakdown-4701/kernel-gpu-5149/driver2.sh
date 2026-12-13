#!/usr/bin/env bash
# #5149 の再測定（1 回目のプローブで GPU 時間がブロックごとに 2 つの値に分かれたため）。hw-lock を全体で持つ。
# プローブを休止 100 ms（1 回目と同じ）と休止 0 ms で round ごとに順序を入れ替えて 3 回ずつ記録し、記録なしの public を 3 回走らせる。
set -u
export PATH=$HOME/.cargo/bin:$PATH
B=$HOME/c3-5149; SRC=$B/src; OUT=$B/out2; mkdir -p "$OUT/probe" "$OUT/plain"; LOG=$OUT/driver.log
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
for r in 1 2 3; do
  if [ $((r%2)) -eq 1 ]; then probe 100 "g100-r$r"; probe 0 "g0-r$r"; else probe 0 "g0-r$r"; probe 100 "g100-r$r"; fi
done
for r in 1 2 3; do
  calm; gate "pre plain r$r"
  "$BIN" --device metal --layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool public --out "$OUT/plain/r$r-public.jsonl" >/dev/null 2>&1 || { log "ABORT plain"; exit 5; }
  "$C3_SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "post plain r$r" 10 || log "post gate fired plain r$r (discard)"
done
log "ALL DONE"; echo done >"$OUT/ALLDONE"
