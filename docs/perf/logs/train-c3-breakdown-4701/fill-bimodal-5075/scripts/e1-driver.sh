#!/usr/bin/env bash
# #5075: CPU・mask fill・系列長 135 の step を、a2fbb2573（前）と e809fc132（後）で同じ回に交互に測る。
# 層 0 と層 a を 5 round。奇数 round は前→後、偶数 round は後→前。各 run の前後に ps ゲートを通し、hw-lock を全体で持つ。
set -u
export PATH=$HOME/.cargo/bin:$PATH
R=$HOME/c3-5075; OUT=$R/out; mkdir -p "$OUT"; LOG=$OUT/driver.log; GATE=$R/ps_gate_c3_4833.sh
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER="claude-5075-$$"; i=0
while ! mkdir "$LOCK" 2>/dev/null; do i=$((i+1)); [ $i -ge 360 ] && { log "ABORT lock busy"; exit 4; }; sleep 10; done
echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"; log "lock acquired"
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'log signal; exit 9' HUP INT TERM
for s in a2fbb2573 e809fc132; do ( cd "$R/$s" && cargo build --release -p fandhe-ai --example c3_train_breakdown >"$OUT/build-$s.log" 2>&1 ) || { log "ABORT build $s"; exit 7; }
  echo "$(shasum -a 256 "$R/$s/target/release/examples/c3_train_breakdown" | cut -d' ' -f1)  $s/c3_train_breakdown" >>"$OUT/bin-sha256.txt"; done
log "build done"
calm() { local i=0 c; while :; do c=$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ {s+=$1} END{print s+0}')
  [ "$(awk -v c="$c" 'BEGIN{print (c<5)?1:0}')" = 1 ] && return 0; i=$((i+1)); [ $i -ge 180 ] && { log "ABORT spotlight"; exit 3; }; sleep 10; done; }
pre() { local i=0; while ! "$GATE" "$OUT/gate_outer.log" "pre $1"; do i=$((i+1)); log "gate fired pre $1"; [ $i -ge 40 ] && { log "ABORT gate"; exit 5; }; sleep 60; done; }
one() { local l=$1 r=$2 s=$3 t=0 d="$OUT/$1-r$2-$3.jsonl"; while :; do
  rm -f "$d"; calm; pre "$l r$r $s"; log "start $l r$r $s try=$t"
  if "$R/$s/target/release/examples/c3_train_breakdown" --device cpu --layer "$l" --seq-len 135 --steps 60 --warmup 10 --mask-mode fill --out "$d" >/dev/null 2>>"$OUT/err.log" && "$GATE" "$OUT/gate_outer.log" "post $l r$r $s"; then break; fi
  t=$((t+1)); log "discard $l r$r $s"; [ $t -ge 3 ] && { log "ABORT retries"; exit 6; }; done; log "done $l r$r $s"; }
for r in 1 2 3 4 5; do for l in 0 a; do
  if [ $((r%2)) -eq 1 ]; then one $l $r a2fbb2573; one $l $r e809fc132; else one $l $r e809fc132; one $l $r a2fbb2573; fi; done; done
log "ALL DONE"; echo done >"$OUT/ALLDONE"
