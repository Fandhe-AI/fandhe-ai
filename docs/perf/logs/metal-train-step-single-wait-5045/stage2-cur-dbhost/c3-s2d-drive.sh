#!/usr/bin/env bash
export PATH=$HOME/.cargo/bin:$PATH
D=$HOME/c3-s2d; mkdir -p $D
LOCK=$HOME/work/.fandhe-hw-lock
GATE=$HOME/c3-yardstick/sc2/ps_gate_allusers.sh
SRC=$HOME/fandhe-ai-proto-5d1ca6d
A=s2_cur; B=s2_cur_dbhost; C=s2_stage1_strict_dbhost
ORDERS=("$A,$B,$C" "$C,$B,$A" "$B,$C,$A" "$A,$C,$B" "$C,$A,$B")
log(){ echo "[$(date -u +%FT%TZ)] $*" | tee -a $D/drive.log; }
got=0
trap '[ $got = 1 ] && { rm -rf "$LOCK"; log "lock released"; }' EXIT
waited=0
while ! mkdir "$LOCK" 2>/dev/null; do
  [ $waited -ge 3600 ] && { log "lock wait timeout"; exit 3; }
  log "lock held by: $(cat $LOCK/owner 2>/dev/null | tr '\n' ' ')"; sleep 180; waited=$((waited+180))
done
got=1
printf 'purpose: 段 2 試作 s2_cur_dbhost（Claude）\nstart: %s\n' "$(date -u +%FT%TZ)" > $LOCK/owner
log "lock acquired"
cd $SRC || exit 9
log "smoke build+run"
PROTO_C3S2=1 PROTO_C3S2_OUT=$D/smoke.jsonl PROTO_C3S2_MODES=$A,$B,$C PROTO_C3S2_MASKS=add,fill PROTO_C3S2_STEPS=10 PROTO_C3S2_WARMUP=2 PROTO_C3S2_XCHECK=1 \
  cargo test -p fandhe-ai-backend-metal --release --lib proto_c3_stage2 -- --ignored --nocapture --test-threads=1 > $D/smoke.log 2>&1
log "smoke rc=$?"
# Spotlight 等が静まるまでゲートで待つ（最大 10 回）
for i in $(seq 1 10); do
  if bash $GATE $D/gate.log settle_$i 30 2>>$D/drive.log; then log "settle ok at $i"; break; fi
  log "settle gate STOP $i"; sleep 120
done
fails=0; r=1; attempt=0
while [ $r -le 5 ] && [ $attempt -lt 20 ]; do
  attempt=$((attempt+1))
  log "round $r attempt $attempt order ${ORDERS[$((r-1))]}: pre-gate"
  if ! bash $GATE $D/gate.log pre_r${r}_a${attempt} 30 2>>$D/drive.log; then
    fails=$((fails+1)); log "pre-gate STOP ($fails consecutive)"; [ $fails -ge 3 ] && { log "3 consecutive gate stops -> abort"; exit 4; }; sleep 60; continue; fi
  rm -f $D/s2d_r${r}.jsonl
  PROTO_C3S2=1 PROTO_C3S2_OUT=$D/s2d_r${r}.jsonl PROTO_C3S2_MODES=${ORDERS[$((r-1))]} PROTO_C3S2_MASKS=add,fill PROTO_C3S2_SKIP_REF=1 \
    cargo test -p fandhe-ai-backend-metal --release --lib proto_c3_stage2 -- --ignored --nocapture --test-threads=1 > $D/run_r${r}_a${attempt}.log 2>&1
  rc=$?
  if ! bash $GATE $D/gate.log post_r${r}_a${attempt} 30 2>>$D/drive.log; then
    fails=$((fails+1)); log "post-gate STOP -> discard ($fails consecutive)"; mv $D/s2d_r${r}.jsonl $D/discarded_r${r}_a${attempt}.jsonl 2>/dev/null
    [ $fails -ge 3 ] && { log "3 consecutive gate stops -> abort"; exit 4; }; continue; fi
  [ $rc -ne 0 ] && { log "run rc=$rc -> abort"; exit 1; }
  fails=0; log "round $r OK (attempt $attempt)"; r=$((r+1))
done
log "DONE r=$r attempts=$attempt"
