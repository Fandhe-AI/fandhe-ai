#!/usr/bin/env bash
export PATH=$HOME/.cargo/bin:$PATH
D=$HOME/c3-s2c; mkdir -p $D
LOCK=$HOME/work/.fandhe-hw-lock
GATE=$HOME/c3-yardstick/sc2/ps_gate_allusers.sh
SRC=$HOME/fandhe-ai-proto-e83e85c
MODES=s2_stage1_strict,s2_stage1_strict_nodb,s2_stage1_strict_db1,s2_stage1_strict_dbconc,s2_stage1_strict_dbhost,s2_stage1_strict_db1_pipe,s2_stage1,s2_stage1_pipe
log(){ echo "[$(date -u +%FT%TZ)] $*" | tee -a $D/drive.log; }
got=0
trap '[ $got = 1 ] && { rm -rf "$LOCK"; log "lock released"; }' EXIT
waited=0
while ! mkdir "$LOCK" 2>/dev/null; do
  [ $waited -ge 3600 ] && { log "lock wait timeout"; exit 3; }
  log "lock held by: $(cat $LOCK/owner 2>/dev/null | tr '\n' ' ')"; sleep 30; waited=$((waited+30))
done
got=1
printf 'purpose: bench-runner c3 stage2 proto e83e85cf4 (db variants)\nstart: %s\n' "$(date -u +%FT%TZ)" > $LOCK/owner
log "lock acquired"
cd $SRC || exit 9
# Spotlight 待ち（最大 5 分）
for i in $(seq 1 10); do
  c=$(ps -axo pcpu=,comm= | awk '/mds|mdworker/{s+=$1} END{print s+0}')
  log "spotlight cpu=$c"; [ "${c%.*}" -lt 5 ] && break; sleep 30
done
log "smoke start"
PROTO_C3S2=1 PROTO_C3S2_OUT=$D/smoke.jsonl PROTO_C3S2_MODES=$MODES PROTO_C3S2_MASKS=add,fill PROTO_C3S2_STEPS=10 PROTO_C3S2_WARMUP=2 PROTO_C3S2_XCHECK=1 \
  cargo test -p fandhe-ai-backend-metal --release --lib proto_c3_stage2 -- --ignored --nocapture --test-threads=1 > $D/smoke.log 2>&1
log "smoke rc=$?"
echo SMOKE_DONE > $D/smoke.done
# 続行判定はローカル側が smoke を見て go ファイルを置く
while [ ! -f $D/go ] && [ ! -f $D/stop ]; do sleep 10; done
[ -f $D/stop ] && { log "stop requested"; exit 0; }
good=0; attempt=0
while [ $good -lt 5 ] && [ $attempt -lt 12 ]; do
  attempt=$((attempt+1)); r=$((good+1))
  log "round $r attempt $attempt: pre-gate"
  if ! bash $GATE $D/gate.log pre_r${r}_a${attempt} 30 2>>$D/drive.log; then log "pre-gate STOP -> retry"; sleep 20; continue; fi
  rm -f $D/s2c_r${r}.jsonl
  PROTO_C3S2=1 PROTO_C3S2_OUT=$D/s2c_r${r}.jsonl PROTO_C3S2_MODES=$MODES PROTO_C3S2_MASKS=add,fill PROTO_C3S2_SKIP_REF=1 \
    cargo test -p fandhe-ai-backend-metal --release --lib proto_c3_stage2 -- --ignored --nocapture --test-threads=1 > $D/run_r${r}_a${attempt}.log 2>&1
  rc=$?
  if ! bash $GATE $D/gate.log post_r${r}_a${attempt} 30 2>>$D/drive.log; then log "post-gate STOP -> discard"; mv $D/s2c_r${r}.jsonl $D/discarded_r${r}_a${attempt}.jsonl 2>/dev/null; continue; fi
  if [ $rc -ne 0 ]; then log "run rc=$rc -> abort"; exit 1; fi
  log "round $r OK (attempt $attempt)"; good=$((good+1))
done
log "DONE good=$good attempts=$attempt"
