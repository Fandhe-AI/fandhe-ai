#!/usr/bin/env bash
export PATH=$HOME/.cargo/bin:$PATH
cd ~/fandhe-ai-proto-32035b8 || exit 9
D=$HOME/c3-s2
GATE=$HOME/c3-yardstick/sc2/ps_gate_allusers.sh
good=0; attempt=0
while [ $good -lt 5 ] && [ $attempt -lt 12 ]; do
  attempt=$((attempt+1)); r=$((good+1))
  echo "[$(date -u +%T)] round $r attempt $attempt: pre-gate" | tee -a $D/drive.log
  if ! bash $GATE $D/gate.log pre_r${r}_a${attempt} 30 2>>$D/drive.log; then echo "pre-gate STOP -> retry (discard)" | tee -a $D/drive.log; sleep 20; continue; fi
  rm -f $D/s2_r${r}.jsonl
  PROTO_C3S2=1 PROTO_C3S2_OUT=$D/s2_r${r}.jsonl PROTO_C3S2_MODES=s2_cur,s2_stage1_strict,s2_stage1,s2_stage1_pipe PROTO_C3S2_MASKS=add,fill PROTO_C3S2_SKIP_REF=1 \
    cargo test -p fandhe-ai-backend-metal --release --lib proto_c3_stage2 -- --ignored --nocapture --test-threads=1 > $D/run_r${r}_a${attempt}.log 2>&1
  rc=$?
  if ! bash $GATE $D/gate.log post_r${r}_a${attempt} 30 2>>$D/drive.log; then echo "post-gate STOP -> discard round $r attempt $attempt" | tee -a $D/drive.log; mv $D/s2_r${r}.jsonl $D/discarded_r${r}_a${attempt}.jsonl 2>/dev/null; continue; fi
  if [ $rc -ne 0 ]; then echo "run rc=$rc -> abort" | tee -a $D/drive.log; exit 1; fi
  echo "round $r OK (attempt $attempt)" | tee -a $D/drive.log
  good=$((good+1))
done
echo "DONE good=$good attempts=$attempt $(date -u +%FT%TZ)" | tee -a $D/drive.log
