#!/usr/bin/env bash
# 参考測定（判定に使わない）: 融合 on の fandhe-ai と MLX を同じ回に交互に測る。あわせて CPU・on の層 a・d を取る。
# 順序: 奇数 round は fandhe-ai → MLX、偶数 round は MLX → fandhe-ai。round の前後に ps ゲートを通す。
set -u
H=$HOME; R=$H/c3-stage0; OUT=$R/out6; mkdir -p "$OUT/breakdown"
MAIN=fcb0bf7bf; BIN=$R/$MAIN/target/release/examples/c3_train_breakdown
SC=$R/$MAIN/scripts/bench/framework-compare; LOG=$OUT/driver.log
PY=$H/mlx-venv/bin/python; BENCH=$H/mlx-c3/c3_bench.py
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$H/work/.fandhe-hw-lock; OWNER="claude-stage0-ref-$$"; i=0
while ! mkdir "$LOCK" 2>/dev/null; do i=$((i+1)); [ $i -ge 180 ] && { log "ABORT lock busy"; exit 4; }; sleep 10; done
echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"; log "lock acquired"
release() { if [ "$(cut -d' ' -f1 $LOCK/owner 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'exit 9' HUP INT TERM
gate() { "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "$1"; }
fa() { for d in cpu metal; do "$BIN" --device $d --layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool on --out "$OUT/r$1-$d-on.jsonl" >/dev/null 2>>"$OUT/err.log" || return 1; done; }
mlx() { for d in cpu gpu; do for m in step step_compile; do "$PY" "$BENCH" --device $d --mode $m >"$OUT/r$1-mlx-$d-$m.jsonl" 2>>"$OUT/err.log" || return 1; done; done; }
bd() { for l in a d; do "$BIN" --device cpu --layer $l --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool on --out "$OUT/breakdown/r$1-cpu-$l-on.jsonl" >/dev/null 2>>"$OUT/err.log" || return 1; done; }
for r in 1 2 3 4 5; do
  t=0
  while :; do
    w=0; until gate "pre r$r"; do w=$((w+1)); log "gate fired pre r$r"; [ $w -ge 30 ] && { log "ABORT gate"; exit 5; }; sleep 60; done
    rm -f "$OUT"/r$r-*.jsonl "$OUT"/breakdown/r$r-*.jsonl; log "start r$r try=$t"
    if [ $((r%2)) -eq 1 ]; then fa $r && mlx $r && bd $r; else mlx $r && fa $r && bd $r; fi; rc=$?
    [ $rc -eq 0 ] || { log "ABORT run failed r$r"; exit 6; }
    gate "post r$r" && break
    log "gate fired post r$r -> discard"; t=$((t+1)); [ $t -ge 3 ] && { log "ABORT retries"; exit 6; }
  done
  log "done r$r"
done
log "ALL DONE"; echo done >"$OUT/ALLDONE"
