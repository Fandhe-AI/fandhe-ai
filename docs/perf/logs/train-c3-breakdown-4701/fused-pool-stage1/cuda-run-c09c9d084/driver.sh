#!/usr/bin/env bash
# 融合 Op 段 1（#5130）の CUDA の測定。規則は fused-pool-stage1/RULE.txt。同じバイナリの off／public を 5 round 交互に流す。
# 使い方: dgx-driver.sh <sha>。hw-lock を全体で 1 回取り、各 run の前後に load1・compute-apps のゲートを通す。
set -u
export PATH=$HOME/.cargo/bin:$PATH
SHA=$1; R=$HOME/c3-stage1; SRC=$R/$SHA/src; OUT=$R/$SHA/out; mkdir -p "$OUT/cuda" "$OUT/k"; LOG=$OUT/driver.log; G=$OUT/gate.log
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER="claude-stage1-cuda-$$"; mkdir -p "$HOME/work"
i=0; until mkdir "$LOCK" 2>/dev/null; do i=$((i+1)); [ $i -ge 360 ] && { log "ABORT lock busy"; exit 4; }; sleep 10; done
echo "$OWNER $(date -u +%FT%TZ)" > "$LOCK/owner"; log "lock acquired"
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK"; log "lock released"; fi; }
trap release EXIT; trap 'exit 9' HUP INT TERM
cd "$SRC" || exit 2
cargo test --release -p fandhe-ai --test conv1d_relu_masked_max_facade -- --include-ignored --test-threads=1 >"$OUT/k/facade_cuda.log" 2>&1 || { log "ABORT facade test"; exit 10; }
log "test facade_cuda rc=0"
cargo build --release -p fandhe-ai --example c3_train_breakdown >"$OUT/build-$SHA.log" 2>&1 || { log "ABORT build"; exit 7; }
BIN=$SRC/target/release/examples/c3_train_breakdown
echo "$(sha256sum "$BIN" | cut -d' ' -f1)  $SHA/c3_train_breakdown" >"$OUT/bin-sha256.txt"
probe() { local l a; l=$(cut -d' ' -f1 /proc/loadavg); a=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . )
  echo "$(date -u +%FT%TZ) $1 load1=$l compute_apps=$a" >>"$G"; [ "$a" = 0 ] && awk -v l="$l" -v m="$2" 'BEGIN{exit !(l<m)}'; }
pre() { local i=0; until probe "pre $1" 1.0; do i=$((i+1)); [ $i -ge 90 ] && { log "ABORT gate"; exit 5; }; sleep 20; done; }
"$BIN" --device cuda --layer 0 --seq-len 135 --fused-pool public --verify-fused 60 --verify-expect fallback --out "$OUT/k/verify-cuda.jsonl" >"$OUT/k/verify-cuda.stdout" 2>&1 || { log "ABORT verify"; exit 8; }
log "verify cuda rc=0"
one() { local t=0 d="$OUT/cuda/r$1-$2.jsonl"; while :; do
  rm -f "$d"; pre "r$1 $2"; log "start r$1 $2 try=$t"
  # 事後は自分の負荷が load1 に残るため上限を緩め、他の GPU ジョブだけを見る（段 0 と同じ）。
  if "$BIN" --device cuda --layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool "$2" --out "$d" >"$OUT/cuda/r$1-$2.stdout" 2>&1 && probe "post r$1 $2" 20; then log "done r$1 $2"; return; fi
  t=$((t+1)); log "discard r$1 $2"; [ $t -ge 3 ] && { log "ABORT retries"; exit 6; }; done; }
for r in 1 2 3 4 5; do if [ $((r%2)) = 1 ]; then one $r off; one $r public; else one $r public; one $r off; fi; done
log "ALL DONE"; echo done >"$OUT/ALLDONE"
