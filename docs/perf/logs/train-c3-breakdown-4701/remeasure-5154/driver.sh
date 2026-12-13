#!/usr/bin/env bash
# #5154 の Mac mini 側の手順（PROCEDURE.txt の 0〜2）。hw-lock を全体で持つ。使い方: driver.sh <new-sha>
# 1 round = new-metal・new-cpu・old-metal・old-cpu・MLX 4 run（奇数 round は順、偶数 round は逆順）。事後ゲートが発火した run は捨てて取り直す。
set -u
export PATH=$HOME/.cargo/bin:$PATH
NEW=$1; OLD=be9a4ffd6; B=$HOME/c3-5154; OUT=$B/out; PY=$HOME/mlx-venv/bin/python; MLX=$HOME/mlx-c3/c3_bench.py
mkdir -p "$OUT/steps" "$OUT/trace" "$OUT/k"; LOG=$OUT/driver.log
SC=$B/$NEW/scripts/bench/framework-compare; export C3_SC=$SC C3_NO_THREAD_ACTIVITY=1
NBIN=$B/$NEW/target/release/examples/c3_train_breakdown; OBIN=$B/$OLD/target/release/examples/c3_train_breakdown
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER="claude-5154-$$"; i=0
while ! mkdir "$LOCK" 2>/dev/null; do i=$((i+1)); [ $i -ge 360 ] && { log "ABORT lock busy"; exit 4; }; sleep 10; done
echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"; log "lock acquired"
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'log signal; exit 9' HUP INT TERM
for s in $NEW $OLD; do
  ( cd "$B/$s" && cargo build --release --locked -p fandhe-ai --example c3_train_breakdown >"$OUT/build-$s.log" 2>&1 ) || { log "ABORT build $s"; exit 7; }
done
{ echo "$(shasum -a 256 "$NBIN" | cut -d' ' -f1)  $NEW"; echo "$(shasum -a 256 "$OBIN" | cut -d' ' -f1)  $OLD"; } >"$OUT/bin-sha256.txt"
[ "$(cut -d' ' -f1 "$OUT/bin-sha256.txt" | sort -u | wc -l | tr -d ' ')" = 2 ] || { log "ABORT bin sha not distinct"; exit 8; }
fail=0
t() { local n=$1; shift; ( cd "$B/$NEW" && cargo "$@" ) >"$OUT/k/$n.log" 2>&1; local rc=$?; log "test $n rc=$rc"; echo "$n rc=$rc" >>"$OUT/k/summary.txt"; [ $rc -eq 0 ] || fail=1; }
t metal_parity test --release --locked -p fandhe-ai-backend-metal --test conv_pool_fused_parity --test embedding_backward_csr_parity -- --include-ignored --test-threads=1
v() { "$NBIN" --device "$1" --layer 0 --seq-len 135 --fused-pool public --verify-fused 60 --out "$OUT/k/verify-$1.jsonl" >"$OUT/k/verify-$1.stdout" 2>&1; local rc=$?; log "verify $1 rc=$rc"; echo "verify-$1 rc=$rc" >>"$OUT/k/summary.txt"; [ $rc -eq 0 ] || fail=1; }
v cpu; v metal
[ $fail -eq 0 ] || { log "CORRECTNESS FAIL -> stop"; exit 10; }
calm() { local i=0 c; while :; do c=$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ {s+=$1} END{print s+0}')
  [ "$(awk -v c="$c" 'BEGIN{print (c<5)?1:0}')" = 1 ] && return 0; i=$((i+1)); [ $i -ge 180 ] && { log "ABORT spotlight"; exit 3; }; sleep 10; done; }
pre() { local i=0; while ! "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "pre $1"; do i=$((i+1)); log "gate fired pre $1"; [ $i -ge 40 ] && { log "ABORT gate"; exit 5; }; sleep 60; done; }
exec_arm() { # arm out
  case $1 in
    new-metal) "$NBIN" --device metal --layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool public --out "$2" ;;
    new-cpu)   "$NBIN" --device cpu   --layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool public --out "$2" ;;
    old-metal) "$OBIN" --device metal --layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool public --out "$2" ;;
    old-cpu)   "$OBIN" --device cpu   --layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool public --out "$2" ;;
    mlx-*)     local x=${1#mlx-}; ( cd "$(dirname "$MLX")" && "$PY" "$MLX" --device "${x%%-*}" --mode "${x#*-}" >"$2" ) ;;
  esac
}
one() { # round arm
  local r=$1 a=$2 try=0 d="$OUT/steps/r$1-$2.jsonl"
  while :; do
    rm -f "$d"; calm; pre "r$r $a"; log "start r$r $a try=$try"
    if exec_arm "$a" "$d" >"$OUT/steps/r$r-$a.stdout" 2>&1 && "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "post r$r $a"; then break; fi
    log "discard r$r $a try=$try"; [ -f "$d" ] && mv "$d" "$OUT/steps/discarded-r$r-$a-$try.jsonl"
    try=$((try+1)); [ $try -ge 3 ] && { log "ABORT retries"; exit 6; }
  done; log "done r$r $a"; }
ARMS="new-metal new-cpu old-metal old-cpu mlx-cpu-step mlx-cpu-step_compile mlx-gpu-step mlx-gpu-step_compile"
REV=""; for a in $ARMS; do REV="$a $REV"; done
for r in 1 2 3 4 5; do if [ $((r%2)) -eq 1 ]; then L=$ARMS; else L=$REV; fi; for a in $L; do one $r $a; done; done
free() { df -g "$HOME" | awk 'NR==2{print $4}'; }
for r in 1 2 3; do for a in a b; do
  [ "$(free)" -ge 10 ] || { log "ABORT disk"; exit 8; }
  calm; log "start trace r$r $a"
  C3_FUSED_POOL=public bash "$B/rec.sh" "$NBIN" "$OUT/trace" "public-add-r$r-$a" 0 add 40 10 >>"$OUT/rec.log" 2>&1 || { log "ABORT trace r$r $a rc=$?"; exit 5; }
done; done
log "ALL DONE"; echo done >"$OUT/ALLDONE"
