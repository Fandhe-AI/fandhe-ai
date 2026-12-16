#!/usr/bin/env bash
# #5182 の Mac mini 側の駆動（PROCEDURE.txt の 0〜2）。remeasure-5154/driver.sh の型。使い方: driver.sh <sha>
# - 前提: $HOME/c3-5182/<sha> に git archive で展開済み、$HOME/c3-5182/rec.sh.patch を置いてある。
# - hw-lock（$HOME/work/.fandhe-hw-lock）を全体で持つ。owner が claude-i5182 のときだけ引き継ぐ。ほかの owner は待つ。
# - 1 round = eager-metal・replay-metal・cpu・MLX 4 run（奇数 round は順、偶数 round は逆順）。
# - 事後ゲートが発火した run は捨てて取り直す（最大 3 回）。UTC の暦日が変わったら中断する。
set -u
export PATH=$HOME/.cargo/bin:$PATH
SHA=$1; B=$HOME/c3-5182; OUT=$B/out; PY=$HOME/mlx-venv/bin/python; MLX=$HOME/mlx-c3/c3_bench.py
mkdir -p "$OUT/steps" "$OUT/trace" "$OUT/k"; LOG=$OUT/driver.log
SC=$B/$SHA/scripts/bench/framework-compare; export C3_SC=$SC C3_NO_THREAD_ACTIVITY=1
BIN=$B/$SHA/target/release/examples/c3_train_breakdown
G2=$HOME/c3-yardstick/sc2/ps_gate_allusers.sh
START_DAY=$(date -u +%F)
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
day_check() { [ "$(date -u +%F)" = "$START_DAY" ] || { log "ABORT UTC day changed"; exit 11; }; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER="claude-5182-$$"; i=0
while ! mkdir "$LOCK" 2>/dev/null; do
  cur=$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)
  if [ "$cur" = "claude-i5182" ]; then echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"; log "lock taken over from claude-i5182"; break; fi
  i=$((i+1)); [ $i -ge 360 ] && { log "ABORT lock busy"; exit 4; }; sleep 10
done
[ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ] || { echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"; }
log "lock acquired start_day=$START_DAY"
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'log signal; exit 9' HUP INT TERM

( cd "$B/$SHA" && cargo build --release --locked -p fandhe-ai --example c3_train_breakdown >"$OUT/build.log" 2>&1 ) || { log "ABORT build"; exit 7; }
cp "$SC/run_gpu_trace_c3_4972.sh" "$B/rec.sh" && patch "$B/rec.sh" <"$B/rec.sh.patch" >/dev/null || { log "ABORT patch rec.sh"; exit 7; }
{ echo "$(shasum -a 256 "$BIN" | cut -d' ' -f1)  c3_train_breakdown $SHA"
  echo "$(shasum -a 256 "$B/rec.sh" | cut -d' ' -f1)  rec.sh (run_gpu_trace_c3_4972.sh + rec.sh.patch)"
  echo "$(shasum -a 256 "$B/rec.sh.patch" | cut -d' ' -f1)  rec.sh.patch"
  echo "$(shasum -a 256 "$SC/ps_gate_c3_4833.sh" | cut -d' ' -f1)  ps_gate_c3_4833.sh (repo)"
  echo "$(shasum -a 256 "$G2" | cut -d' ' -f1)  ps_gate_allusers.sh (local)"; } >"$OUT/bin-sha256.txt"

fail=0
t() { local n=$1; shift; ( cd "$B/$SHA" && cargo "$@" ) >"$OUT/k/$n.log" 2>&1; local rc=$?; log "test $n rc=$rc"; echo "$n rc=$rc" >>"$OUT/k/summary.txt"; [ $rc -eq 0 ] || fail=1; }
REPLAY_C3_METAL_OUT=$OUT/k/replay_c3_metal t replay_c3_metal test --release --locked -p fandhe-ai --test replay_c3_metal -- --ignored --test-threads=1
v() { "$BIN" --device "$1" --layer 0 --seq-len 135 --fused-pool public --replay on --verify-replay 60 --out "$OUT/k/verify-replay-$1.jsonl" >"$OUT/k/verify-replay-$1.stdout" 2>&1; local rc=$?
  local pass=false; tail -n 1 "$OUT/k/verify-replay-$1.jsonl" | grep -q '"kind":"verify_replay".*"pass":true' && pass=true
  log "verify-replay $1 rc=$rc pass=$pass"; echo "verify-replay-$1 rc=$rc pass=$pass" >>"$OUT/k/summary.txt"; { [ $rc -eq 0 ] && [ $pass = true ]; } || fail=1; }
v cpu; v metal
[ $fail -eq 0 ] || { log "CORRECTNESS FAIL -> stop"; exit 10; }

calm() { local i=0 c; while :; do c=$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ {s+=$1} END{print s+0}')
  [ "$(awk -v c="$c" 'BEGIN{print (c<5)?1:0}')" = 1 ] && return 0; i=$((i+1)); [ $i -ge 180 ] && { log "ABORT spotlight"; exit 3; }; sleep 10; done; }
gates() { "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "$1" && "$G2" "$OUT/gate_outer2.log" "$1" 10; }
pre() { local i=0; while ! gates "pre $1"; do i=$((i+1)); log "gate fired pre $1"; [ $i -ge 40 ] && { log "ABORT gate"; exit 5; }; sleep 60; done; }
exec_arm() { # arm out
  local c=(--layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool public)
  case $1 in
    eager-metal)  "$BIN" --device metal "${c[@]}" --out "$2" ;;
    replay-metal) "$BIN" --device metal "${c[@]}" --replay on --out "$2" ;;
    cpu)          "$BIN" --device cpu   "${c[@]}" --out "$2" ;;
    mlx-*)        local x=${1#mlx-}; ( cd "$(dirname "$MLX")" && "$PY" "$MLX" --device "${x%%-*}" --mode "${x#*-}" >"$2" ) ;;
  esac
}
one() { # round arm
  local r=$1 a=$2 try=0 d="$OUT/steps/r$1-$2.jsonl"
  while :; do
    day_check; rm -f "$d"; calm; pre "r$r $a"; log "start r$r $a try=$try"
    if exec_arm "$a" "$d" >"$OUT/steps/r$r-$a.stdout" 2>&1 && gates "post r$r $a"; then break; fi
    log "discard r$r $a try=$try"; [ -f "$d" ] && mv "$d" "$OUT/steps/discarded-r$r-$a-$try.jsonl"
    try=$((try+1)); [ $try -ge 3 ] && { log "ABORT retries"; exit 6; }
  done; log "done r$r $a"; }
ARMS="eager-metal replay-metal cpu mlx-cpu-step mlx-cpu-step_compile mlx-gpu-step mlx-gpu-step_compile"
REV=""; for a in $ARMS; do REV="$a $REV"; done
for r in 1 2 3 4 5; do if [ $((r%2)) -eq 1 ]; then L=$ARMS; else L=$REV; fi; for a in $L; do one $r $a; done; done

free() { df -g "$HOME" | awk 'NR==2{print $4}'; }
trace_one() { # label replay(on|"")
  local lab=$1 rp=$2 try=0
  while :; do
    day_check; [ "$(free)" -ge 10 ] || { log "ABORT disk"; exit 8; }
    calm; pre "trace $lab"; log "start trace $lab try=$try"
    if C3_FUSED_POOL=public C3_REPLAY=$rp bash "$B/rec.sh" "$BIN" "$OUT/trace" "$lab" 0 add 40 10 >>"$OUT/rec.log" 2>&1 && gates "post trace $lab"; then break; fi
    log "discard trace $lab try=$try"; mkdir -p "$OUT/trace-discarded"; [ -d "$OUT/trace/$lab" ] && mv "$OUT/trace/$lab" "$OUT/trace-discarded/$lab-$try"
    try=$((try+1)); [ $try -ge 3 ] && { log "ABORT trace retries $lab"; exit 5; }
  done
  python3 "$SC/summarize_gpu_trace_c3_4972.py" extract "$OUT/trace/$lab" >>"$OUT/rec.log" 2>&1 || { log "ABORT extract $lab"; exit 5; }
  rm -f "$OUT/trace/$lab"/*.xml.gz; log "done trace $lab"
}
for r in 1 2 3; do for ab in a b; do
  if [ $((r%2)) -eq 1 ]; then P="eager replay"; else P="replay eager"; fi
  for p in $P; do if [ $p = replay ]; then trace_one "$p-r$r-$ab" on; else trace_one "$p-r$r-$ab" ""; fi; done
done; done
log "ALL DONE"; echo done >"$OUT/ALLDONE"
