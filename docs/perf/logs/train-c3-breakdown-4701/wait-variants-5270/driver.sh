#!/usr/bin/env bash
# #5270 の Mac mini 側の駆動（PROCEDURE.txt の手順）。型は ../replay-wait-spin/driver.sh（#5269）。trace は取らない。
# 使い方: driver.sh <main-sha> <proto-sha>                      全体（build 2 本・先行確認・長い一致検査・5 round）
#         driver.sh <main-sha> <proto-sha> retake <round> <run>  無効と判った run 1 本の取り直し（build しない）
# - 前提: $HOME/work/w5270/<main-sha>・<proto-sha> に git archive で展開済み。$HOME/work/w5270/ に aggregate_5270.py を置く。
# - 動作確認だけ、環境変数 C3_5270_DIR・C3_5270_OWNER・C3_5270_ROUNDS・C3_5270_LONG で作業先・owner・round・長い検査の step を替える。
# - hw-lock（$HOME/work/.fandhe-hw-lock。owner claude-5270）を全体で持つ。ほかの owner が持っていれば待つ（消さない）。
# - 最初の lock 取得（$OUT/START）から 10 時間を超えたら中断する（retake も同じ起点）。
set -u
export PATH=$HOME/.cargo/bin:$PATH
MSHA=$1; PSHA=$2; MODE=${3:-full}; B=${C3_5270_DIR:-$HOME/work/w5270}; OUT=$B/out; PYA=$B/aggregate_5270.py
PY=$HOME/mlx-venv/bin/python; MLX=$HOME/mlx-c3/c3_bench.py
mkdir -p "$OUT/steps" "$OUT/k"; LOG=$OUT/driver.log
SC=$B/$MSHA/scripts/bench/framework-compare
BASE=$B/base.bin; PROTO=$B/proto.bin; G2=$HOME/c3-yardstick/sc2/ps_gate_allusers.sh
MAX_ELAPSED=36000; RUN_LIMIT=180; LONG=${C3_5270_LONG:-3000}
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER=${C3_5270_OWNER:-claude-5270}; i=0
while ! mkdir "$LOCK" 2>/dev/null; do
  i=$((i+1)); [ $i -ge 360 ] && { log "ABORT lock busy"; exit 4; }; sleep 10
done
echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"
[ -f "$OUT/START" ] || date -u +%s >"$OUT/START"
START=$(cat "$OUT/START")
log "lock acquired start=$(date -u -r "$START" +%FT%TZ) mode=$MODE"
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'log signal; exit 9' HUP INT TERM
elapsed_check() { [ $(( $(date -u +%s) - START )) -le $MAX_ELAPSED ] || { log "ABORT elapsed > ${MAX_ELAPSED}s"; exit 11; }; }

# 腕 -> バイナリ（wait・spin は main のまま、ほかは試作）。
fbin() { case $1 in wait|spin) echo "$BASE" ;; *) echo "$PROTO" ;; esac; }
# 腕 -> --replay-wait の値（spin_p は試作のバイナリでスイッチを全部 off にした spin）。
fwait() { case $1 in wait) echo wait ;; spin|spin_p) echo spin ;; aprime) echo sleepspin ;; g) echo enqueue ;; stage2) echo stage2 ;; stage2check) echo stage2check ;; esac; }
farm() { echo "--replay on --replay-lowering b --replay-prefetch l2 --replay-wait $(fwait "$1")"; }
FARMS="wait spin spin_p aprime g stage2 stage2check"
# fandhe-ai の 1 run を上限 RUN_LIMIT 秒で流す（perl の alarm。固まっても hw-lock を持ったまま止まらない）。
lim() { /usr/bin/perl -e 'alarm shift; exec @ARGV or die' "$RUN_LIMIT" "$@"; }

if [ "$MODE" = full ]; then
  for s in "$MSHA" "$PSHA"; do
    ( cd "$B/$s" && cargo build --release --locked -p fandhe-ai --example c3_train_breakdown >"$OUT/build-$s.log" 2>&1 ) || { log "ABORT build $s"; exit 7; }
  done
  cp "$B/$MSHA/target/release/examples/c3_train_breakdown" "$BASE"
  cp "$B/$PSHA/target/release/examples/c3_train_breakdown" "$PROTO"
  { echo "$(shasum -a 256 "$BASE" | cut -d' ' -f1)  base.bin (c3_train_breakdown $MSHA, main のまま)"
    echo "$(shasum -a 256 "$PROTO" | cut -d' ' -f1)  proto.bin (c3_train_breakdown $PSHA, 試作。push しない)"
    echo "$(shasum -a 256 "$PYA" | cut -d' ' -f1)  aggregate_5270.py"
    echo "$(shasum -a 256 "$0" | cut -d' ' -f1)  driver.sh"
    echo "$(shasum -a 256 "$MLX" | cut -d' ' -f1)  c3_bench.py (MLX。Mac 上の ~/mlx-c3)"
    echo "$(shasum -a 256 "$SC/ps_gate_c3_4833.sh" | cut -d' ' -f1)  ps_gate_c3_4833.sh (repo)"
    echo "$(shasum -a 256 "$G2" | cut -d' ' -f1)  ps_gate_allusers.sh (local)"; } >"$OUT/bin-sha256.txt"
  "$PY" -c 'import mlx.core as mx; print("mlx", mx.__version__ if hasattr(mx,"__version__") else "?")' >>"$OUT/bin-sha256.txt" 2>&1
  fail=0
  v() { # arm
    local n="verify-replay-$1" a; read -r -a a <<<"$(farm "$1")"
    ( ulimit -n 4096; lim "$(fbin "$1")" --device metal --layer 0 --seq-len 135 --fused-pool public "${a[@]}" --verify-replay 60 --out "$OUT/k/$n.jsonl" >"$OUT/k/$n.stdout" 2>&1 ); local rc=$?
    local pass=false; tail -n 1 "$OUT/k/$n.jsonl" | grep -q '"kind":"verify_replay".*"pass":true' && pass=true
    log "$n rc=$rc pass=$pass"; echo "$n rc=$rc pass=$pass" >>"$OUT/k/summary.txt"; { [ $rc -eq 0 ] && [ $pass = true ]; } || fail=1; }
  for a in $FARMS; do v "$a"; done
  [ $fail -eq 0 ] || { log "CORRECTNESS FAIL -> stop"; exit 10; }
fi
[ -x "$BASE" ] && [ -x "$PROTO" ] || { log "ABORT no binaries"; exit 7; }

calm() { local i=0 c; while :; do c=$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ {s+=$1} END{print s+0}')
  [ "$(awk -v c="$c" 'BEGIN{print (c<5)?1:0}')" = 1 ] && return 0; i=$((i+1)); [ $i -ge 180 ] && { log "ABORT spotlight"; exit 3; }; sleep 10; done; }
gates() { "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "$1" && "$G2" "$OUT/gate_outer2.log" "$1" 10; }
pre() { local i=0; while ! gates "pre $1"; do i=$((i+1)); log "gate fired pre $1"; [ $i -ge 40 ] && { log "ABORT gate"; exit 5; }; sleep 60; done; }

cputime() { # stdoutfile timefile
  rm -f "$2"
  grep -E '^ *[0-9.]+ real +[0-9.]+ user +[0-9.]+ sys *$' "$1" | tail -n 1 \
    | awk '{print "real=" $1 " user=" $3 " sys=" $5}' | grep . >"$2" || rm -f "$2"; }
# plain の run: fandhe-ai の 7 腕と mlx_compile。どれも /usr/bin/time -l の下で流す。
# long: stage2check を warmup 10・LONG step で 1 本（一致検査の件数を増やすため。時間は使わない）。
exec_plain() { # round run -> 0 成功
  local r=$1 run=$2 d="$OUT/steps/r$1-$2.jsonl" so="$OUT/steps/r$1-$2.stdout" a rc n=60
  rm -f "$d"
  case $run in
    mlx_compile) ( cd "$(dirname "$MLX")" && /usr/bin/time -l "$PY" "$MLX" --device gpu --mode step_compile >"$d" ) >"$so" 2>&1; rc=$? ;;
    *) local arm=$run; [ "$run" = long ] && { arm=stage2check; n=$LONG; }
       read -r -a a <<<"$(farm "$arm")"
       ( ulimit -n 4096; /usr/bin/time -l /usr/bin/perl -e 'alarm shift; exec @ARGV or die' "$RUN_LIMIT" "$(fbin "$arm")" --device metal --layer 0 --seq-len 135 --steps "$n" --warmup 10 --mask-mode add --fused-pool public "${a[@]}" --out "$d" ) >"$so" 2>&1; rc=$? ;;
  esac
  cputime "$so" "$OUT/steps/r$r-$run.time"
  return $rc
}
one() { # round run
  local r=$1 run=$2 try=0
  while :; do
    elapsed_check; calm; pre "r$r $run"; log "start r$r $run try=$try"
    if exec_plain "$r" "$run" && gates "post r$r $run"; then break; fi
    [ -f "$OUT/steps/r$r-$run.jsonl" ] && mv "$OUT/steps/r$r-$run.jsonl" "$OUT/steps/discarded-r$r-$run-$try.jsonl"
    [ -f "$OUT/steps/r$r-$run.time" ] && mv "$OUT/steps/r$r-$run.time" "$OUT/steps/discarded-r$r-$run-$try.time"
    log "discard r$r $run try=$try"; try=$((try+1)); [ $try -ge 3 ] && { log "ABORT retries"; exit 6; }
  done; log "done r$r $run"; }

if [ "$MODE" = retake ]; then
  r=$4; run=$5; log "retake r$r $run"
  [ -f "$OUT/steps/r$r-$run.jsonl" ] && mv "$OUT/steps/r$r-$run.jsonl" "$OUT/steps/discarded-r$r-$run-posthoc.jsonl"
  [ -f "$OUT/steps/r$r-$run.time" ] && mv "$OUT/steps/r$r-$run.time" "$OUT/steps/discarded-r$r-$run-posthoc.time"
  one "$r" "$run"; log "RETAKE DONE"; exit 0
fi

# 長い一致検査（round 0。計時の判定には使わない）。
[ "$MODE" = full ] && one 0 long
# 腕の順は round ごとに替える固定表（PROCEDURE.txt 2.）。各 round で plain 8 run。
ROUNDS=${C3_5270_ROUNDS:-"1 2 3 4 5"}
order() { case $1 in
  1) echo "wait spin spin_p aprime g stage2 stage2check mlx_compile";;
  2) echo "mlx_compile stage2check stage2 g aprime spin_p spin wait";;
  3) echo "aprime g stage2 mlx_compile wait spin stage2check spin_p";;
  4) echo "spin_p stage2check spin wait mlx_compile stage2 g aprime";;
  5) echo "stage2 mlx_compile g spin wait aprime spin_p stage2check";;
esac; }
for r in $ROUNDS; do
  for a in $(order "$r"); do one "$r" "$a"; done
done
log "ALL DONE"; echo done >"$OUT/ALLDONE"
