#!/usr/bin/env bash
# #5269 の Mac mini 側の駆動（PROCEDURE.txt の手順）。型は ../allin-vs-mlx/driver.sh（#5249）。
# 使い方: driver.sh <sha>                      全体（build・先行確認・5 round）
#         driver.sh <sha> retake <round> <run>  無効と判った run 1 本の取り直し（build しない。run は allin_wait・mlx_compile、trace は trace-allin_spin など）
# - 前提: $HOME/work/w5269/<sha> に git archive で展開済み。$HOME/work/w5269/ に rec.sh.patch・aggregate_5269.py を置く。
# - 動作確認だけ、環境変数 C3_5269_DIR・C3_5269_OWNER・C3_5269_ROUNDS で作業先・owner・round を替える（本計測は既定のまま）。
# - hw-lock（$HOME/work/.fandhe-hw-lock。owner claude-5269）を全体で持つ。ほかの owner が持っていれば待つ（消さない）。
# - 全体は 1 回の lock の連続した区間で測る。最初の lock 取得（$OUT/START）から 10 時間を超えたら中断する（retake も同じ起点）。
set -u
export PATH=$HOME/.cargo/bin:$PATH
SHA=$1; MODE=${2:-full}; B=${C3_5269_DIR:-$HOME/work/w5269}; OUT=$B/out; PYA=$B/aggregate_5269.py
PY=$HOME/mlx-venv/bin/python; MLX=$HOME/mlx-c3/c3_bench.py
mkdir -p "$OUT/steps" "$OUT/trace" "$OUT/k"; LOG=$OUT/driver.log
SC=$B/$SHA/scripts/bench/framework-compare
export C3_SC=$SC C3_NO_THREAD_ACTIVITY=1 C3_EXTRA_TABLES=metal-application-encoders-list C3_FUSED_POOL=public
unset C3_REPLAY C3_REPLAY_LOWERING C3_REPLAY_ENCODE C3_REPLAY_NONFINITE C3_REPLAY_PREFETCH C3_REPLAY_WAIT
BASE=$B/base.bin; G2=$HOME/c3-yardstick/sc2/ps_gate_allusers.sh
MAX_ELAPSED=36000
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER=${C3_5269_OWNER:-claude-5269}; i=0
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

# MLX の腕の --mode（c3_bench.py の step・step_compile）。
mlxmode() { case $1 in mlx_step) echo step ;; mlx_compile) echo step_compile ;; esac; }
# 腕ごとの fandhe-ai 側の引数（--device metal 以降）。本文 PROCEDURE.txt 2.。
farm() { case $1 in
  allin_wait) echo "--replay on --replay-lowering b --replay-prefetch l2 --replay-wait wait" ;;
  allin_spin) echo "--replay on --replay-lowering b --replay-prefetch l2 --replay-wait spin" ;;
esac; }

if [ "$MODE" = full ]; then
  ( cd "$B/$SHA" && cargo build --release --locked -p fandhe-ai --example c3_train_breakdown >"$OUT/build-base.log" 2>&1 ) || { log "ABORT build base"; exit 7; }
  cp "$B/$SHA/target/release/examples/c3_train_breakdown" "$BASE"
  cp "$SC/run_gpu_trace_c3_4972.sh" "$B/rec.sh" && patch "$B/rec.sh" <"$B/rec.sh.patch" >/dev/null || { log "ABORT patch rec.sh"; exit 7; }
  { echo "$(shasum -a 256 "$BASE" | cut -d' ' -f1)  base.bin (c3_train_breakdown $SHA, patch なし)"
    echo "$(shasum -a 256 "$B/rec.sh" | cut -d' ' -f1)  rec.sh (run_gpu_trace_c3_4972.sh + rec.sh.patch)"
    echo "$(shasum -a 256 "$B/rec.sh.patch" | cut -d' ' -f1)  rec.sh.patch"
    echo "$(shasum -a 256 "$PYA" | cut -d' ' -f1)  aggregate_5269.py"
    echo "$(shasum -a 256 "$0" | cut -d' ' -f1)  driver.sh"
    echo "$(shasum -a 256 "$MLX" | cut -d' ' -f1)  c3_bench.py (MLX。Mac 上の ~/mlx-c3)"
    echo "$(shasum -a 256 "$SC/ps_gate_c3_4833.sh" | cut -d' ' -f1)  ps_gate_c3_4833.sh (repo)"
    echo "$(shasum -a 256 "$G2" | cut -d' ' -f1)  ps_gate_allusers.sh (local)"; } >"$OUT/bin-sha256.txt"
  "$PY" -c 'import mlx.core as mx; print("mlx", mx.__version__ if hasattr(mx,"__version__") else "?")' >>"$OUT/bin-sha256.txt" 2>&1
  fail=0
  v() { # arm
    local n="verify-replay-$1" a; read -r -a a <<<"$(farm "$1")"
    ( ulimit -n 4096; "$BASE" --device metal --layer 0 --seq-len 135 --fused-pool public "${a[@]}" --verify-replay 60 --out "$OUT/k/$n.jsonl" >"$OUT/k/$n.stdout" 2>&1 ); local rc=$?
    local pass=false; tail -n 1 "$OUT/k/$n.jsonl" | grep -q '"kind":"verify_replay".*"pass":true' && pass=true
    log "$n rc=$rc pass=$pass"; echo "$n rc=$rc pass=$pass" >>"$OUT/k/summary.txt"; { [ $rc -eq 0 ] && [ $pass = true ]; } || fail=1; }
  for a in allin_wait allin_spin; do v "$a"; done
  [ $fail -eq 0 ] || { log "CORRECTNESS FAIL -> stop"; exit 10; }
fi
[ -x "$BASE" ] && [ -f "$B/rec.sh" ] || { log "ABORT no binaries"; exit 7; }

calm() { local i=0 c; while :; do c=$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ {s+=$1} END{print s+0}')
  [ "$(awk -v c="$c" 'BEGIN{print (c<5)?1:0}')" = 1 ] && return 0; i=$((i+1)); [ $i -ge 180 ] && { log "ABORT spotlight"; exit 3; }; sleep 10; done; }
gates() { "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "$1" && "$G2" "$OUT/gate_outer2.log" "$1" 10; }
pre() { local i=0; while ! gates "pre $1"; do i=$((i+1)); log "gate fired pre $1"; [ $i -ge 40 ] && { log "ABORT gate"; exit 5; }; sleep 60; done; }
free() { df -g "$HOME" | awk 'NR==2{print $4}'; }

# /usr/bin/time -l の出力（stderr。.stdout に入る）から real・user・sys（秒）を 1 行にして <run>.time へ書く。
# 見つからなければ .time を作らない（CPU の節だけが不成立になる。PROCEDURE.txt 4.）。
cputime() { # stdoutfile timefile
  rm -f "$2"
  grep -E '^ *[0-9.]+ real +[0-9.]+ user +[0-9.]+ sys *$' "$1" | tail -n 1 \
    | awk '{print "real=" $1 " user=" $3 " sys=" $5}' | grep . >"$2" || rm -f "$2"; }
# plain の run: allin_wait・allin_spin（fandhe-ai）・mlx_step・mlx_compile（MLX の gpu）。どれも /usr/bin/time -l の下で流す。
exec_plain() { # round run -> 0 成功
  local r=$1 run=$2 d="$OUT/steps/r$1-$2.jsonl" so="$OUT/steps/r$1-$2.stdout" a rc
  rm -f "$d"
  case $run in
    mlx_step|mlx_compile) ( cd "$(dirname "$MLX")" && /usr/bin/time -l "$PY" "$MLX" --device gpu --mode "$(mlxmode "$run")" >"$d" ) >"$so" 2>&1; rc=$? ;;
    *) read -r -a a <<<"$(farm "$run")"
       ( ulimit -n 4096; /usr/bin/time -l "$BASE" --device metal --layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool public "${a[@]}" --out "$d" ) >"$so" 2>&1; rc=$? ;;
  esac
  cputime "$so" "$OUT/steps/r$r-$run.time"
  return $rc
}
# trace の run: trace-allin_wait・trace-allin_spin（Metal System Trace。warmup 10・計測 40 step。パッチなしの base.bin）。
exec_trace() { # round run -> 0 成功
  local r=$1 arm=${2#trace-} lab="$2-r$1"
  [ "$(free)" -ge 10 ] || { log "ABORT disk"; exit 8; }
  ( ulimit -n 4096; export C3_REPLAY=on C3_REPLAY_LOWERING=b C3_REPLAY_PREFETCH=l2
    case $arm in
      allin_wait) export C3_REPLAY_WAIT=wait ;;
      allin_spin) export C3_REPLAY_WAIT=spin ;;
    esac
    bash "$B/rec.sh" "$BASE" "$OUT/trace" "$lab" 0 add 40 10 ) >>"$OUT/rec.log" 2>&1
}
one() { # round run
  local r=$1 run=$2 try=0 lab
  while :; do
    elapsed_check; calm; pre "r$r $run"; log "start r$r $run try=$try"
    case $run in
      trace-*) lab="$run-r$r"
        if exec_trace "$r" "$run" && gates "post r$r $run"; then
          python3 -I "$PYA" extract "$OUT/trace/$lab" >>"$OUT/rec.log" 2>&1 || { log "ABORT extract $lab"; exit 5; }
          rm -f "$OUT/trace/$lab"/*.xml.gz; break
        fi
        mkdir -p "$OUT/trace-discarded"; [ -d "$OUT/trace/$lab" ] && mv "$OUT/trace/$lab" "$OUT/trace-discarded/$lab-$try" ;;
      *) if exec_plain "$r" "$run" && gates "post r$r $run"; then break; fi
        [ -f "$OUT/steps/r$r-$run.jsonl" ] && mv "$OUT/steps/r$r-$run.jsonl" "$OUT/steps/discarded-r$r-$run-$try.jsonl"
        [ -f "$OUT/steps/r$r-$run.time" ] && mv "$OUT/steps/r$r-$run.time" "$OUT/steps/discarded-r$r-$run-$try.time" ;;
    esac
    log "discard r$r $run try=$try"; try=$((try+1)); [ $try -ge 3 ] && { log "ABORT retries"; exit 6; }
  done; log "done r$r $run"; }

if [ "$MODE" = retake ]; then
  r=$3; run=$4; log "retake r$r $run"
  mkdir -p "$OUT/trace-discarded" "$OUT/steps"
  case $run in
    trace-*) [ -d "$OUT/trace/$run-r$r" ] && mv "$OUT/trace/$run-r$r" "$OUT/trace-discarded/$run-r$r-posthoc" ;;
    *) [ -f "$OUT/steps/r$r-$run.jsonl" ] && mv "$OUT/steps/r$r-$run.jsonl" "$OUT/steps/discarded-r$r-$run-posthoc.jsonl"
       [ -f "$OUT/steps/r$r-$run.time" ] && mv "$OUT/steps/r$r-$run.time" "$OUT/steps/discarded-r$r-$run-posthoc.time" ;;
  esac
  one "$r" "$run"; log "RETAKE DONE"; exit 0
fi

# 腕の順は round ごとに替える固定表（PROCEDURE.txt 2.）。各 round で plain 4 run・trace 2 run。
ROUNDS=${C3_5269_ROUNDS:-"1 2 3 4 5"}
order() { case $1 in
  1) echo "allin_wait allin_spin mlx_step mlx_compile";;
  2) echo "allin_spin mlx_compile mlx_step allin_wait";;
  3) echo "mlx_step mlx_compile allin_wait allin_spin";;
  4) echo "mlx_compile allin_spin allin_wait mlx_step";;
  5) echo "allin_spin allin_wait mlx_compile mlx_step";;
esac; }
torder() { case $1 in 1|3|5) echo "trace-allin_wait trace-allin_spin";; 2|4) echo "trace-allin_spin trace-allin_wait";; esac; }
for r in $ROUNDS; do
  for a in $(order "$r"); do one "$r" "$a"; done
  for a in $(torder "$r"); do one "$r" "$a"; done
done
log "ALL DONE"; echo done >"$OUT/ALLDONE"
