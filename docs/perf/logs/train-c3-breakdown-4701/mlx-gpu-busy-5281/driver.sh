#!/usr/bin/env bash
# #5281 の Mac mini 側の駆動（PROCEDURE.txt の手順）。型は ../replay-wait-spin/driver.sh（#5269）。
# 使い方: driver.sh <sha> build                       lock を取って git archive の展開先をビルドし、バイナリと rec.sh を作って lock を放す
#         driver.sh <sha> probe                       動作確認（値は使わない）: allin_spin・mlx_compile の plain と trace を 1 本ずつ。lock を取る
#         driver.sh <sha> full                        本計測（先行確認・5 round）。lock を 1 回取って連続した区間で流す
#         driver.sh <sha> retake <round> <run>        無効と判った run 1 本の取り直し（run は allin_spin・mlx_compile・trace-allin_spin・trace-mlx_compile）
# - 前提: $HOME/work/i5281-w/<sha> に git archive で展開済み。$HOME/work/i5281-w/ に rec.sh.patch・aggregate_5281.py を置く。
# - 環境変数 C3_5281_DIR・C3_5281_OWNER で作業先・owner を替えられる（本計測は既定のまま）。
# - hw-lock（$HOME/work/.fandhe-hw-lock。owner claude-5281）は mode ごとに 1 回ずつ取る。ほかの owner が持っていれば待つ（消さない）。
# - full は最初の lock 取得（$OUT/START）から 10 時間を超えたら中断する（retake も同じ起点）。
set -u
export PATH=$HOME/.cargo/bin:$PATH
SHA=$1; MODE=${2:-full}; B=${C3_5281_DIR:-$HOME/work/i5281-w}; OUT=$B/out; PYA=$B/aggregate_5281.py
[ "$MODE" = probe ] && OUT=$B/probe
PY=$HOME/mlx-venv/bin/python; MLX=$HOME/mlx-c3/c3_bench.py
mkdir -p "$OUT/steps" "$OUT/trace" "$OUT/k"; LOG=$OUT/driver.log
SC=$B/$SHA/scripts/bench/framework-compare
export C3_SC=$SC C3_NO_THREAD_ACTIVITY=1 C3_EXTRA_TABLES=metal-application-encoders-list C3_FUSED_POOL=public
unset C3_REPLAY C3_REPLAY_LOWERING C3_REPLAY_ENCODE C3_REPLAY_NONFINITE C3_REPLAY_PREFETCH C3_REPLAY_WAIT C3_MLX_PY C3_MLX_SCRIPT C3_MLX_MODE
BASE=$B/base.bin; G2=$HOME/c3-yardstick/sc2/ps_gate_allusers.sh
MAX_ELAPSED=36000
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER=${C3_5281_OWNER:-claude-5281}; i=0
# lock 待ちは 15 秒間隔で最大 720 回（約 3 時間。別の担当の測定が長い場合を見込む）。
while ! mkdir "$LOCK" 2>/dev/null; do
  i=$((i+1)); [ $i -ge 720 ] && { log "ABORT lock busy"; exit 4; }; sleep 15
done
echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'log signal; exit 9' HUP INT TERM
if [ "$MODE" = full ] || [ "$MODE" = retake ]; then
  [ -f "$OUT/START" ] || date -u +%s >"$OUT/START"
  START=$(cat "$OUT/START")
else
  START=$(date -u +%s)
fi
log "lock acquired start=$(date -u -r "$START" +%FT%TZ) mode=$MODE"
elapsed_check() { [ $(( $(date -u +%s) - START )) -le $MAX_ELAPSED ] || { log "ABORT elapsed > ${MAX_ELAPSED}s"; exit 11; }; }

mlxmode() { echo step_compile; }
# fandhe-ai の腕 allin_spin の引数（--device metal 以降）。§43 の allin_spin と同じ。
farm() { echo "--replay on --replay-lowering b --replay-prefetch l2 --replay-wait spin"; }
ARMS="allin_spin mlx_compile"

if [ "$MODE" = build ]; then
  ( cd "$B/$SHA" && cargo build --release --locked -p fandhe-ai --example c3_train_breakdown >"$OUT/build-base.log" 2>&1 ) || { log "ABORT build base"; exit 7; }
  cp "$B/$SHA/target/release/examples/c3_train_breakdown" "$BASE"
  cp "$SC/run_gpu_trace_c3_4972.sh" "$B/rec.sh" && patch "$B/rec.sh" <"$B/rec.sh.patch" >/dev/null || { log "ABORT patch rec.sh"; exit 7; }
  { echo "$(shasum -a 256 "$BASE" | cut -d' ' -f1)  base.bin (c3_train_breakdown $SHA, patch なし)"
    echo "$(shasum -a 256 "$B/rec.sh" | cut -d' ' -f1)  rec.sh (run_gpu_trace_c3_4972.sh + rec.sh.patch)"
    echo "$(shasum -a 256 "$B/rec.sh.patch" | cut -d' ' -f1)  rec.sh.patch"
    echo "$(shasum -a 256 "$PYA" | cut -d' ' -f1)  aggregate_5281.py"
    echo "$(shasum -a 256 "$0" | cut -d' ' -f1)  driver.sh"
    echo "$(shasum -a 256 "$MLX" | cut -d' ' -f1)  c3_bench.py (MLX。Mac 上の ~/mlx-c3)"
    echo "$(shasum -a 256 "$SC/ps_gate_c3_4833.sh" | cut -d' ' -f1)  ps_gate_c3_4833.sh (repo)"
    echo "$(shasum -a 256 "$G2" | cut -d' ' -f1)  ps_gate_allusers.sh (local)"; } >"$OUT/bin-sha256.txt"
  "$PY" -c 'import mlx.core as mx; print("mlx", mx.__version__ if hasattr(mx,"__version__") else "?")' >>"$OUT/bin-sha256.txt" 2>&1
  log "BUILD DONE"; exit 0
fi
[ -x "$BASE" ] && [ -f "$B/rec.sh" ] || { log "ABORT no binaries"; exit 7; }

if [ "$MODE" = full ]; then
  { echo "$(shasum -a 256 "$PYA" | cut -d' ' -f1)  aggregate_5281.py (full 開始時点)"
    echo "$(shasum -a 256 "$0" | cut -d' ' -f1)  driver.sh (full 開始時点)"; } >>"$OUT/bin-sha256.txt"
  n=allin_spin; read -r -a a <<<"$(farm)"
  ( ulimit -n 4096; "$BASE" --device metal --layer 0 --seq-len 135 --fused-pool public "${a[@]}" --verify-replay 60 --out "$OUT/k/verify-replay-$n.jsonl" >"$OUT/k/verify-replay-$n.stdout" 2>&1 ); rc=$?
  pass=false; tail -n 1 "$OUT/k/verify-replay-$n.jsonl" | grep -q '"kind":"verify_replay".*"pass":true' && pass=true
  log "verify-replay-$n rc=$rc pass=$pass"; echo "verify-replay-$n rc=$rc pass=$pass" >>"$OUT/k/summary.txt"
  { [ $rc -eq 0 ] && [ $pass = true ]; } || { log "CORRECTNESS FAIL -> stop"; exit 10; }
fi

calm() { local i=0 c; while :; do c=$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ {s+=$1} END{print s+0}')
  [ "$(awk -v c="$c" 'BEGIN{print (c<5)?1:0}')" = 1 ] && return 0; i=$((i+1)); [ $i -ge 180 ] && { log "ABORT spotlight"; exit 3; }; sleep 10; done; }
gates() { "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "$1" && "$G2" "$OUT/gate_outer2.log" "$1" 10; }
pre() { local i=0; while ! gates "pre $1"; do i=$((i+1)); log "gate fired pre $1"; [ $i -ge 40 ] && { log "ABORT gate"; exit 5; }; sleep 60; done; }
free() { df -g "$HOME" | awk 'NR==2{print $4}'; }

# plain の run: allin_spin（fandhe-ai）・mlx_compile（MLX の gpu step_compile）。
exec_plain() { # round run -> 0 成功
  local r=$1 run=$2 d="$OUT/steps/r$1-$2.jsonl" so="$OUT/steps/r$1-$2.stdout" a rc
  rm -f "$d"
  case $run in
    mlx_compile) ( cd "$(dirname "$MLX")" && "$PY" "$MLX" --device gpu --mode "$(mlxmode "$run")" >"$d" ) >"$so" 2>&1; rc=$? ;;
    *) read -r -a a <<<"$(farm "$run")"
       ( ulimit -n 4096; "$BASE" --device metal --layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool public "${a[@]}" --out "$d" ) >"$so" 2>&1; rc=$? ;;
  esac
  return $rc
}
# trace の run: trace-allin_spin・trace-mlx_compile（Metal System Trace。warmup 10・計測 40 step）。
exec_trace() { # round run -> 0 成功
  local r=$1 arm=${2#trace-} lab="$2-r$1"
  [ "$(free)" -ge 10 ] || { log "ABORT disk"; exit 8; }
  ( ulimit -n 4096
    case $arm in
      allin_spin) export C3_REPLAY=on C3_REPLAY_LOWERING=b C3_REPLAY_PREFETCH=l2 C3_REPLAY_WAIT=spin ;;
      mlx_compile) export C3_MLX_PY="$PY" C3_MLX_SCRIPT="$MLX" C3_MLX_MODE="$(mlxmode "$arm")" ;;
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
        [ -f "$OUT/steps/r$r-$run.jsonl" ] && mv "$OUT/steps/r$r-$run.jsonl" "$OUT/steps/discarded-r$r-$run-$try.jsonl" ;;
    esac
    log "discard r$r $run try=$try"; try=$((try+1)); [ $try -ge 3 ] && { log "ABORT retries"; exit 6; }
  done; log "done r$r $run"; }

if [ "$MODE" = probe ]; then
  # 動作確認: xml を残す（C3_5281_KEEP_XML=1 の代わりに、extract の前に xml を $OUT/xml へ写す）。
  mkdir -p "$OUT/xml"
  for run in allin_spin mlx_compile; do one 0 "$run"; done
  for run in trace-mlx_compile trace-allin_spin; do
    elapsed_check; calm; pre "p $run"; log "start p $run"
    lab="$run-r0"; exec_trace 0 "$run"; gates "post p $run" && log "gate ok"
    mkdir -p "$OUT/xml/$lab"; cp "$OUT/trace/$lab"/*.xml.gz "$OUT/xml/$lab/" 2>/dev/null
    python3 -I "$PYA" extract "$OUT/trace/$lab" >>"$OUT/rec.log" 2>&1; rm -f "$OUT/trace/$lab"/*.xml.gz; log "done p $run"
  done
  log "PROBE DONE"; exit 0
fi

if [ "$MODE" = retake ]; then
  r=$3; run=$4; log "retake r$r $run"
  mkdir -p "$OUT/trace-discarded" "$OUT/steps"
  case $run in
    trace-*) [ -d "$OUT/trace/$run-r$r" ] && mv "$OUT/trace/$run-r$r" "$OUT/trace-discarded/$run-r$r-posthoc" ;;
    *) [ -f "$OUT/steps/r$r-$run.jsonl" ] && mv "$OUT/steps/r$r-$run.jsonl" "$OUT/steps/discarded-r$r-$run-posthoc.jsonl" ;;
  esac
  one "$r" "$run"; log "RETAKE DONE"; exit 0
fi

# 腕の順は round ごとに替える固定表（PROCEDURE.txt 2.）。各 round で plain 2 run・trace 2 run。
ROUNDS=${C3_5281_ROUNDS:-"1 2 3 4 5"}
order() { case $1 in 1|3|5) echo "allin_spin mlx_compile";; 2|4) echo "mlx_compile allin_spin";; esac; }
torder() { case $1 in 1|3|5) echo "trace-allin_spin trace-mlx_compile";; 2|4) echo "trace-mlx_compile trace-allin_spin";; esac; }
for r in $ROUNDS; do
  for a in $(order "$r"); do one "$r" "$a"; done
  for a in $(torder "$r"); do one "$r" "$a"; done
done
log "ALL DONE"; echo done >"$OUT/ALLDONE"
