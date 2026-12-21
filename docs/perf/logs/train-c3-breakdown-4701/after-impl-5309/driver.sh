#!/usr/bin/env bash
# #5309 の Mac mini 側の駆動（PROCEDURE.txt の手順）。型は ../combined-5290/driver.sh（#5290）。trace は取らない。
# 使い方: driver.sh <before-sha> <after-sha>                      全体（build 2 本・先行確認・5 round）
#         driver.sh <before-sha> <after-sha> retake <round> <run>  無効と判った run 1 本の取り直し（build しない）
# - 前提: $HOME/work/i5309/<before-sha>・<after-sha> に git archive で展開済み。$HOME/work/i5309/ に aggregate_5309.py を置く。
# - 動作確認だけ、環境変数 C3_5309_DIR・C3_5309_OUT・C3_5309_OWNER・C3_5309_ROUNDS で作業先・出力先・owner・round を替える。
# - hw-lock（$HOME/work/.fandhe-hw-lock。owner claude-5309）を全体で持つ。ほかの owner が持っていれば待つ（消さない）。
# - 最初の lock 取得（$OUT/START）から 10 時間を超えたら中断する（retake も同じ起点）。
set -u
export PATH=$HOME/.cargo/bin:$PATH
BSHA=$1; ASHA=$2; MODE=${3:-full}; B=${C3_5309_DIR:-$HOME/work/i5309}; OUT=${C3_5309_OUT:-$B/out}; PYA=$B/aggregate_5309.py
PY=$HOME/mlx-venv/bin/python; MLX=$HOME/mlx-c3/c3_bench.py
mkdir -p "$OUT/steps" "$OUT/k"; LOG=$OUT/driver.log
SC=$B/$ASHA/scripts/bench/framework-compare
BEFORE=$B/before.bin; AFTER=$B/after.bin; G2=$HOME/c3-yardstick/sc2/ps_gate_allusers.sh
MAX_ELAPSED=36000; RUN_LIMIT=180
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER=${C3_5309_OWNER:-claude-5309}; i=0
while ! mkdir "$LOCK" 2>/dev/null; do
  i=$((i+1)); [ $i -ge 360 ] && { log "ABORT lock busy"; exit 4; }; sleep 10
done
echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'log signal; exit 9' HUP INT TERM
# 全体の取り直しは新しい出力先で行う（別の区間の run を混ぜない）。START があれば full は流さない。
if [ "$MODE" = full ] && [ -e "$OUT/START" ]; then log "ABORT 出力先に前の区間の START がある（新しい出力先で全体を取り直す）"; exit 12; fi
[ -f "$OUT/START" ] || date -u +%s >"$OUT/START"
START=$(cat "$OUT/START")
log "lock acquired start=$(date -u -r "$START" +%FT%TZ) mode=$MODE"
# 最初の lock 取得から 10 時間。ビルド・先行確認・待機ループ・各 run の前後で確かめる。
elapsed_check() { [ $(( $(date -u +%s) - START )) -le $MAX_ELAPSED ] || { log "ABORT elapsed > ${MAX_ELAPSED}s"; exit 11; }; }

# 腕 -> バイナリ（before_* は本実装前の main、after_* は本実装後の main）。
fbin() { case $1 in before_*) echo "$BEFORE" ;; *) echo "$AFTER" ;; esac; }
# 腕 -> 待ち方の引数（共通の引数の後ろに足す）。スイッチはどちらのバイナリにも無い。
fsw() { case $1 in
  *_wait) echo "--replay-wait wait" ;;
  *_spin) echo "--replay-wait spin" ;;
esac; }
farm() { echo "--replay on --replay-lowering b --replay-prefetch l2 $(fsw "$1")"; }
FARMS="before_spin before_wait after_spin after_wait"
# fandhe-ai の 1 run を上限 RUN_LIMIT 秒で流す（perl の alarm。固まっても hw-lock を持ったまま止まらない）。
lim() { /usr/bin/perl -e 'alarm shift; exec @ARGV or die' "$RUN_LIMIT" "$@"; }

calm() { local i=0 c; while :; do elapsed_check; c=$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ {s+=$1} END{print s+0}')
  [ "$(awk -v c="$c" 'BEGIN{print (c<5)?1:0}')" = 1 ] && return 0; i=$((i+1)); [ $i -ge 180 ] && { log "ABORT spotlight"; exit 3; }; sleep 10; done; }
gates() { "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "$1" && "$G2" "$OUT/gate_outer2.log" "$1" 10; }
pre() { local i=0; elapsed_check; while ! gates "pre $1"; do elapsed_check; i=$((i+1)); log "gate fired pre $1"; [ $i -ge 40 ] && { log "ABORT gate"; exit 5; }; sleep 60; done; }

if [ "$MODE" = full ]; then
  for s in "$BSHA" "$ASHA"; do
    ( cd "$B/$s" && cargo build --release --locked -p fandhe-ai --example c3_train_breakdown >"$OUT/build-$s.log" 2>&1 ) || { log "ABORT build $s"; exit 7; }
    elapsed_check
  done
  cp "$B/$BSHA/target/release/examples/c3_train_breakdown" "$BEFORE"
  cp "$B/$ASHA/target/release/examples/c3_train_breakdown" "$AFTER"
  { echo "$(shasum -a 256 "$BEFORE" | cut -d' ' -f1)  before.bin (c3_train_breakdown $BSHA, 本実装前の main)"
    echo "$(shasum -a 256 "$AFTER" | cut -d' ' -f1)  after.bin (c3_train_breakdown $ASHA, 本実装後の main)"
    echo "$(shasum -a 256 "$PYA" | cut -d' ' -f1)  aggregate_5309.py"
    echo "$(shasum -a 256 "$0" | cut -d' ' -f1)  driver.sh"
    echo "$(shasum -a 256 "$MLX" | cut -d' ' -f1)  c3_bench.py (MLX。Mac 上の ~/mlx-c3)"
    echo "$(shasum -a 256 "$SC/ps_gate_c3_4833.sh" | cut -d' ' -f1)  ps_gate_c3_4833.sh (repo)"
    echo "$(shasum -a 256 "$G2" | cut -d' ' -f1)  ps_gate_allusers.sh (local)"; } >"$OUT/bin-sha256.txt"
  "$PY" -c 'import mlx.core as mx; print("mlx", mx.__version__ if hasattr(mx,"__version__") else "?")' >>"$OUT/bin-sha256.txt" 2>&1
  [ "$(shasum -a 256 "$BEFORE" | cut -d' ' -f1)" != "$(shasum -a 256 "$AFTER" | cut -d' ' -f1)" ] || { log "ABORT before.bin と after.bin が同じ"; exit 7; }
  fail=0
  v() { # arm
    local n="verify-replay-$1" a; read -r -a a <<<"$(farm "$1")"
    ( ulimit -n 4096; lim "$(fbin "$1")" --device metal --layer 0 --seq-len 135 --fused-pool public "${a[@]}" --verify-replay 60 --out "$OUT/k/$n.full.jsonl" >"$OUT/k/$n.stdout" 2>&1 ); local rc=$?
    tail -n 1 "$OUT/k/$n.full.jsonl" >"$OUT/k/$n.jsonl"
    # step ごとの loss の bit 列の sha256（本実装は数値を変えない契約。全腕で一致を集計が見る）。
    # 件数が期待（60）と違えば（0 件を含む）ハッシュを書かず fail にする。内容は「<sha256> <件数>」。
    local bits cnt; bits=$(grep -o '"loss_replay_bits":"[0-9a-f]*"' "$OUT/k/$n.full.jsonl")
    cnt=$(printf '%s\n' "$bits" | grep -c .)
    rm -f "$OUT/k/verify-replay-$1.lossbits.sha256"
    if [ "$cnt" -eq 60 ]; then
      echo "$(printf '%s\n' "$bits" | shasum -a 256 | cut -d' ' -f1) $cnt" >"$OUT/k/verify-replay-$1.lossbits.sha256"
    else
      log "verify-replay-$1 loss_replay_bits の件数 $cnt（期待 60）"; fail=1
    fi
    local pass=false; tail -n 1 "$OUT/k/$n.jsonl" | grep -q '"kind":"verify_replay".*"pass":true' && pass=true
    log "$n rc=$rc pass=$pass"; echo "$n rc=$rc pass=$pass" >>"$OUT/k/summary.txt"; { [ $rc -eq 0 ] && [ $pass = true ]; } || fail=1; }
  for a in $FARMS; do elapsed_check; calm; pre "verify $a"; v "$a"; gates "post verify $a" || log "gate fired post verify $a (先行確認は bit 一致の確認で、時間は使わない)"; elapsed_check; done
  [ $fail -eq 0 ] || { log "CORRECTNESS FAIL -> stop"; exit 10; }
  # plain の前に、全 4 腕の hard 条件（カウンタを含む）と loss ビット列の一致を集計側の規則で確かめる。
  python3 -I "$PYA" verify-check "$OUT" >"$OUT/k/verify-check.txt" 2>&1 || { log "VERIFY-CHECK FAIL -> stop（k/verify-check.txt）"; cat "$OUT/k/verify-check.txt" | tee -a "$LOG"; exit 10; }
  log "verify-check ok（4 腕の hard 条件・loss ビット列の一致）"
fi
[ -x "$BEFORE" ] && [ -x "$AFTER" ] || { log "ABORT no binaries"; exit 7; }

cputime() { # stdoutfile timefile
  rm -f "$2"
  grep -E '^ *[0-9.]+ real +[0-9.]+ user +[0-9.]+ sys *$' "$1" | tail -n 1 \
    | awk '{print "real=" $1 " user=" $3 " sys=" $5}' | grep . >"$2" || rm -f "$2"; }
# plain の run: fandhe-ai の 4 腕と mlx_compile。どれも /usr/bin/time -l の下で流す。
exec_plain() { # round run -> 0 成功
  local r=$1 run=$2 d="$OUT/steps/r$1-$2.jsonl" so="$OUT/steps/r$1-$2.stdout" a rc n=60
  rm -f "$d"
  case $run in
    mlx_compile) ( cd "$(dirname "$MLX")" && /usr/bin/time -l "$PY" "$MLX" --device gpu --mode step_compile >"$d" ) >"$so" 2>&1; rc=$? ;;
    *) read -r -a a <<<"$(farm "$run")"
       ( ulimit -n 4096; /usr/bin/time -l /usr/bin/perl -e 'alarm shift; exec @ARGV or die' "$RUN_LIMIT" "$(fbin "$run")" --device metal --layer 0 --seq-len 135 --steps "$n" --warmup 10 --mask-mode add --fused-pool public "${a[@]}" --out "$d" ) >"$so" 2>&1; rc=$? ;;
  esac
  cputime "$so" "$OUT/steps/r$r-$run.time"
  return $rc
}
one() { # round run
  local r=$1 run=$2 try=0
  while :; do
    elapsed_check; calm; pre "r$r $run"; log "start r$r $run try=$try"
    elapsed_check
    if exec_plain "$r" "$run" && gates "post r$r $run"; then elapsed_check; break; fi
    elapsed_check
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

# 腕の順は round ごとに替える固定表（PROCEDURE.txt 2.）。各 round で plain 5 run。
ROUNDS=${C3_5309_ROUNDS:-"1 2 3 4 5"}
order() { case $1 in
  1) echo "before_spin before_wait after_spin after_wait mlx_compile";;
  2) echo "before_wait before_spin after_wait mlx_compile after_spin";;
  3) echo "after_spin mlx_compile before_spin before_wait after_wait";;
  4) echo "after_wait after_spin mlx_compile before_spin before_wait";;
  5) echo "mlx_compile after_wait before_wait after_spin before_spin";;
esac; }
for r in $ROUNDS; do
  for a in $(order "$r"); do one "$r" "$a"; done
done
log "ALL DONE"; echo "done" >"$OUT/ALLDONE"
