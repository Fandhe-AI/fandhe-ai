#!/usr/bin/env bash
# #5248 の Mac mini 側の駆動（PROCEDURE.txt の手順）。型は ../replay-encode-nonfinite/driver.sh（#5235・#5238）。
# 使い方: driver.sh <sha>                      全体（build・先行確認・5 round）
#         driver.sh <sha> retake <round> <run>  無効と判った run 1 本の取り直し（build しない。run は plain-l1 など）
# - 前提: $HOME/c3-5248/<sha> に git archive で展開済み。$HOME/c3-5248/ に rec.sh.patch・stamps.patch・aggregate_5248.py を置く。
# - 動作確認だけ、環境変数 C3_5248_DIR・C3_5248_OWNER・C3_5248_ROUNDS で作業先・owner・round を替える（本計測は既定のまま）。
# - hw-lock（$HOME/work/.fandhe-hw-lock。owner claude-5248）を全体で持つ。ほかの owner が持っていれば待つ（消さない）。
set -u
export PATH=$HOME/.cargo/bin:$PATH
SHA=$1; MODE=${2:-full}; B=${C3_5248_DIR:-$HOME/c3-5248}; OUT=$B/out; PYA=$B/aggregate_5248.py
mkdir -p "$OUT/steps" "$OUT/trace" "$OUT/k"; LOG=$OUT/driver.log
SC=$B/$SHA/scripts/bench/framework-compare
export C3_SC=$SC C3_NO_THREAD_ACTIVITY=1 C3_EXTRA_TABLES=metal-application-encoders-list C3_FUSED_POOL=public C3_REPLAY=on C3_REPLAY_LOWERING=b
unset C3_REPLAY_ENCODE C3_REPLAY_NONFINITE
BASE=$B/base.bin; STAMP=$B/stamp.bin; G2=$HOME/c3-yardstick/sc2/ps_gate_allusers.sh
START_DAY=$(date -u +%F)
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
day_check() { [ "$(date -u +%F)" = "$START_DAY" ] || { log "ABORT UTC day changed"; exit 11; }; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER=${C3_5248_OWNER:-claude-5248}; i=0
while ! mkdir "$LOCK" 2>/dev/null; do
  i=$((i+1)); [ $i -ge 360 ] && { log "ABORT lock busy"; exit 4; }; sleep 10
done
echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"
log "lock acquired start_day=$START_DAY mode=$MODE"
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'log signal; exit 9' HUP INT TERM

if [ "$MODE" = full ]; then
  # base: パッチなし。stamp: 展開の写しに stamps.patch を当てたもの（リポジトリの crates/ は変えない）。
  ( cd "$B/$SHA" && cargo build --release --locked -p fandhe-ai --example c3_train_breakdown >"$OUT/build-base.log" 2>&1 ) || { log "ABORT build base"; exit 7; }
  cp "$B/$SHA/target/release/examples/c3_train_breakdown" "$BASE"
  rm -rf "$B/src-stamp"; mkdir "$B/src-stamp"
  ( cd "$B/$SHA" && tar -cf - --exclude ./target --exclude ./target-stamp . ) | ( cd "$B/src-stamp" && tar -xf - )
  ( cd "$B/src-stamp" && patch -p1 <"$B/stamps.patch" >"$OUT/patch.log" 2>&1 && CARGO_TARGET_DIR="$B/$SHA/target-stamp" cargo build --release --locked -p fandhe-ai --example c3_train_breakdown >"$OUT/build-stamp.log" 2>&1 ) || { log "ABORT build stamp"; exit 7; }
  cp "$B/$SHA/target-stamp/release/examples/c3_train_breakdown" "$STAMP"
  cp "$SC/run_gpu_trace_c3_4972.sh" "$B/rec.sh" && patch "$B/rec.sh" <"$B/rec.sh.patch" >/dev/null || { log "ABORT patch rec.sh"; exit 7; }
  { echo "$(shasum -a 256 "$BASE" | cut -d' ' -f1)  base.bin (c3_train_breakdown $SHA, patch なし)"
    echo "$(shasum -a 256 "$STAMP" | cut -d' ' -f1)  stamp.bin (c3_train_breakdown $SHA + stamps.patch)"
    echo "$(shasum -a 256 "$B/stamps.patch" | cut -d' ' -f1)  stamps.patch"
    echo "$(shasum -a 256 "$B/rec.sh" | cut -d' ' -f1)  rec.sh (run_gpu_trace_c3_4972.sh + rec.sh.patch)"
    echo "$(shasum -a 256 "$B/rec.sh.patch" | cut -d' ' -f1)  rec.sh.patch"
    echo "$(shasum -a 256 "$PYA" | cut -d' ' -f1)  aggregate_5248.py"
    echo "$(shasum -a 256 "$0" | cut -d' ' -f1)  driver.sh"
    echo "$(shasum -a 256 "$SC/ps_gate_c3_4833.sh" | cut -d' ' -f1)  ps_gate_c3_4833.sh (repo)"
    echo "$(shasum -a 256 "$G2" | cut -d' ' -f1)  ps_gate_allusers.sh (local)"; } >"$OUT/bin-sha256.txt"
  fail=0
  v() { # bin tag prefetch
    local n="verify-replay-$2-$3"
    ( ulimit -n 4096; "$1" --device metal --layer 0 --seq-len 135 --fused-pool public --replay on --replay-lowering b --replay-prefetch "$3" --verify-replay 60 --out "$OUT/k/$n.jsonl" >"$OUT/k/$n.stdout" 2>&1 ); local rc=$?
    local pass=false; tail -n 1 "$OUT/k/$n.jsonl" | grep -q '"kind":"verify_replay".*"pass":true' && pass=true
    log "$n rc=$rc pass=$pass"; echo "$n rc=$rc pass=$pass" >>"$OUT/k/summary.txt"; { [ $rc -eq 0 ] && [ $pass = true ]; } || fail=1; }
  for bin in base stamp; do for a in off l1 l2; do v "$B/$bin.bin" "$bin" "$a"; done; done
  [ $fail -eq 0 ] || { log "CORRECTNESS FAIL -> stop"; exit 10; }
fi
[ -x "$BASE" ] && [ -x "$STAMP" ] && [ -f "$B/rec.sh" ] || { log "ABORT no binaries"; exit 7; }

calm() { local i=0 c; while :; do c=$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ {s+=$1} END{print s+0}')
  [ "$(awk -v c="$c" 'BEGIN{print (c<5)?1:0}')" = 1 ] && return 0; i=$((i+1)); [ $i -ge 180 ] && { log "ABORT spotlight"; exit 3; }; sleep 10; done; }
gates() { "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "$1" && "$G2" "$OUT/gate_outer2.log" "$1" 10; }
pre() { local i=0; while ! gates "pre $1"; do i=$((i+1)); log "gate fired pre $1"; [ $i -ge 40 ] && { log "ABORT gate"; exit 5; }; sleep 60; done; }
free() { df -g "$HOME" | awk 'NR==2{print $4}'; }

# run: <kind>-<prefetch>（off|l1|l2）。kind は plain（base・trace なし）・stamp（stamp・trace なし）・tstamp（stamp・trace）。
exec_plain() { # round run -> 0 成功
  local r=$1 run=$2 kind=${2%%-*} arm=${2#*-} bin=$BASE d="$OUT/steps/r$1-$2.jsonl"
  [ "$kind" = stamp ] && bin=$STAMP
  rm -f "$d" "$OUT/steps/r$r-$run.stamps.tsv" "$OUT/steps/r$r-$run.stamps.tsv.gz"
  ( ulimit -n 4096
    [ "$kind" = stamp ] && export C3_5248_STAMPS="$OUT/steps/r$r-$run.stamps.tsv"
    "$bin" --device metal --layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool public --replay on --replay-lowering b --replay-prefetch "$arm" --out "$d" ) >"$OUT/steps/r$r-$run.stdout" 2>&1 \
    && { [ "$kind" != stamp ] || gzip -n -9 -f "$OUT/steps/r$r-$run.stamps.tsv"; }
}
exec_trace() { # round run -> 0 成功
  local r=$1 run=$2 arm=${2#*-} lab="$2-r$1"
  [ "$(free)" -ge 10 ] || { log "ABORT disk"; exit 8; }
  ( ulimit -n 4096; export C3_REPLAY_PREFETCH=$arm C3_5248_STAMPS=1
    bash "$B/rec.sh" "$STAMP" "$OUT/trace" "$lab" 0 add 40 10 ) >>"$OUT/rec.log" 2>&1 \
    && { [ ! -f "$OUT/trace/$lab/stamps.tsv" ] || gzip -n -9 -f "$OUT/trace/$lab/stamps.tsv"; }
}
one() { # round run
  local r=$1 run=$2 try=0 lab
  while :; do
    day_check; calm; pre "r$r $run"; log "start r$r $run try=$try"
    case $run in
      plain-*|stamp-*) if exec_plain "$r" "$run" && gates "post r$r $run"; then break; fi
        [ -f "$OUT/steps/r$r-$run.jsonl" ] && mv "$OUT/steps/r$r-$run.jsonl" "$OUT/steps/discarded-r$r-$run-$try.jsonl" ;;
      *) lab="$run-r$r"
        if exec_trace "$r" "$run" && gates "post r$r $run"; then
          python3 -I "$PYA" extract "$OUT/trace/$lab" >>"$OUT/rec.log" 2>&1 || { log "ABORT extract $lab"; exit 5; }
          rm -f "$OUT/trace/$lab"/*.xml.gz; break
        fi
        mkdir -p "$OUT/trace-discarded"; [ -d "$OUT/trace/$lab" ] && mv "$OUT/trace/$lab" "$OUT/trace-discarded/$lab-$try" ;;
    esac
    log "discard r$r $run try=$try"; try=$((try+1)); [ $try -ge 3 ] && { log "ABORT retries"; exit 6; }
  done; log "done r$r $run"; }

if [ "$MODE" = retake ]; then
  r=$3; run=$4; log "retake r$r $run"
  mkdir -p "$OUT/trace-discarded" "$OUT/steps"
  case $run in
    plain-*|stamp-*) [ -f "$OUT/steps/r$r-$run.jsonl" ] && mv "$OUT/steps/r$r-$run.jsonl" "$OUT/steps/discarded-r$r-$run-posthoc.jsonl"; rm -f "$OUT/steps/r$r-$run.stamps.tsv.gz" ;;
    *) [ -d "$OUT/trace/$run-r$r" ] && mv "$OUT/trace/$run-r$r" "$OUT/trace-discarded/$run-r$r-posthoc" ;;
  esac
  one "$r" "$run"; log "RETAKE DONE"; exit 0
fi

# arm の順は round ごとに替える（PROCEDURE.txt 2.）。各 round で plain 3・stamp 3・tstamp 3 の 9 run。
ROUNDS=${C3_5248_ROUNDS:-"1 2 3 4 5"}
order() { case $1 in 1) echo "off l1 l2";; 2) echo "l1 l2 off";; 3) echo "l2 off l1";; 4) echo "l2 l1 off";; 5) echo "off l2 l1";; esac; }
for r in $ROUNDS; do
  for k in plain stamp tstamp; do for a in $(order "$r"); do one "$r" "$k-$a"; done; done
done
log "ALL DONE"; echo done >"$OUT/ALLDONE"
