#!/usr/bin/env bash
# #5228 の Mac mini 側の駆動（PROCEDURE.txt の手順 0〜2）。replay-2a-b-fixed/driver.sh（#5222）の型。
# 使い方: driver.sh <sha>                      全体（build・先行確認・5 round）
#         driver.sh <sha> retake <round> <arm>  無効と判った run 1 本の取り直し（build しない）
# - 前提: $HOME/c3-5228/<sha> に git archive で展開済み。$HOME/c3-5228/ に rec.sh.patch・stamps.patch・aggregate_5228.py を置く。
# - hw-lock（$HOME/work/.fandhe-hw-lock。owner claude-5228）を全体で持つ。ほかの owner が持っていれば待つ（消さない）。
set -u
export PATH=$HOME/.cargo/bin:$PATH
SHA=$1; MODE=${2:-full}; B=$HOME/c3-5228; OUT=$B/out; PYA=$B/aggregate_5228.py
mkdir -p "$OUT/steps" "$OUT/trace" "$OUT/k"; LOG=$OUT/driver.log
SC=$B/$SHA/scripts/bench/framework-compare
export C3_SC=$SC C3_NO_THREAD_ACTIVITY=1 C3_EXTRA_TABLES=metal-application-encoders-list C3_FUSED_POOL=public C3_REPLAY=on
BASE=$B/base.bin; STAMP=$B/stamp.bin; G2=$HOME/c3-yardstick/sc2/ps_gate_allusers.sh
START_DAY=$(date -u +%F)
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
day_check() { [ "$(date -u +%F)" = "$START_DAY" ] || { log "ABORT UTC day changed"; exit 11; }; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER="claude-5228"; i=0
while ! mkdir "$LOCK" 2>/dev/null; do
  i=$((i+1)); [ $i -ge 360 ] && { log "ABORT lock busy"; exit 4; }; sleep 10
done
echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"
log "lock acquired start_day=$START_DAY mode=$MODE"
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'log signal; exit 9' HUP INT TERM

if [ "$MODE" = full ]; then
  # base: パッチなし。stamp: stamps.patch を作業コピーにだけ当てたもの（リポジトリの crates/ は変えない）。
  ( cd "$B/$SHA" && cargo build --release --locked -p fandhe-ai --example c3_train_breakdown >"$OUT/build-base.log" 2>&1 ) || { log "ABORT build base"; exit 7; }
  cp "$B/$SHA/target/release/examples/c3_train_breakdown" "$BASE"
  ( cd "$B/$SHA" && patch -p1 <"$B/stamps.patch" >"$OUT/patch.log" 2>&1 && cargo build --release --locked -p fandhe-ai --example c3_train_breakdown >"$OUT/build-stamp.log" 2>&1 ) || { log "ABORT build stamp"; exit 7; }
  cp "$B/$SHA/target/release/examples/c3_train_breakdown" "$STAMP"
  cp "$SC/run_gpu_trace_c3_4972.sh" "$B/rec.sh" && patch "$B/rec.sh" <"$B/rec.sh.patch" >/dev/null || { log "ABORT patch rec.sh"; exit 7; }
  { echo "$(shasum -a 256 "$BASE" | cut -d' ' -f1)  base.bin (c3_train_breakdown $SHA, patch なし)"
    echo "$(shasum -a 256 "$STAMP" | cut -d' ' -f1)  stamp.bin (c3_train_breakdown $SHA + stamps.patch)"
    echo "$(shasum -a 256 "$B/stamps.patch" | cut -d' ' -f1)  stamps.patch"
    echo "$(shasum -a 256 "$B/rec.sh" | cut -d' ' -f1)  rec.sh (run_gpu_trace_c3_4972.sh + rec.sh.patch)"
    echo "$(shasum -a 256 "$B/rec.sh.patch" | cut -d' ' -f1)  rec.sh.patch"
    echo "$(shasum -a 256 "$PYA" | cut -d' ' -f1)  aggregate_5228.py"
    echo "$(shasum -a 256 "$0" | cut -d' ' -f1)  driver.sh"
    echo "$(shasum -a 256 "$SC/ps_gate_c3_4833.sh" | cut -d' ' -f1)  ps_gate_c3_4833.sh (repo)"
    echo "$(shasum -a 256 "$G2" | cut -d' ' -f1)  ps_gate_allusers.sh (local)"; } >"$OUT/bin-sha256.txt"
  fail=0
  v() { # bin tag device lowering
    local n="verify-replay-$2-$3-$4"
    ( ulimit -n 4096; "$1" --device "$3" --layer 0 --seq-len 135 --fused-pool public --replay on --replay-lowering "$4" --verify-replay 60 --out "$OUT/k/$n.jsonl" >"$OUT/k/$n.stdout" 2>&1 ); local rc=$?
    local pass=false; tail -n 1 "$OUT/k/$n.jsonl" | grep -q '"kind":"verify_replay".*"pass":true' && pass=true
    log "$n rc=$rc pass=$pass"; echo "$n rc=$rc pass=$pass" >>"$OUT/k/summary.txt"; { [ $rc -eq 0 ] && [ $pass = true ]; } || fail=1; }
  for bin in base stamp; do for lw in a b; do v "$B/$bin.bin" "$bin" metal "$lw"; done; done
  [ $fail -eq 0 ] || { log "CORRECTNESS FAIL -> stop"; exit 10; }
fi
[ -x "$BASE" ] && [ -x "$STAMP" ] && [ -f "$B/rec.sh" ] || { log "ABORT no binaries"; exit 7; }

calm() { local i=0 c; while :; do c=$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ {s+=$1} END{print s+0}')
  [ "$(awk -v c="$c" 'BEGIN{print (c<5)?1:0}')" = 1 ] && return 0; i=$((i+1)); [ $i -ge 180 ] && { log "ABORT spotlight"; exit 3; }; sleep 10; done; }
gates() { "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "$1" && "$G2" "$OUT/gate_outer2.log" "$1" 10; }
pre() { local i=0; while ! gates "pre $1"; do i=$((i+1)); log "gate fired pre $1"; [ $i -ge 40 ] && { log "ABORT gate"; exit 5; }; sleep 60; done; }
free() { df -g "$HOME" | awk 'NR==2{print $4}'; }

# arm: plain-a|plain-b（base・trace なし）stamp-a|stamp-b（stamp・trace なし）tbase-a|tbase-b（base・trace）tstamp-a|tstamp-b（stamp・trace）
exec_plain() { # round arm  -> 0 成功
  local r=$1 arm=$2 lw=${2##*-} bin=$BASE d="$OUT/steps/r$1-$2.jsonl"
  case $arm in stamp-*) bin=$STAMP ;; esac
  rm -f "$d" "$OUT/steps/r$r-$arm.stamps.tsv"
  ( ulimit -n 4096
    case $arm in stamp-*) export C3_5228_STAMPS="$OUT/steps/r$r-$arm.stamps.tsv" ;; esac
    "$bin" --device metal --layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool public --replay on --replay-lowering "$lw" --out "$d" ) >"$OUT/steps/r$r-$arm.stdout" 2>&1
}
exec_trace() { # round arm -> 0 成功
  local r=$1 arm=$2 lw=${2##*-} lab="$2-r$1" bin=$BASE
  case $arm in tstamp-*) bin=$STAMP ;; esac
  [ "$(free)" -ge 10 ] || { log "ABORT disk"; exit 8; }
  ( ulimit -n 4096; export C3_REPLAY_LOWERING=$lw
    case $arm in tstamp-*) export C3_5228_STAMPS=1 ;; esac
    bash "$B/rec.sh" "$bin" "$OUT/trace" "$lab" 0 add 40 10 ) >>"$OUT/rec.log" 2>&1
}
one() { # round arm
  local r=$1 arm=$2 try=0 lab
  while :; do
    day_check; calm; pre "r$r $arm"; log "start r$r $arm try=$try"
    case $arm in
      plain-*|stamp-*) if exec_plain "$r" "$arm" && gates "post r$r $arm"; then break; fi
        [ -f "$OUT/steps/r$r-$arm.jsonl" ] && mv "$OUT/steps/r$r-$arm.jsonl" "$OUT/steps/discarded-r$r-$arm-$try.jsonl" ;;
      *) lab="$arm-r$r"
        if exec_trace "$r" "$arm" && gates "post r$r $arm"; then
          python3 -I "$PYA" extract "$OUT/trace/$lab" >>"$OUT/rec.log" 2>&1 || { log "ABORT extract $lab"; exit 5; }
          rm -f "$OUT/trace/$lab"/*.xml.gz; break
        fi
        mkdir -p "$OUT/trace-discarded"; [ -d "$OUT/trace/$lab" ] && mv "$OUT/trace/$lab" "$OUT/trace-discarded/$lab-$try" ;;
    esac
    log "discard r$r $arm try=$try"; try=$((try+1)); [ $try -ge 3 ] && { log "ABORT retries"; exit 6; }
  done; log "done r$r $arm"; }

if [ "$MODE" = retake ]; then
  r=$3; arm=$4; log "retake r$r $arm"
  mkdir -p "$OUT/trace-discarded" "$OUT/steps"
  case $arm in
    plain-*|stamp-*) [ -f "$OUT/steps/r$r-$arm.jsonl" ] && mv "$OUT/steps/r$r-$arm.jsonl" "$OUT/steps/discarded-r$r-$arm-posthoc.jsonl" ;;
    *) [ -d "$OUT/trace/$arm-r$r" ] && mv "$OUT/trace/$arm-r$r" "$OUT/trace-discarded/$arm-r$r-posthoc" ;;
  esac
  one "$r" "$arm"; log "RETAKE DONE"; exit 0
fi

ARMS="plain-a plain-b stamp-a stamp-b tbase-a tbase-b tstamp-a tstamp-b"
REV=""; for a in $ARMS; do REV="$a $REV"; done
for r in 1 2 3 4 5; do if [ $((r%2)) -eq 1 ]; then L=$ARMS; else L=$REV; fi; for a in $L; do one $r $a; done; done
log "ALL DONE"; echo done >"$OUT/ALLDONE"
