#!/usr/bin/env bash
# #5285 の確認と参考計測の駆動（Mac mini 側。PROCEDURE.txt の 1.・2.）。型は ../replay-kernels-5282/driver.sh。
# 使い方: driver.sh <作業先> [verify|full]   前提: <作業先>/src（試作ツリーの展開）。バイナリと実機テストは lock の中で作る・流す。
# - hw-lock（$HOME/work/.fandhe-hw-lock。owner claude-5285）を全体で 1 回持つ。ほかの owner が持っていれば待つ（消さない）。
set -u
export PATH=$HOME/.cargo/bin:$PATH
B=$1; MODE=${2:-full}
BIN=$B/bin/c3_train_breakdown; export CARGO_TARGET_DIR=$B/target; SC=$B/src/scripts/bench/framework-compare; G2=$HOME/c3-yardstick/sc2/ps_gate_allusers.sh
OUT=$B/out-$MODE; mkdir -p "$OUT/k" "$OUT/steps"; LOG=$OUT/driver.log
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER=claude-5285; i=0
while ! mkdir "$LOCK" 2>/dev/null; do
  i=$((i+1)); [ $i -ge 360 ] && { log "ABORT lock busy"; exit 4; }; sleep 10
done
echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"; log "lock acquired mode=$MODE"
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'log signal; exit 9' HUP INT TERM

BASE=(--device metal --layer 0 --seq-len 135 --mask-mode add --fused-pool public --replay on --replay-lowering b --replay-prefetch l2 --replay-wait spin)
RUN_LIMIT=180
calm() { local i=0 c; while :; do c=$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ {s+=$1} END{print s+0}')
  [ "$(awk -v c="$c" 'BEGIN{print (c<5)?1:0}')" = 1 ] && return 0; i=$((i+1)); [ $i -ge 180 ] && { log "ABORT spotlight"; exit 3; }; sleep 10; done; }
gates() { "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "$1" && "$G2" "$OUT/gate_outer2.log" "$1" 10; }
pre() { local i=0; while ! gates "pre $1"; do i=$((i+1)); log "gate fired pre $1"; [ $i -ge 40 ] && { log "ABORT gate"; exit 5; }; sleep 60; done; }
START=$(date -u +%s); MAX_ELAPSED=36000
elapsed_check() { [ $(( $(date -u +%s) - START )) -le $MAX_ELAPSED ] || { log "ABORT elapsed"; exit 11; }; }
# ビルドと実機テスト（時間は使わない。ログは作業先の tests/ にだけ置く）。
mkdir -p "$B/bin" "$B/tests"
stage() { # name cmd...
  local n=$1; shift; log "stage $n start"
  ( cd "$B/src" && ulimit -n 4096 && "$@" ) >"$B/tests/$n.log" 2>&1; local rc=$?
  echo "$rc" >"$B/tests/$n.rc"; log "stage $n rc=$rc"; return 0
}
stage build cargo build --release --locked -p fandhe-ai --example c3_train_breakdown
[ "$(cat "$B/tests/build.rc")" = 0 ] || { log "ABORT build"; exit 6; }
cp "$CARGO_TARGET_DIR/release/examples/c3_train_breakdown" "$BIN"
stage metal cargo test --release --locked -p fandhe-ai-backend-metal -- --ignored --test-threads=1
stage facade cargo test --release --locked -p fandhe-ai --test replay_c3_metal -- --ignored --test-threads=1
stage autodiff cargo test --release --locked -p fandhe-ai-autodiff --lib replay
[ "$MODE" = tests ] && { log "TESTS DONE"; exit 0; }

{ echo "$(shasum -a 256 "$BIN" | cut -d' ' -f1)  c3_train_breakdown"
  echo "$(shasum -a 256 "$SC/ps_gate_c3_4833.sh" | cut -d' ' -f1)  ps_gate_c3_4833.sh (repo)"
  echo "$(shasum -a 256 "$G2" | cut -d' ' -f1)  ps_gate_allusers.sh (local)"; } >"$OUT/bin-sha256.txt"

sw() { [ "$1" = on ] && echo on || echo off; }
# 1 run。$1=ファイル名の前半 $2=腕 $3=追加引数。事後ゲートが発火したら捨てて取り直す（最大 3 回）。
one() {
  local name=$1 arm=$2 try=0 rc; shift 2
  while :; do
    elapsed_check; calm; pre "$name"
    ( ulimit -n 4096; /usr/bin/perl -e 'alarm shift; exec @ARGV or die' "$RUN_LIMIT" "$BIN" "${BASE[@]}" --replay-pre-encode "$(sw "$arm")" "$@" --out "$OUT/k/$name.jsonl" >"$OUT/k/$name.stdout" 2>&1 ); rc=$?
    echo "$rc" >"$OUT/k/$name.rc"
    if gates "post $name"; then return 0; fi
    log "post gate fired $name try=$try"; mkdir -p "$OUT/k-discarded"; mv "$OUT/k/$name.jsonl" "$OUT/k-discarded/$name-$try.jsonl" 2>/dev/null
    try=$((try+1)); [ $try -ge 3 ] && { log "ABORT post-gate retries $name"; exit 5; }
  done
}

for arm in off on; do one "verify-$arm" "$arm" --verify-replay 60; log "verify $arm rc=$(cat "$OUT/k/verify-$arm.rc")"; done
[ "$MODE" = verify ] && { log "VERIFY DONE"; echo done >"$OUT/ALLDONE"; exit 0; }

order() { case $1 in 1|3|5) echo "off on" ;; *) echo "on off" ;; esac; }
for r in 1 2 3 4 5; do
  for arm in $(order $r); do one "r$r-$arm" "$arm" --steps 60 --warmup 10; log "time r$r $arm rc=$(cat "$OUT/k/r$r-$arm.rc")"; done
done
log "ALL DONE"; echo done >"$OUT/ALLDONE"
