#!/usr/bin/env bash
# 融合 Op 段 0（CPU）融合 on の残り時間の内訳（層 a・層 d・層 0、on/off）。hw-lock を 1 回取って全体で持つ。
# 前回 ~/c3-stage0/driver.sh の測定部を踏襲（spotlight 待ち・ps ゲート前後・破棄は 3 回まで・5 ラウンド交互）。
set -u
export PATH=$HOME/.cargo/bin:$PATH
H=$HOME; R=$H/c3-stage0-bd; OUT=$R/out; mkdir -p "$OUT"
MAIN=9f936dfd5
SC=$R/$MAIN/scripts/bench/framework-compare
LOG=$OUT/driver.log
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$H/work/.fandhe-hw-lock; OWNER="claude-stage0-bd-$$"
acquire() {
  local i=0
  while ! mkdir "$LOCK" 2>/dev/null; do
    i=$((i+1)); [ $i -ge 360 ] && { log "ABORT lock busy: $(cat $LOCK/owner 2>/dev/null)"; exit 4; }
    log "lock busy owner=$(cat $LOCK/owner 2>/dev/null) wait"; sleep 10
  done
  echo "$OWNER $(date -u +%FT%TZ)" > "$LOCK/owner"; log "lock acquired $OWNER"
}
release() { if [ "$(cut -d' ' -f1 $LOCK/owner 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT
trap 'log "signal -> exit"; exit 9' HUP INT TERM
acquire
( cd "$R/$MAIN" && cargo build --release -p fandhe-ai --example c3_train_breakdown >"$OUT/build.log" 2>&1 ) || { log "ABORT build"; exit 7; }
BIN=$R/$MAIN/target/release/examples/c3_train_breakdown
shasum -a 256 "$BIN" | sed "s#$R/##" >"$OUT/bin-sha256.txt"
spotlight_wait() {
  local i=0 c
  while :; do
    c=$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ {s+=$1} END{print s+0}')
    [ "$(awk -v c="$c" 'BEGIN{print (c<5)?1:0}')" = 1 ] && return 0
    i=$((i+1)); [ $i -ge 180 ] && { log "ABORT spotlight"; exit 3; }
    sleep 10
  done
}
gate_pre() {
  local i=0
  while ! "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "pre $1"; do
    i=$((i+1)); log "gate fired at 'pre $1' (wait $i)"; [ $i -ge 40 ] && { log "ABORT gate persistent"; exit 5; }
    sleep 60
  done
}
gate_post() { "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "post $1" || { log "gate fired at 'post $1' -> discard"; return 1; }; }
spotlight_wait; log "spotlight calm"
run_one() { # round layer fused
  local r=$1 L=$2 fl=$3 try=0 tag="L$2-$3" d
  d="$OUT/r$r-$tag.jsonl"
  while :; do
    rm -f "$d"; spotlight_wait; gate_pre "r$r $tag"
    log "start r$r $tag try=$try"
    if "$BIN" --device cpu --layer "$L" --seq-len 135 --steps 60 --warmup 10 --mask-mode add --fused-pool "$fl" --out "$d" >"$OUT/r$r-$tag.stdout" 2>&1 \
      && gate_post "r$r $tag"; then break; fi
    log "discard r$r $tag try=$try"; [ -f "$d" ] && mv "$d" "$OUT/discarded-r$r-$tag-try$try.jsonl"
    try=$((try+1)); [ $try -ge 3 ] && { log "ABORT retries r$r $tag"; exit 6; }
  done
  log "done r$r $tag"
}
r=1
while [ $r -le 5 ]; do
  if [ $((r % 2)) -eq 1 ]; then
    for L in 0 a d; do run_one $r $L off; run_one $r $L on; done
  else
    for L in d a 0; do run_one $r $L on; run_one $r $L off; done
  fi
  r=$((r+1))
done
log "ALL DONE"; echo done >"$OUT/ALLDONE"
