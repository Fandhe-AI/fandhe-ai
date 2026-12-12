#!/usr/bin/env bash
# 融合 Op 段 0（CPU）の K1・C1・本判定の駆動。hw-lock を 1 回取って全体で持つ。
# フラグの渡し方: ランナーは使わず、本 driver が round ごとにバイナリを直接呼ぶ（--device cpu --layer 0
# --seq-len 135 --steps 60 --warmup 10 --mask-mode add。融合ありのバイナリにだけ --fused-pool off|on を足す。
# 対照 d349bf233 のバイナリにはフラグがない）。ps ゲートは run の前後に ps_gate_c3_4833.sh を通す。
set -u
export PATH=$HOME/.cargo/bin:$PATH
H=$HOME; R=$H/c3-stage0; OUT=$R/out4; mkdir -p "$OUT"
CTRL=d349bf233; MAIN=fcb0bf7bf
SC=$R/$MAIN/scripts/bench/framework-compare
LOG=$OUT/driver.log
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$H/work/.fandhe-hw-lock; OWNER="claude-stage0-$$"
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

# ---- K1 ----
K=$OUT/k1; mkdir -p "$K"
cd "$R/$MAIN" || exit 2
k1fail=0
run_test() { # name args...
  local n=$1; shift
  log "K1 test $n: cargo $*"
  cargo "$@" >"$K/$n.log" 2>&1; local rc=$?
  log "K1 test $n rc=$rc"; echo "$n rc=$rc" >>"$K/summary.txt"
  [ $rc -eq 0 ] || k1fail=1
}
run_test backend_cpu_parity test --release -p fandhe-ai-backend-cpu --test conv_pool_fused_parity -- --include-ignored
run_test backend_cpu_sparse_bwd test --release -p fandhe-ai-backend-cpu --test conv_pool_fused_sparse_bwd -- --include-ignored
run_test backend_cpu_epilogue test --release -p fandhe-ai-backend-cpu --test conv_pool_fused_epilogue -- --include-ignored
run_test backend_cpu_lib_fused test --release -p fandhe-ai-backend-cpu --lib fused
run_test autodiff_conv_pool test --release -p fandhe-ai-autodiff --lib conv_pool
run_test tensor_core_conv_pool test --release -p fandhe-ai-tensor-core --lib conv_pool
run_test tensor_core_fusion test --release -p fandhe-ai-tensor-core --lib fusion
run_test example_unit test --release -p fandhe-ai --example c3_train_breakdown
build() { ( cd "$R/$1" && cargo build --release -p fandhe-ai --example c3_train_breakdown >>"$OUT/build-$1.log" 2>&1 ) || { log "ABORT build $1"; exit 7; }; }
bin() { echo "$R/$1/target/release/examples/c3_train_breakdown"; }
build $MAIN
verify() { # sha
  local o=$K/verify-$1.jsonl; rm -f "$o"
  "$(bin $1)" --device cpu --layer 0 --seq-len 135 --verify-fused 60 --out "$o" >"$K/verify-$1.stdout" 2>&1; local rc=$?
  log "verify-fused $1 rc=$rc"; echo "verify $1 rc=$rc" >>"$K/summary.txt"; [ $rc -eq 0 ] || k1fail=1
}
verify $MAIN
if [ $k1fail -ne 0 ]; then log "K1 FAIL -> stop (no measurement)"; echo k1fail >"$OUT/K1FAIL"; exit 10; fi
log "K1 pass for $MAIN"
build $CTRL
shasum -a 256 "$(bin $CTRL)" "$(bin $MAIN)" | sed "s#$R/##" >"$OUT/bin-sha256.txt"

# ---- 測定 ----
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
run_one() { # phase round arm sha flag
  local ph=$1 r=$2 arm=$3 s=$4 fl=$5 try=0 f d="$OUT/$1/r$2-$3.jsonl"
  mkdir -p "$OUT/$ph"
  while :; do
    rm -f "$d"; spotlight_wait; gate_pre "$ph r$r $arm"
    log "start $ph r$r $arm try=$try"
    if [ -n "$fl" ]; then f="--fused-pool $fl"; else f=""; fi
    if "$(bin $s)" --device cpu --layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add $f --out "$d" >"$OUT/$ph/r$r-$arm.stdout" 2>&1 \
      && gate_post "$ph r$r $arm"; then break; fi
    log "discard $ph r$r $arm try=$try"; [ -f "$d" ] && mv "$d" "$OUT/$ph/discarded-r$r-$arm-try$try.jsonl"
    try=$((try+1)); [ $try -ge 3 ] && { log "ABORT retries $ph r$r $arm"; exit 6; }
  done
  log "done $ph r$r $arm"
}
phase() { # name sha
  local ph=$1 s=$2 r=1
  while [ $r -le 5 ]; do
    if [ $((r % 2)) -eq 1 ]; then
      run_one $ph $r off $s off; run_one $ph $r on $s on; run_one $ph $r ctrl $CTRL ""
    else
      run_one $ph $r ctrl $CTRL ""; run_one $ph $r on $s on; run_one $ph $r off $s off
    fi
    r=$((r+1))
  done
}
phase main $MAIN
log "ALL DONE"; echo done >"$OUT/ALLDONE"
