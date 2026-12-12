#!/usr/bin/env bash
# 融合 Op 段 1（#5130）の Mac mini の測定。規則は fused-pool-stage1/RULE.txt。hw-lock を 1 回取って全体で持つ。
# 使い方: mac-driver.sh <sha>。経路は同じバイナリの --fused-pool off（通常の合成）／on（段 0 の入口）／public（公開メソッド）、
# 対照 d349bf233 のバイナリにはフラグがない。奇数 round は off→on→public→ctrl、偶数 round は逆順。各 run の前後に ps ゲートを通す。
set -u
export PATH=$HOME/.cargo/bin:$PATH
SHA=$1; CTRL=d349bf233; R=$HOME/c3-stage1; SRC=$R/$SHA/src; CSRC=$HOME/c3-stage0/$CTRL; OUT=$R/$SHA/out; mkdir -p "$OUT/k"
SC=$SRC/scripts/bench/framework-compare; LOG=$OUT/driver.log
BIN=$SRC/target/release/examples/c3_train_breakdown; CBIN=$CSRC/target/release/examples/c3_train_breakdown
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER="claude-stage1-mac-$$"; i=0
while ! mkdir "$LOCK" 2>/dev/null; do i=$((i+1)); [ $i -ge 360 ] && { log "ABORT lock busy"; exit 4; }; sleep 10; done
echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"; log "lock acquired"
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'log signal; exit 9' HUP INT TERM
cd "$SRC" || exit 2
fail=0
t() { local n=$1; shift; cargo "$@" >"$OUT/k/$n.log" 2>&1; local rc=$?; log "test $n rc=$rc"; echo "$n rc=$rc" >>"$OUT/k/summary.txt"; [ $rc -eq 0 ] || fail=1; }
t cpu_parity test --release -p fandhe-ai-backend-cpu --test conv_pool_fused_parity --test conv_pool_fused_capability --test conv1d_relu_masked_max -- --include-ignored --test-threads=1
t metal_parity test --release -p fandhe-ai-backend-metal --test conv_pool_fused_parity -- --include-ignored --test-threads=1
t facade_metal test --release -p fandhe-ai --test conv1d_relu_masked_max_facade -- --include-ignored --skip cuda --test-threads=1
t example test --release -p fandhe-ai --example c3_train_breakdown
cargo build --release -p fandhe-ai --example c3_train_breakdown >"$OUT/build-$SHA.log" 2>&1 || { log "ABORT build"; exit 7; }
( cd "$CSRC" && cargo build --release -p fandhe-ai --example c3_train_breakdown >"$OUT/build-$CTRL.log" 2>&1 ) || { log "ABORT build ctrl"; exit 7; }
v() { local n=$1; shift; "$BIN" --layer 0 --seq-len 135 --fused-pool public --verify-fused 60 "$@" --out "$OUT/k/verify-$n.jsonl" >"$OUT/k/verify-$n.stdout" 2>&1; local rc=$?; log "verify $n rc=$rc"; echo "verify-$n rc=$rc" >>"$OUT/k/summary.txt"; [ $rc -eq 0 ] || fail=1; }
v cpu --device cpu; v metal --device metal; v metal124 --device metal --channels 124 --verify-expect fallback
[ $fail -eq 0 ] || { log "CORRECTNESS FAIL -> stop"; exit 10; }
echo "$(shasum -a 256 "$BIN" | cut -d' ' -f1)  $SHA/c3_train_breakdown" >"$OUT/bin-sha256.txt"
echo "$(shasum -a 256 "$CBIN" | cut -d' ' -f1)  $CTRL/c3_train_breakdown" >>"$OUT/bin-sha256.txt"
calm() { local i=0 c; while :; do c=$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ {s+=$1} END{print s+0}')
  [ "$(awk -v c="$c" 'BEGIN{print (c<5)?1:0}')" = 1 ] && return 0; i=$((i+1)); [ $i -ge 180 ] && { log "ABORT spotlight"; exit 3; }; sleep 10; done; }
pre() { local i=0; while ! "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "pre $1"; do i=$((i+1)); log "gate fired pre $1"; [ $i -ge 40 ] && { log "ABORT gate"; exit 5; }; sleep 60; done; }
one() { # phase round arm
  local ph=$1 r=$2 a=$3 try=0 b=$BIN d="$OUT/$1/r$2-$3.jsonl"; local -a x=(--fused-pool "$a"); mkdir -p "$OUT/$ph"
  [ "$a" = ctrl ] && { b=$CBIN; x=(); }
  [ "$ph" = metal124 ] && x+=(--channels 124)
  while :; do
    rm -f "$d"; calm; pre "$ph r$r $a"; log "start $ph r$r $a try=$try"
    if "$b" --device "${ph%124}" --layer 0 --seq-len 135 --steps 60 --warmup 10 --mask-mode add ${x[@]+"${x[@]}"} --out "$d" >"$OUT/$ph/r$r-$a.stdout" 2>&1 \
      && "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "post $ph r$r $a"; then break; fi
    log "discard $ph r$r $a try=$try"; [ -f "$d" ] && mv "$d" "$OUT/$ph/discarded-r$r-$a-$try.jsonl"
    try=$((try+1)); [ $try -ge 3 ] && { log "ABORT retries"; exit 6; }
  done; log "done $ph r$r $a"; }
phase() { local ph=$1 r a; shift; local rev=""; for a in "$@"; do rev="$a $rev"; done
  for r in 1 2 3 4 5; do if [ $((r%2)) -eq 1 ]; then for a in "$@"; do one "$ph" $r "$a"; done; else for a in $rev; do one "$ph" $r "$a"; done; fi; done; }
phase cpu off on public ctrl
phase metal off on public ctrl
phase metal124 off public
log "ALL DONE"; echo done >"$OUT/ALLDONE"
