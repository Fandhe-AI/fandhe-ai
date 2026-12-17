#!/usr/bin/env bash
# #5221 の Mac mini 側の駆動（PROCEDURE.txt の 0〜3）。型は ../replay-2a-b/driver.sh（#5187）。使い方: driver.sh <sha>
# - 前提: $HOME/c3-5221/src に <sha> を、$HOME/c3-5221/proto に試作 14a96d0b9 を git archive で展開済み。
# - hw-lock（$HOME/work/.fandhe-hw-lock）を全体で持つ。ほかの owner が持っていれば待つ（消さない）。
# - base・split・count の 3 バイナリは src にパッチを当てて順に作り、当てたパッチは戻す（リポジトリには触れない）。
# - 事後ゲートが発火した run は捨てて取り直す（最大 3 回）。UTC の暦日が変わったら中断する。
set -u
export PATH=$HOME/.cargo/bin:$PATH
SHA=$1; B=$HOME/c3-5221; S=$B/src; OUT=$B/out; POUT=$B/proto-out
HERE=$S/docs/perf/logs/train-c3-breakdown-4701/replay-2a-b-kernels
mkdir -p "$OUT/k" "$OUT/count" "$OUT/trace" "$B/bin" "$POUT"; LOG=$OUT/driver.log
SC=$S/scripts/bench/framework-compare; export C3_SC=$SC C3_NO_THREAD_ACTIVITY=1 C3_EXTRA_TABLES=metal-application-encoders-list
G2=$HOME/c3-yardstick/sc2/ps_gate_allusers.sh
START_DAY=$(date -u +%F)
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
day_check() { [ "$(date -u +%F)" = "$START_DAY" ] || { log "ABORT UTC day changed"; exit 11; }; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER="claude-5221-$$"; i=0
while ! mkdir "$LOCK" 2>/dev/null; do
  i=$((i+1)); [ $i -ge 360 ] && { log "ABORT lock busy"; exit 4; }; sleep 10
done
echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"
log "lock acquired start_day=$START_DAY sha=$SHA"
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'log signal; exit 9' HUP INT TERM

build() { # name [patch]
  if [ -n "${2:-}" ]; then ( cd "$S" && patch -p1 <"$HERE/$2" >/dev/null ) || { log "ABORT patch $2"; exit 7; }; fi
  ( cd "$S" && cargo build --release --locked -p fandhe-ai --example c3_train_breakdown >"$OUT/build-$1.log" 2>&1 ) || { log "ABORT build $1"; exit 7; }
  # プロセス名で cb を選ぶため、ファイル名は c3_train_breakdown のまま置く（kernels_5221.py の PROC）。
  mkdir -p "$B/bin/$1" && cp "$S/target/release/examples/c3_train_breakdown" "$B/bin/$1/c3_train_breakdown"
  if [ -n "${2:-}" ]; then ( cd "$S" && patch -R -p1 <"$HERE/$2" >/dev/null ) || { log "ABORT unpatch $2"; exit 7; }; fi
  log "built $1"
}
build base; build split split.patch; build count count.patch
( cd "$B/proto" && cargo test --release --locked -p fandhe-ai-backend-metal --lib --no-run >"$OUT/build-proto.log" 2>&1 ) || { log "ABORT build proto"; exit 7; }
log "built proto"
cp "$SC/run_gpu_trace_c3_4972.sh" "$B/rec.sh" && patch "$B/rec.sh" <"$S/docs/perf/logs/train-c3-breakdown-4701/replay-2a-b/rec.sh.patch" >/dev/null || { log "ABORT patch rec.sh"; exit 7; }
{ for b in base split count; do echo "$(shasum -a 256 "$B/bin/$b/c3_train_breakdown" | cut -d' ' -f1)  c3_train_breakdown $SHA ($b)"; done
  for f in split.patch count.patch kernels_5221.py driver.sh; do echo "$(shasum -a 256 "$HERE/$f" | cut -d' ' -f1)  $f"; done
  echo "$(shasum -a 256 "$B/rec.sh" | cut -d' ' -f1)  rec.sh (run_gpu_trace_c3_4972.sh + ../replay-2a-b/rec.sh.patch)"
  echo "$(shasum -a 256 "$SC/ps_gate_c3_4833.sh" | cut -d' ' -f1)  ps_gate_c3_4833.sh (repo)"
  echo "$(shasum -a 256 "$G2" | cut -d' ' -f1)  ps_gate_allusers.sh (local)"; } >"$OUT/bin-sha256.txt"

calm() { local i=0 c; while :; do c=$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ {s+=$1} END{print s+0}')
  [ "$(awk -v c="$c" 'BEGIN{print (c<5)?1:0}')" = 1 ] && return 0; i=$((i+1)); [ $i -ge 180 ] && { log "ABORT spotlight"; exit 3; }; sleep 10; done; }
gates() { "$SC/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "$1" && "$G2" "$OUT/gate_outer2.log" "$1" 10; }
pre() { local i=0; while ! gates "pre $1"; do i=$((i+1)); log "gate fired pre $1"; [ $i -ge 40 ] && { log "ABORT gate"; exit 5; }; sleep 60; done; }
C=(--device metal --layer 0 --seq-len 135 --fused-pool public --replay on)

# 0. 正しさ
fail=0
for b in base split; do
  n="verify-replay-metal-b-$b"; day_check; calm; pre "$n"
  "$B/bin/$b/c3_train_breakdown" "${C[@]}" --replay-lowering b --verify-replay 60 --out "$OUT/k/$n.jsonl" >"$OUT/k/$n.stdout" 2>&1; rc=$?
  pass=false; tail -n 1 "$OUT/k/$n.jsonl" | grep -q '"kind":"verify_replay".*"pass":true' && pass=true
  log "$n rc=$rc pass=$pass"; { [ $rc -eq 0 ] && [ $pass = true ]; } || fail=1
done
[ $fail -eq 0 ] || { log "CORRECTNESS FAIL -> stop"; exit 10; }

# 1. info の読み出し回数（2 回）
for c in c1 c2; do
  day_check; calm; pre "count $c"
  C3_5221_COUNT_OUT=$OUT/count/$c.jsonl "$B/bin/count/c3_train_breakdown" "${C[@]}" --replay-lowering b --mask-mode add --steps 60 --warmup 10 \
    --out "$OUT/count/$c-step.jsonl" >"$OUT/count/$c.stdout" 2>&1; rc=$?
  log "count $c rc=$rc lines=$(wc -l <"$OUT/count/$c.jsonl" | tr -d ' ')"; [ $rc -eq 0 ] || { log "ABORT count"; exit 10; }
done

# 2. カーネル別の GPU 時間
free() { df -g "$HOME" | awk 'NR==2{print $4}'; }
trace_one() { # label arm
  local lab=$1 arm=$2 try=0 bin lw=b
  case $arm in bsplit) bin=$B/bin/split/c3_train_breakdown ;; bbase) bin=$B/bin/base/c3_train_breakdown ;; abase) bin=$B/bin/base/c3_train_breakdown; lw="" ;; esac
  while :; do
    day_check; [ "$(free)" -ge 10 ] || { log "ABORT disk"; exit 8; }
    calm; pre "trace $lab"; log "start trace $lab try=$try"
    if C3_FUSED_POOL=public C3_REPLAY=on C3_REPLAY_LOWERING=$lw bash "$B/rec.sh" "$bin" "$OUT/trace" "$lab" 0 add 40 10 >>"$OUT/rec.log" 2>&1 && gates "post trace $lab"; then break; fi
    log "discard trace $lab try=$try"; mkdir -p "$OUT/trace-discarded"; [ -d "$OUT/trace/$lab" ] && mv "$OUT/trace/$lab" "$OUT/trace-discarded/$lab-$try"
    try=$((try+1)); [ $try -ge 3 ] && { log "ABORT trace retries $lab"; exit 5; }
  done
  python3 -I "$HERE/kernels_5221.py" extract "$OUT/trace/$lab" >>"$OUT/rec.log" 2>&1 || { log "ABORT extract $lab"; exit 5; }
  rm -f "$OUT/trace/$lab"/*.xml.gz; log "done trace $lab"
}
P0=(bsplit bbase abase); s=0
for r in 1 2 3; do for ab in a b; do
  for j in 0 1 2; do p=${P0[$(( (s + j) % 3 ))]}; trace_one "$p-r$r-$ab" "$p"; done
  s=$((s+1))
done; done

# 3. 試作 v12（参考）
for r in 1 2 3; do
  try=0
  while :; do
    day_check; calm; pre "proto r$r"; log "start proto r$r try=$try"; rm -f "$POUT/r$r.jsonl"
    ( cd "$B/proto" && PROTO_CI=1 PROTO_CI_VARS=v12 PROTO_CI_MASKS=add PROTO_CI_SPLIT=1 PROTO_CI_SKIP_VERIFY=1 \
        PROTO_CI_WARMUP=10 PROTO_CI_STEPS=40 PROTO_CI_OUT=$POUT/r$r.jsonl \
        cargo test --release --locked -p fandhe-ai-backend-metal --lib proto_c3_stage2::ideal -- --ignored --nocapture --test-threads=1 ) \
      >"$POUT/r$r.stdout" 2>&1 && gates "post proto r$r" && break
    log "discard proto r$r try=$try"; [ -f "$POUT/r$r.jsonl" ] && mv "$POUT/r$r.jsonl" "$POUT/discarded-r$r-$try.txt"
    try=$((try+1)); [ $try -ge 3 ] && { log "ABORT proto retries"; exit 6; }
  done
  log "done proto r$r"
done
python3 -I "$HERE/kernels_5221.py" aggregate "$OUT" "$POUT" >"$OUT/aggregate.txt" 2>&1 || { log "ABORT aggregate rc=$?"; exit 7; }
log "ALL DONE"; echo done >"$OUT/ALLDONE"
