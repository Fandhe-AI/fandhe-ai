#!/usr/bin/env bash
# #5287 の確認（Mac mini 側）。使い方: verify.sh <作業先ディレクトリ>
# - 前提: <作業先>/src に試作ブランチを git archive で展開済み。
# - 1 回目の hw-lock（owner claude-5287）でビルドと --verify-replay 60 を 4 通り、2 回目の lock でテストを流す。
# - 時間は測らない（正式な比較は #5290・#5291）。
set -u
export PATH=$HOME/.cargo/bin:$PATH
B=$1; S=$B/src; OUT=$B/out; mkdir -p "$OUT"; LOG=$OUT/verify.log
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER="claude-5287"
take() { local i=0; while ! mkdir "$LOCK" 2>/dev/null; do i=$((i+1)); [ $i -ge 360 ] && { log "ABORT lock busy"; exit 4; }; sleep 15; done
  echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"; log "lock acquired"; }
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'log signal; exit 9' HUP INT TERM

take
cd "$S" || exit 2
cargo build --release --locked -p fandhe-ai --example c3_train_breakdown >"$OUT/build.log" 2>&1 || { log "ABORT build"; exit 7; }
BIN=$S/target/release/examples/c3_train_breakdown
FULL=(--replay on --replay-lowering b --replay-wait spin)
run() { # 名前 引数...
  local n=$1; shift
  ( ulimit -n 4096; "$BIN" --device metal --layer 0 --seq-len 135 --fused-pool public "${FULL[@]}" "$@" --verify-replay 60 --out "$OUT/verify-$n.jsonl" >"$OUT/verify-$n.stdout" 2>&1 ); local rc=$?
  local pass=false; tail -n 1 "$OUT/verify-$n.jsonl" | grep -q '"kind":"verify_replay".*"pass":true' && pass=true
  log "verify-$n rc=$rc pass=$pass"; echo "verify-$n rc=$rc pass=$pass" >>"$OUT/summary.txt"
}
run base-noprefetch
run prefetch-l2-maskoff --replay-prefetch l2
run prefetch-l2-maskoff-explicit --replay-prefetch l2 --replay-prefetch-mask off
run prefetch-l2-maskon --replay-prefetch l2 --replay-prefetch-mask on
release

take
( ulimit -n 4096
  cargo test --release --locked -p fandhe-ai-autodiff --lib replay >"$OUT/test-autodiff-replay.log" 2>&1; echo "autodiff-replay rc=$?" | tee -a "$OUT/summary.txt"
  cargo test --release --locked -p fandhe-ai --example c3_train_breakdown >"$OUT/test-example.log" 2>&1; echo "example rc=$?" | tee -a "$OUT/summary.txt"
  cargo test --release --locked -p fandhe-ai --test replay_c3_metal -- --ignored >"$OUT/test-replay-c3-metal.log" 2>&1; echo "replay_c3_metal rc=$?" | tee -a "$OUT/summary.txt"
)
release
echo done >"$OUT/VERIFY_DONE"; log "DONE"
