#!/usr/bin/env bash
# #5141 の確認: main（base）と修正版（fix）を、CPU・層 a・系列長 135・mask fill と add で 20 round 交互に測る。
# 奇数 round は base が先、偶数 round は fix が先。各 run の前に ps ゲートと Spotlight の待ちを通し、hw-lock を全体で持つ。
set -u
export PATH=$HOME/.cargo/bin:$PATH
R=$HOME/c3-5141; OUT=$R/out; mkdir -p "$OUT"; LOG=$OUT/driver.log; GATE=$R/ps_gate_c3_4833.sh
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER="claude-5141-$$"; i=0
while ! mkdir "$LOCK" 2>/dev/null; do i=$((i+1)); [ $i -ge 1080 ] && { log "ABORT lock busy"; exit 4; }; sleep 10; done
echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"; log "lock acquired"
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'log signal; exit 9' HUP INT TERM
calm() { local i=0 c; while :; do c=$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ {s+=$1} END{print s+0}')
  [ "$(awk -v c="$c" 'BEGIN{print (c<5)?1:0}')" = 1 ] && return 0; i=$((i+1)); [ $i -ge 180 ] && { log "ABORT spotlight"; exit 3; }; sleep 10; done; }

mdscpu() { ps -axo time=,comm= | awk '/mds_stores|mdworker_shared|Metadata.framework.*mds$/ {n=split($1,a,":"); t=0; for(i=1;i<=n;i++) t=t*60+a[i]; s+=t} END{printf "%.2f", s}'; }
pre() { local i=0; while ! "$GATE" "$OUT/gate_outer.log" "pre $1" 10; do i=$((i+1)); log "gate fired pre $1"; [ $i -ge 60 ] && { log "ABORT gate"; exit 5; }; sleep 30; done; }
one() { local r=$1 s=$2 k=$3 d="$OUT/$3-r$1-$2" m0 m1; calm; pre "r$r $s $k"; m0=$(mdscpu)
  /usr/bin/time -l "$R/$s/target/release/examples/c3_train_breakdown" --device cpu --layer a --seq-len 135 --steps 60 --warmup 10 --mask-mode $k --out "$d.jsonl" >/dev/null 2>"$d.time" || { log "ABORT run"; exit 6; }
  m1=$(mdscpu); log "done r$r $s $k spotlight_cpu_s $m0 -> $m1"; }
for s in base fix; do ( cd "$R/$s" && cargo build --release -p fandhe-ai --example c3_train_breakdown >"$OUT/build-$s.log" 2>&1 ) || { log "ABORT build $s"; exit 7; }; done; log "build done"
for r in $(seq 1 20); do if [ $((r%2)) -eq 1 ]; then A=base; B=fix; else A=fix; B=base; fi; for k in fill add; do one $r $A $k; one $r $B $k; done; done
( cd "$R/fix" && cargo test --release -p fandhe-ai-backend-cpu --test fused_elementwise_parity >"$OUT/test-fix.log" 2>&1 ); log "test rc=$?"
log "ALL DONE"; echo done >"$OUT/ALLDONE"
