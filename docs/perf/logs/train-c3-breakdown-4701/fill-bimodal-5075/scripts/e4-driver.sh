#!/usr/bin/env bash
# #5075 の切り分け: 実行ごとの /usr/bin/time -l（命令数・サイクル・ページ）を step と並べる。元は driver.sh。CPU・mask fill・系列長 135 の step を、a2fbb2573（前）と e809fc132（後）で同じ回に交互に測る。
# 層 0 と層 a を 5 round。奇数 round は前→後、偶数 round は後→前。各 run の前後に ps ゲートを通し、hw-lock を全体で持つ。
set -u
export PATH=$HOME/.cargo/bin:$PATH
R=$HOME/c3-5075; OUT=$R/out4; mkdir -p "$OUT"; LOG=$OUT/driver.log; GATE=$R/ps_gate_c3_4833.sh
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
LOCK=$HOME/work/.fandhe-hw-lock; OWNER="claude-5075d-$$"; i=0
while ! mkdir "$LOCK" 2>/dev/null; do i=$((i+1)); [ $i -ge 1080 ] && { log "ABORT lock busy"; exit 4; }; sleep 10; done
echo "$OWNER $(date -u +%FT%TZ)" >"$LOCK/owner"; log "lock acquired"
release() { if [ "$(cut -d' ' -f1 "$LOCK/owner" 2>/dev/null)" = "$OWNER" ]; then rm -f "$LOCK/owner"; rmdir "$LOCK" && log "lock released"; fi; }
trap release EXIT; trap 'log signal; exit 9' HUP INT TERM
calm() { local i=0 c; while :; do c=$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ {s+=$1} END{print s+0}')
  [ "$(awk -v c="$c" 'BEGIN{print (c<5)?1:0}')" = 1 ] && return 0; i=$((i+1)); [ $i -ge 180 ] && { log "ABORT spotlight"; exit 3; }; sleep 10; done; }

mdscpu() { ps -axo time=,comm= | awk '/mds_stores|mdworker_shared|Metadata.framework.*mds$/ {n=split($1,a,":"); t=0; for(i=1;i<=n;i++) t=t*60+a[i]; s+=t} END{printf "%.2f", s}'; }
pre() { local i=0; while ! "$GATE" "$OUT/gate_outer.log" "pre $1" 10; do i=$((i+1)); log "gate fired pre $1"; [ $i -ge 60 ] && { log "ABORT gate"; exit 5; }; sleep 30; done; }
one() { local r=$1 s=$2 d="$OUT/a-r$1-$2" m0 m1; calm; pre "r$r $s"; m0=$(mdscpu)
  /usr/bin/time -l "$R/diag/$s/target/release/examples/c3_train_breakdown" --device cpu --layer a --seq-len 135 --steps 60 --warmup 10 --mask-mode fill --out "$d.jsonl" >/dev/null 2>"$d.time" || { log "ABORT run"; exit 6; }
  m1=$(mdscpu); log "done r$r $s spotlight_cpu_s $m0 -> $m1"; }
for r in $(seq 1 20); do if [ $((r%2)) -eq 1 ]; then one $r a2fbb2573; one $r e809fc132; else one $r e809fc132; one $r a2fbb2573; fi; done
log "ALL DONE"; echo done >"$OUT/ALLDONE"
