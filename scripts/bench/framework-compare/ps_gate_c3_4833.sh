#!/usr/bin/env bash
# イシュー #4833: 計測の前後に、ほかのジョブが CPU を使っていないかを確かめる ps ゲート（macOS）。
# - 使い方: ps_gate_c3_4833.sh <logfile> <label> [window-s（既定 30）]
# - 記録: load と %CPU 上位 12（pid・%CPU・comm。ユーザー名は書かず /Users/<名前> は <home> に伏せる）と、
#   自分以外の常駐プロセスのうち窓内で CPU 時間が増えたものの平均 %CPU。
# - 停止条件（終了コード 1）: 自分以外のプロセスで、
#   (a) 名前が cargo・rustc・c3_train・python・wgpu・caffeinate・ollama・swift のいずれかを含む（即時）、
#   (b) 窓内の CPU 時間の平均が 5% 以上で、OS 配下（/System・/usr・/sbin・/Library/Apple・kernel_task・
#       sshd-session）でないもの、または仮想マシン（Virtualization）。
#   OS デーモン（mds_stores 等）は止めずに記録だけ残す。瞬間値ではなく窓の平均で判定する。
set -euo pipefail

LOG=${1:?logfile}
LABEL=${2:?label}
WIN=${3:-30}
case "$WIN" in *[!0-9]*) echo "bad window" >&2; exit 2 ;; esac
me=$(id -un)
anon() { sed -E -e 's#/Users/[^/ ]+#<home>#g' -e "s#$me#<user>#g" -e "s#$(hostname -s)#<host>#g"; }
# pid user cpu秒 comm（ps の time は [[dd-]hh:]mm:ss.ss）
snap() {
  ps -axo pid=,user=,time=,comm= | awk '{
    n=split($3,t,/[-:]/); s=0; for(i=1;i<=n;i++) s=s*60+t[i]
    if ($3 ~ /-/) s=t[1]*86400+t[2]*3600+t[3]*60+t[4]
    pid=$1; u=$2; comm=$0; sub(/^ *[0-9]+ +[^ ]+ +[^ ]+ +/, "", comm); print pid, u, s, comm }'
}
tmp=$(mktemp -d "$HOME/c3gate.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

snap >"$tmp/a"
sleep "$WIN"
snap >"$tmp/b"
{
  echo "== $LABEL $(date -u +%FT%TZ) load=$(sysctl -n vm.loadavg) window=${WIN}s"
  ps -axo pid=,pcpu=,comm= | sort -k2 -rn | head -12 | anon
} >>"$LOG" || true

res=$(awk -v me="$me" -v w="$WIN" '
  NR==FNR { a[$1]=$3; next }
  $2 == me { next }
  {
    pid=$1; comm=$0; sub(/^ *[0-9]+ +[^ ]+ +[^ ]+ +/, "", comm)
    # 窓内に起動した PID は累積 CPU 時間を窓で割った値を下限の平均とする
    avg = (pid in a) ? ($3-a[pid])/w*100 : $3/w*100
    os = (comm ~ /^\/(System|usr|sbin|Library\/Apple)\// || comm == "kernel_task" || comm ~ /^sshd-session/)
    vm = (comm ~ /Virtualization/)
    tool = (comm ~ /(cargo|rustc|c3_train|python|wgpu|caffeinate|ollama|swift)/)
    if (tool || (avg >= 5 && (vm || !os))) printf "STOP %s %.2f%% %s\n", pid, avg, comm
    else if (avg >= 0.05 && (vm || !os)) printf "other %s %.2f%% %s\n", pid, avg, comm
  }' "$tmp/a" "$tmp/b" | anon)
[[ -n "$res" ]] && echo "$res" >>"$LOG"
if grep -q '^STOP' <<<"$res"; then
  echo "STOP: other job" | tee -a "$LOG" >&2
  exit 1
fi
echo "gate ok" >>"$LOG"
