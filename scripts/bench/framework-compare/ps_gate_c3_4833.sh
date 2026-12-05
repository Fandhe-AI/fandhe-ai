#!/usr/bin/env bash
# イシュー #4833: 計測の前後に、ほかのジョブが CPU を使っていないかを確かめる ps ゲート（macOS）。
# - 使い方: ps_gate_c3_4833.sh <logfile> <label>
# - 記録: load と %CPU 上位 12（pid・%CPU・comm。ユーザー名は書かず /Users/<名前> は <home> に伏せる）
# - 停止条件（終了コード 1）: 自分以外のプロセスで、(a) OS 配下（/System・/usr・/sbin・/Library/Apple・
#   kernel_task・sshd-session）でないものが %CPU >= 5、(b) 仮想マシン（Virtualization）が %CPU >= 5、
#   (c) 名前が cargo・rustc・c3_train・python・wgpu・caffeinate・ollama・swift のいずれかを含む。
#   OS デーモン（mds_stores 等）は止めずに記録だけ残す。
set -euo pipefail

LOG=${1:?logfile}
LABEL=${2:?label}
me=$(id -un)
anon() { sed -E -e 's#/Users/[^/ ]+#<home>#g' -e "s#$me#<user>#g" -e "s#$(hostname -s)#<host>#g"; }

{
  echo "== $LABEL $(date -u +%FT%TZ) load=$(sysctl -n vm.loadavg)"
  ps -axo pid=,pcpu=,comm= | sort -k2 -rn | head -12 | anon
} >>"$LOG" || true

bad=$(ps -axo pid=,user=,pcpu=,comm= | awk -v me="$me" '
  $2 == me { next }
  {
    pid=$1; cpu=$3+0; comm=$0; sub(/^ *[0-9]+ +[^ ]+ +[0-9.]+ +/, "", comm)
    os = (comm ~ /^\/(System|usr|sbin|Library\/Apple)\// || comm == "kernel_task" || comm ~ /^sshd-session/)
    vm = (comm ~ /Virtualization/)
    tool = (comm ~ /(cargo|rustc|c3_train|python|wgpu|caffeinate|ollama|swift)/)
    if (tool || (cpu >= 5 && (vm || !os))) print pid, cpu, comm
  }' | anon)
if [[ -n "$bad" ]]; then
  { echo "STOP: other job"; echo "$bad"; } | tee -a "$LOG" >&2
  exit 1
fi
echo "gate ok" >>"$LOG"
