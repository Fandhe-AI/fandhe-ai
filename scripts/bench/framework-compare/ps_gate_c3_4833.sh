#!/usr/bin/env bash
# イシュー #4833・#5046: 計測の前後に、ほかのジョブが CPU を使っていないかを確かめる ps ゲート（macOS）。
# - 使い方: ps_gate_c3_4833.sh <logfile> <label> [window-s（既定 30）] / ps_gate_c3_4833.sh --self-test
# - 記録: load と %CPU 上位 12（pid・%CPU・comm。ユーザー名は書かず /Users/<名前> は <home> に伏せる）と、
#   除外対象以外の常駐プロセスのうち窓内で CPU 時間が増えたものの平均 %CPU。
# - 除外対象: このゲートの祖先（呼び出し元スクリプト・起動シェル等）とゲート自身の子孫（ps・sleep・awk）だけ。
#   同じユーザーの別ジョブも検査対象（ユーザー名では除外しない）。
# - 停止条件（終了コード 1）: 除外対象以外のプロセスで、
#   (a) 名前が cargo・rustc・c3_train・python・wgpu・caffeinate・ollama・swift のいずれかを含む（即時）、
#   (b) 窓内の CPU 時間の平均が 5% 以上で、OS 配下（/System・/usr・/sbin・/Library/Apple・kernel_task・
#       sshd-session）でないもの、または仮想マシン（Virtualization）。
#   OS デーモン（mds_stores 等）は止めずに記録だけ残す。瞬間値ではなく窓の平均で判定する。
# - 終了コード: 0 通過・1 停止・2 窓が不正。プロセスへのシグナルは送らない。
set -euo pipefail

# judge <a> <b> <window-s> <selfpid>: スナップショット（pid ppid user cpu秒 comm）2 つから STOP/other 行を出す。
judge() {
  awk -v w="$3" -v self="$4" '
    NR==FNR { a[$1]=$4; pa[$1]=$2; next }
    {
      pid=$1; n++; ids[n]=pid; pp[pid]=$2; cpu[pid]=$4
      comm=$0; sub(/^ *[0-9]+ +[0-9]+ +[^ ]+ +[^ ]+ +/, "", comm); cm[pid]=comm
    }
    function parent(p) { return (p in pp) ? pp[p] : ((p in pa) ? pa[p] : 0) }
    END {
      # 祖先（self 含む）。深さ上限で循環を打ち切る
      p = self
      for (d = 0; d < 64 && p > 0; d++) { excl[p] = 1; p = parent(p) }
      for (k = 1; k <= n; k++) {
        pid = ids[k]; p = pid; skip = 0
        for (d = 0; d < 64 && p > 0; d++) { if (p == self) { skip = 1; break } p = parent(p) }
        if (skip || (pid in excl)) continue
        comm = cm[pid]
        # 窓内に起動した PID は累積 CPU 時間を窓で割った値を下限の平均とする
        avg = (pid in a) ? (cpu[pid]-a[pid])/w*100 : cpu[pid]/w*100
        os = (comm ~ /^\/(System|usr|sbin|Library\/Apple)\// || comm == "kernel_task" || comm ~ /^sshd-session/)
        vm = (comm ~ /Virtualization/)
        tool = (comm ~ /(cargo|rustc|c3_train|python|wgpu|caffeinate|ollama|swift)/)
        if (tool || (avg >= 5 && (vm || !os))) printf "STOP %s %.2f%% %s\n", pid, avg, comm
        else if (avg >= 0.05 && (vm || !os)) printf "other %s %.2f%% %s\n", pid, avg, comm
      }
    }' "$1" "$2"
}

# decide: judge の出力（標準入力）に STOP があれば 1、なければ 0。
decide() { if grep -q '^STOP'; then return 1; fi; return 0; }

self_test() {
  local fail=0 out rc; d=""
  d=$(mktemp -d "${TMPDIR:-/tmp}/c3gate-selftest.XXXXXX")
  trap 'rm -rf "${d:-}"' EXIT
  # 偽の ps 出力: pid ppid user cpu秒 comm。ゲート=100 → run スクリプト=90 → シェル=80 → sshd=70
  cat >"$d/a" <<'E'
70 1 alice 10 sshd-session
80 70 alice 10 -zsh
90 80 alice 100 /bin/bash c3_train_run
100 90 alice 1 bash
200 1 alice 50 idle_helper
201 1 alice 50 low_proc
202 1 alice 50 mid_proc
203 1 alice 50 /usr/sbin/mds_stores
300 1 bob 50 /usr/libexec/daemond
E
  cat >"$d/b" <<'E'
70 1 alice 10 sshd-session
80 70 alice 10 -zsh
90 80 alice 130 /bin/bash c3_train_run
100 90 alice 2 bash
110 100 alice 1 ps
111 100 alice 1 sleep
112 100 alice 1 awk
200 1 alice 50 idle_helper
201 1 alice 50.004 low_proc
202 1 alice 50.2 mid_proc
203 1 alice 80 /usr/sbin/mds_stores
300 1 bob 50 /usr/libexec/daemond
400 1 alice 3 cargo
401 1 alice 40 benign_busy
402 1 bob 4 cargo
403 1 bob 30 kernel_task
E
  out=$(judge "$d/a" "$d/b" 10 100)
  chk() { if ! grep -Eq "$2" <<<"$out"; then echo "FAIL: $1" >&2; fail=1; fi; }
  nochk() { if grep -Eq "$2" <<<"$out"; then echo "FAIL: $1" >&2; fail=1; fi; }
  chk "同一ユーザーの別ジョブ cargo で STOP" '^STOP 400 .* cargo$'
  chk "同一ユーザーの高 CPU（名前は無害）で STOP" '^STOP 401 '
  chk "他ユーザーの cargo で STOP" '^STOP 402 '
  nochk "OS 配下の kernel_task は STOP も記録もしない" '^(STOP|other) 403 '
  nochk "祖先（c3_train を含む run スクリプト）が除外される" '^(STOP|other) (70|80|90|100) '
  nochk "ゲート自身の子孫（ps・sleep・awk）が除外される" '^(STOP|other) (110|111|112) '
  nochk "OS 配下は STOP しない" '^STOP (203|300) '
  chk "0.05% 以上 5% 未満は other" '^other 202 '
  nochk "0.05% 未満は記録しない" '^(STOP|other) 201 '
  nochk "低 CPU が STOP" '^STOP (200|201|202) '
  # 循環 ppid でも終わる（深さ上限）
  printf '100 90 alice 1 bash\n90 100 alice 1 bash\n500 501 alice 1 x\n501 500 alice 1 y\n' >"$d/ca"
  printf '100 90 alice 2 bash\n90 100 alice 2 bash\n500 501 alice 1 x\n501 500 alice 1 y\n' >"$d/cb"
  if ! judge "$d/ca" "$d/cb" 10 100 >/dev/null; then echo "FAIL: 循環 ppid" >&2; fail=1; fi
  # 終了コード: 別ジョブありで 1、祖先と自分の子だけなら 0
  rc=0; judge "$d/a" "$d/b" 10 100 | decide || rc=$?
  [[ $rc -eq 1 ]] || { echo "FAIL: decide は別ジョブで 1 のはず（$rc）" >&2; fail=1; }
  head -7 "$d/b" >"$d/b2"; head -4 "$d/a" >"$d/a2"
  rc=0; judge "$d/a2" "$d/b2" 10 100 | decide || rc=$?
  [[ $rc -eq 0 ]] || { echo "FAIL: decide は自分の系統だけで 0 のはず（$rc）" >&2; fail=1; }
  if [[ $fail -eq 0 ]]; then echo ok; else return 1; fi
}

if [[ "${1:-}" == "--self-test" ]]; then self_test; exit $?; fi

LOG=${1:?logfile}
LABEL=${2:?label}
WIN=${3:-30}
case "$WIN" in *[!0-9]*) echo "bad window" >&2; exit 2 ;; esac
me=$(id -un)
anon() { sed -E -e 's#/Users/[^/ ]+#<home>#g' -e "s#$me#<user>#g" -e "s#$(hostname -s)#<host>#g"; }
# pid ppid user cpu秒 comm（ps の time は [[dd-]hh:]mm:ss.ss）
snap() {
  ps -axo pid=,ppid=,user=,time=,comm= | awk '{
    n=split($4,t,/[-:]/); s=0; for(i=1;i<=n;i++) s=s*60+t[i]
    if ($4 ~ /-/) s=t[1]*86400+t[2]*3600+t[3]*60+t[4]
    pid=$1; pp=$2; u=$3; comm=$0; sub(/^ *[0-9]+ +[0-9]+ +[^ ]+ +[^ ]+ +/, "", comm); print pid, pp, u, s, comm }'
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

res=$(judge "$tmp/a" "$tmp/b" "$WIN" "$$" | anon)
[[ -n "$res" ]] && echo "$res" >>"$LOG"
if ! decide <<<"$res"; then
  echo "STOP: other job" | tee -a "$LOG" >&2
  exit 1
fi
echo "gate ok" >>"$LOG"
