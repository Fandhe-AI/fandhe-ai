#!/usr/bin/env bash
# イシュー #5000: 1 条件の負荷と同時に powermetrics（gpu_power・100 ms・600 回）を記録する（macOS・bash 3.2 互換）。
# - 使い方: run_gpu_power_c3_5000.sh <c3_bin> <cbfc_bin> <outdir> <label> <cond> [round（既定 1。hold.jsonl の round）]
#   環境変数 C3_POWER_STEPS_ADD／C3_POWER_STEPS_FILL（数字・100〜20000）で c3 の負荷の step 数を上書きできる（未設定は下の既定。#5012）。
#   cond: idle | c3-add | c3-fill | burst-small-k16 | sync-small-g1000 | sync-small-g5000
# - sudo は sudoers で許可された固定引数の powermetrics だけを呼ぶ（引数を 1 つでも変えると拒否される）。
# - 負荷は powermetrics の 60 秒を覆う長さで回し、powermetrics の終了を wait してから負荷の終了を wait する。
# - 終了コード: 5 ps ゲートの発火・6 負荷が powermetrics より先に終わった・7 powermetrics／負荷の失敗。
# - 手順と判定規則: docs/perf/logs/train-c3-breakdown-4701/gpu-power-5000/PROCEDURE.txt
set -euo pipefail

C3=${1:?c3_bin}
CB=${2:?cbfc_bin}
OUT=${3:?outdir}
LABEL=${4:?label}
COND=${5:?cond}
ROUND=${6:-1}
for v in "$C3" "$CB" "$OUT"; do
  case "$v" in /*) ;; *) echo "path must be absolute" >&2; exit 2 ;; esac
  case "$v" in *[\"\'\\]*|*$'\n'*) echo "bad path" >&2; exit 2 ;; esac
done
case "$LABEL" in *[!A-Za-z0-9._-]*|""|.|..) echo "bad label" >&2; exit 2 ;; esac
case "$ROUND" in *[!0-9]*|""|0) echo "bad round" >&2; exit 2 ;; esac
case "$COND" in idle|c3-add|c3-fill|burst-small-k16|sync-small-g1000|sync-small-g5000) ;; *) echo "bad cond" >&2; exit 2 ;; esac
[[ -x "$C3" && -x "$CB" ]] || { echo "bin not executable" >&2; exit 2; }

# 負荷の長さ: powermetrics（600 × 100 ms ＋ 起動）を覆う 80 秒前後。C3 の step は add 約 32.6・fill 約 36.8 ms（§23）。
C3_STEPS_ADD=${C3_POWER_STEPS_ADD:-2500}
C3_STEPS_FILL=${C3_POWER_STEPS_FILL:-2200}
for v in "$C3_STEPS_ADD" "$C3_STEPS_FILL"; do
  case "$v" in *[!0-9]*|"") echo "bad steps" >&2; exit 2 ;; esac
  [[ ${#v} -le 5 && $v -ge 100 && $v -le 20000 ]] || { echo "steps out of range" >&2; exit 2; }
done
HOLD_SECONDS=80

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RUN="$OUT/$LABEL"
if [[ -e "$RUN" || -L "$RUN" ]]; then echo "run dir already exists: $RUN" >&2; exit 2; fi
mkdir -p "$OUT"
mkdir "$RUN"

me=$(id -un)
host=$(hostname -s)
cname=$(scutil --get ComputerName 2>/dev/null || true)
esc() { printf '%s' "$1" | sed -e 's/[][\.*^$+?(){}|#/\\]/\\&/g'; }
# Boot time は識別の手がかりになるため伏せる（集計には使わない）。
sed_args=(-e "s#/Users/[^/ \"]+#<home>#g" -e "s#^Boot time: .*#Boot time: <redacted>#")
[[ -z "$me" ]] || sed_args+=(-e "s#$(esc "$me")#<user>#g")
[[ -z "$host" ]] || sed_args+=(-e "s#$(esc "$host")#<host>#g")
[[ -z "$cname" ]] || sed_args+=(-e "s#$(esc "$cname")#<host>#g")
anon() { sed -E "${sed_args[@]}"; }
ts() { perl -MTime::HiRes=time -MPOSIX=strftime -e '$t=time; printf "%s.%03dZ\n", strftime("%Y-%m-%dT%H:%M:%S", gmtime($t)), ($t-int($t))*1000'; }
TIM="$RUN/timing.txt"

"$HERE/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "pre:$LABEL" 10 || { echo "ps gate fired (pre)" >&2; exit 5; }
{ echo "cond=$COND label=$LABEL steps_add=$C3_STEPS_ADD steps_fill=$C3_STEPS_FILL"; echo "load_pre=$(sysctl -n vm.loadavg)"; pmset -g therm 2>&1 | sed -n '1,6p'; } >"$TIM" || true

echo "pm_start=$(ts)" >>"$TIM"
# 出力は意図して実行ユーザーの権限のまま書く（root でファイルを作らない）。
# shellcheck disable=SC2024
sudo -n /usr/bin/powermetrics --samplers gpu_power -i 100 -n 600 >"$RUN/powermetrics.txt" 2>"$RUN/powermetrics.err" &
pm=$!

ld=""
if [[ "$COND" != "idle" ]]; then
  echo "load_start=$(ts)" >>"$TIM"
  case "$COND" in
    c3-add) "$C3" --device metal --layer 0 --seq-len 135 --steps "$C3_STEPS_ADD" --warmup 10 --mask-mode add \
              --out "$RUN/example.jsonl" >"$RUN/load.log" 2>&1 & ;;
    c3-fill) "$C3" --device metal --layer 0 --seq-len 135 --steps "$C3_STEPS_FILL" --warmup 10 --mask-mode fill \
              --out "$RUN/example.jsonl" >"$RUN/load.log" 2>&1 & ;;
    *) "$CB" --round="$ROUND" --out="$RUN/hold.jsonl" --hold="$COND" --seconds="$HOLD_SECONDS" >"$RUN/load.log" 2>&1 & ;;
  esac
  ld=$!
fi

rc_pm=0
wait "$pm" || rc_pm=$?
echo "pm_end=$(ts) pm_rc=$rc_pm" >>"$TIM"
early=0
rc_ld=0
if [[ -n "$ld" ]]; then
  # 自分が起動した子の生存確認だけに使う（シグナルは送らない）。
  kill -0 "$ld" 2>/dev/null || early=1
  wait "$ld" || rc_ld=$?
  echo "load_end=$(ts) load_rc=$rc_ld load_alive_at_pm_end=$((1 - early))" >>"$TIM"
fi
echo "load_post=$(sysctl -n vm.loadavg)" >>"$TIM"

gate_rc=0
"$HERE/ps_gate_c3_4833.sh" "$OUT/gate_outer.log" "post:$LABEL" 10 || gate_rc=5

anon <"$RUN/powermetrics.txt" | gzip -9 >"$RUN/powermetrics.txt.gz"
rm -f "$RUN/powermetrics.txt"
anon <"$RUN/powermetrics.err" >"$RUN/powermetrics.err.log"
rm -f "$RUN/powermetrics.err"
for f in load.log example.jsonl hold.jsonl; do
  [[ -f "$RUN/$f" ]] || continue
  anon <"$RUN/$f" >"$RUN/$f.anon"
  mv "$RUN/$f.anon" "$RUN/$f"
done
anon <"$TIM" >"$TIM.anon"
mv "$TIM.anon" "$TIM"

[[ $gate_rc -eq 0 ]] || { echo "ps gate fired (post)" >&2; exit 5; }
[[ $rc_pm -eq 0 && $rc_ld -eq 0 ]] || { echo "powermetrics or load failed" >&2; exit 7; }
[[ $early -eq 0 ]] || { echo "load ended before powermetrics" >&2; exit 6; }
echo "done $LABEL"
