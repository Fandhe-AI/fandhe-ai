#!/usr/bin/env bash
# diag-g512 二分探索（診断。正式記録外）。事前登録（diag-g512.sh ヘッダに記載済みの規則）:
# 4 腕: V015=~/work/diag-g512-A, V016=~/work/diag-g512-C016, V017=~/work/diag-g512-C017, V0171=~/work/fc-0171-96ac014a。
# C016/C017 は 0.17.1 clone のコピーで bench-fandhe のピンと lock だけを書き換えたスクラッチ（commit/push しない）。
# セル: bench-fandhe gemm cpu reuse 512 のみ。6 ラウンド、ラウンド k の順序は腕列を (k-1) mod 4 だけ回転。
# ゲート・失敗規則は diag-g512.sh と同じ。判定: 版 X の r_X = X/V015（ラウンド内）6 個の中央値 >= 1.08 かつ 6 中 5 以上で X>V015 -> 悪化あり。
set -uo pipefail
export PATH="${HOME}/.cargo/bin:/usr/local/cuda/bin:${PATH}"
unset CARGO_TARGET_DIR
LOGD="${HOME}/work/diag-g512-logs/bisect"; mkdir -p "${LOGD}"; cd "${LOGD}" || exit 1
echo $$ > "${LOGD}/bisect.pid"
declare -A DIR=([V015]="${HOME}/work/diag-g512-A" [V016]="${HOME}/work/diag-g512-C016" [V017]="${HOME}/work/diag-g512-C017" [V0171]="${HOME}/work/fc-0171-96ac014a")
declare -A VER=([V015]=0.15.0 [V016]=0.16.0 [V017]=0.17.0 [V0171]=0.17.1)
ARMS=(V015 V016 V017 V0171)
LOCKD="${HOME}/work/.fandhe-hw-lock"; OWNER=""; LOCKED=0
log() { echo "[$(date -u +%FT%TZ)] $*"; }
cleanup() { local rc=$?
  if [ "${LOCKED}" -eq 1 ]; then
    if [ -f "${LOCKD}/owner" ]; then [ "$(cat "${LOCKD}/owner")" = "${OWNER}" ] && rm -f "${LOCKD}/owner" && rmdir "${LOCKD}" && log "lock released" || log "lock owner mismatch/not released"
    else rmdir "${LOCKD}" 2>/dev/null && log "lock dir released"; fi; fi
  log "EXIT rc=${rc}"; echo "ALL-DONE rc=${rc}"; }
trap cleanup EXIT
trap 'log signal; exit 130' INT TERM HUP
die() { log "STOP: $*"; exit 1; }
env | grep -qE '^(FANDHE_AI_[^=]*|RAYON_NUM_THREADS)=' && die "env 混入"
t0=$(date +%s)
until mkdir "${LOCKD}" 2>/dev/null; do [ $(( $(date +%s) - t0 )) -ge 1800 ] && { log "lock 取得失敗"; exit 4; }; sleep 30; done
LOCKED=1; OWNER="diag-g512 $(date -u +%FT%TZ)"; printf '%s\n' "${OWNER}" > "${LOCKD}/owner"; log "lock acquired: ${OWNER}"
(rustc -vV; uptime) > "${LOGD}/pre.txt" 2>&1
for a in "${ARMS[@]}"; do
  fc="${DIR[$a]}/scripts/bench/framework-compare"
  ( cd "${fc}" && cargo build --release --locked -p bench-fandhe ) > "${LOGD}/build-${a}.log" 2>&1 || die "build ${a}"
  ( cd "${fc}" && cargo tree --locked -p bench-fandhe --depth 1 | grep -E 'fandhe-ai v' ) > "${LOGD}/tree-${a}.txt" 2>&1
  grep -q "fandhe-ai v${VER[$a]//./\\.}\$" "${LOGD}/tree-${a}.txt" || die "${a} 版不一致 $(cat "${LOGD}/tree-${a}.txt")"
  log "build ${a}: Compiling=$(grep -c Compiling "${LOGD}/build-${a}.log") $(cat "${LOGD}/tree-${a}.txt") sha=$(sha256sum "${fc}/target/release/bench-fandhe" | cut -c1-16)"
done
gate() { local ok=0 start l g; start=$(date +%s)
  while :; do l=$(cut -d' ' -f1 /proc/loadavg); g=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>&1 | head -1 | tr -d ' ')
    echo "$(date -u +%FT%TZ) round=$1 load1=${l} gpu=${g} ok=${ok}" >> "${LOGD}/gate.log"
    if awk -v l="${l}" 'BEGIN{exit !(l<1.0)}' && [ "${g}" = "0" ]; then ok=$((ok+1)); else ok=0; fi
    [ "${ok}" -ge 3 ] && return 0; [ $(( $(date +%s) - start )) -ge 1800 ] && return 1; sleep 30; done; }
for r in 1 2 3 4 5 6; do
  gate "${r}" || die "gate 未達 round ${r}"
  env | grep -qE '^(FANDHE_AI_[^=]*|RAYON_NUM_THREADS)=' && die "env 混入"
  s=$(( (r-1) % 4 )); order=("${ARMS[@]:s}" "${ARMS[@]:0:s}")
  echo "round=${r} order=${order[*]} start=$(date -u +%FT%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg) apps=[$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader 2>&1)]" >> "${LOGD}/rounds.txt"
  for a in "${order[@]}"; do
    o="${LOGD}/r$(printf %02d "${r}")-${a}.jsonl"; : > "${o}"
    ( cd "${DIR[$a]}/scripts/bench/framework-compare" && ./target/release/bench-fandhe --task gemm --device cpu --size 512 --mode reuse --out "${o}" ) > /dev/null 2>> "${LOGD}/run.err" || die "${a} rc!=0"
    grep -q '"parity_fail_count":0[,}]' "${o}" || die "${a} parity"
  done
  log "round ${r} done order=${order[*]}"
done
python3 - "${LOGD}" <<'PY'
import json, os, sys, statistics as st
d = sys.argv[1]; arms = ["V015", "V016", "V017", "V0171"]
R = {r: {a: json.loads(open(os.path.join(d, "r%02d-%s.jsonl" % (r, a))).readline())["median_s"] * 1e6 for a in arms} for r in range(1, 7)}
print("round | " + " | ".join(arms) + "  (us)")
for r in R: print("%d | %s" % (r, " | ".join("%.1f" % R[r][a] for a in arms)))
for a in arms[1:]:
    rs = [R[r][a] / R[r]["V015"] for r in R]; m = st.median(rs); gt = sum(x > 1 for x in rs)
    print("%s/V015: r=[%s] median=%.4f gt=%d/6 -> %s  (med %s=%.1f us, V015=%.1f us)" % (a, ", ".join("%.3f" % x for x in rs), m, gt,
        "悪化あり" if (m >= 1.08 and gt >= 5) else "悪化なし判定", a, st.median(R[r][a] for r in R), st.median(R[r]["V015"] for r in R)))
PY
