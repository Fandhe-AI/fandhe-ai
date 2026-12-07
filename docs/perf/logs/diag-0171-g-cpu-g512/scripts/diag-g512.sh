#!/usr/bin/env bash
# diag-g512: fandhe-ai CPU GEMM N=512 reuse の 0.15.0 -> 0.17.1 悪化の確認（診断。正式記録・RULE・スコアボード外）。
# ---- 事前登録（測ってから変えない） ----
# 腕 A = ~/work/diag-g512-A          @4fce735fb57d97c09ce96b7c6b77eff915c24229（fandhe-ai =0.15.0）
# 腕 B = ~/work/fc-0171-96ac014a      @96ac014a10d078ddc8a83d2458057105729faa63（fandhe-ai =0.17.1）
#   両腕のハーネスのコード差は VERSION 文字列・ピン・lock（fandhe-ai 系 8 crate と serde_json）のみ（事前に git diff で確認）。
# ビルド: run_all_cuda.sh の build() と同じく 1 crate ずつ。bench-fandhe は素のまま、bench-candle は
#   --no-default-features --features cuda。両方 --locked。target は各 clone 内（CARGO_TARGET_DIR は unset）。
# セル（順序固定・両腕同一）: bench-fandhe gemm cpu reuse 256 -> 512 -> 1024、続けて fresh 256 -> 512 -> 1024。
#   warmup 20 / measure 20（bench-common の定数。正式計測と同じ）。
# candle 対照: 腕 A の clone の bench-candle を各ラウンドの最初に gemm cpu fresh 256 -> 512 -> 1024。
# 順序: 10 ラウンド。奇数ラウンドは A -> B、偶数ラウンドは B -> A。
# ゲート: 各ラウンド前に load1<1.0 かつ GPU 使用率 0% を 3 サンプル連続（30 秒間隔）。30 分で未達なら停止。
#   FANDHE_AI_* と RAYON_NUM_THREADS が未設定であることをスクリプト内で確認（あれば停止）。taskset・スレッド指定なし。
# 指標: 各行の median_s。r = B/A（同じラウンド内）。
# 判定（N=512 reuse のみ）: median(r) >= 1.08 かつ B>A が 10 中 8 以上 -> 再現 / 0.95 <= median(r) <= 1.05 -> 再現せず /
#   それ以外 -> 不確定。他セルは同じ形で表にするだけ。
# 失敗規則: 非 0 終了・parity_fail_count != 0 -> 停止。再実行・ラウンドの差し替えはしない。
# 二分探索（再現時のみ・別スクリプト）: 0.15.0/0.16.0/0.17.0/0.17.1 の 4 腕、N=512 reuse のみ、6 ラウンド（開始腕を 1 つずつずらす
#   ローテーション）。版 X の r_X = X/0.15.0（ラウンド内）の 6 個の中央値 >= 1.08 かつ 6 中 5 以上で X>0.15.0 を「悪化あり」。
#   最初に「悪化あり」となった版とその直前の版の間を、悪化が入った範囲とする。
# --------------------------------------
set -uo pipefail
export PATH="${HOME}/.cargo/bin:/usr/local/cuda/bin:${PATH}"
unset CARGO_TARGET_DIR
LOGD="${HOME}/work/diag-g512-logs"
A="${HOME}/work/diag-g512-A"; B="${HOME}/work/fc-0171-96ac014a"
FCA="${A}/scripts/bench/framework-compare"; FCB="${B}/scripts/bench/framework-compare"
LOCKD="${HOME}/work/.fandhe-hw-lock"; OWNER=""; LOCKED=0
cd "${LOGD}" || exit 1
echo $$ > "${LOGD}/diag.pid"
log() { echo "[$(date -u +%FT%TZ)] $*"; }
cleanup() {
  local rc=$?
  if [ "${LOCKED}" -eq 1 ]; then
    if [ -f "${LOCKD}/owner" ]; then
      if [ "$(cat "${LOCKD}/owner")" = "${OWNER}" ]; then rm -f "${LOCKD}/owner" && rmdir "${LOCKD}" && log "lock released"; else log "lock owner mismatch; not touching"; fi
    else rmdir "${LOCKD}" 2>/dev/null && log "lock dir (owner 未書き込み) released"; fi
  fi
  log "EXIT rc=${rc}"; echo "ALL-DONE rc=${rc}"
}
trap cleanup EXIT
trap 'log "signal"; exit 130' INT TERM HUP
die() { log "STOP: $*"; exit 1; }

# 環境変数ガード（nohup 後のこのプロセスの環境で確認）
if env | grep -qE '^(FANDHE_AI_[^=]*|RAYON_NUM_THREADS)='; then env | grep -E '^(FANDHE_AI_[^=]*|RAYON_NUM_THREADS)=' | sed 's/=.*//' ; die "FANDHE_AI_* / RAYON_NUM_THREADS が設定されている"; fi
log "env-guard ok"

# ロック（30 分まで待つ）
t0=$(date +%s)
until mkdir "${LOCKD}" 2>/dev/null; do
  [ $(( $(date +%s) - t0 )) -ge 1800 ] && { log "lock 取得失敗（30 分）。owner=$(cat "${LOCKD}/owner" 2>/dev/null)"; exit 4; }
  sleep 30
done
LOCKED=1; OWNER="diag-g512 $(date -u +%FT%TZ)"; printf '%s\n' "${OWNER}" > "${LOCKD}/owner"
log "lock acquired: ${OWNER}"

# 事前記録
{
  echo "== date"; date -u +%FT%TZ
  echo "== rustc (A dir)"; (cd "${FCA}" && rustc -vV && cargo -V)
  echo "== rustc (B dir)"; (cd "${FCB}" && rustc -vV && cargo -V)
  echo "== uname -r"; uname -r; echo "== nproc"; nproc
  echo "== lscpu"; lscpu | grep -E 'Architecture|^CPU\(s\)|Model name|Thread|Core|Socket|Vendor|MHz|NUMA'
  echo "== governor"; for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do [ -f "$f" ] && echo "$f $(cat "$f")"; done; ls /sys/devices/system/cpu/cpu0/cpufreq 2>&1 | head -3
  echo "== uptime"; uptime; echo "== who -b"; who -b; echo "== free -m"; free -m
  echo "== ps top10"; ps -eo pid,user,pcpu,pmem,etime,comm --sort=-pcpu | head -11
  echo "== nvidia-smi compute apps"; nvidia-smi --query-compute-apps=pid,name --format=csv,noheader; echo "(end)"
  echo "== gpu"; nvidia-smi --query-gpu=name,driver_version,utilization.gpu --format=csv,noheader
  echo "== cargo config"; cat "${HOME}/.cargo/config.toml" 2>&1; cat "${HOME}/.cargo/config" 2>&1
  echo "== env CARGO/RUST"; env | grep -E '^(CARGO|RUST)' | sed 's/=.*//'
} > "${LOGD}/prerecord.txt" 2>&1
log "prerecord done"

# ビルド（B は既存ビルドの前後 sha256 を残す）
mkdir -p "${LOGD}/prebuild-B"
for bin in bench-fandhe bench-candle; do cp -p "${FCB}/target/release/${bin}" "${LOGD}/prebuild-B/" 2>/dev/null; done
sha256sum "${FCB}/target/release/bench-fandhe" "${FCB}/target/release/bench-candle" > "${LOGD}/sha-B-before.txt" 2>&1
for arm in B A; do
  fc="${FCA}"; [ "${arm}" = B ] && fc="${FCB}"
  ( cd "${fc}" && cargo build --release --locked -p bench-fandhe ) > "${LOGD}/build-${arm}-fandhe.log" 2>&1 || die "build ${arm} bench-fandhe"
  ( cd "${fc}" && cargo build --release --locked -p bench-candle --no-default-features --features cuda ) > "${LOGD}/build-${arm}-candle.log" 2>&1 || die "build ${arm} candle"
  ( cd "${fc}" && cargo tree --locked -p bench-fandhe --depth 1 | grep -E 'fandhe-ai v' ) > "${LOGD}/tree-${arm}.txt" 2>&1
  log "build ${arm}: bench-fandhe Compiling=$(grep -c Compiling "${LOGD}/build-${arm}-fandhe.log") candle Compiling=$(grep -c Compiling "${LOGD}/build-${arm}-candle.log") tree=$(cat "${LOGD}/tree-${arm}.txt")"
done
sha256sum "${FCB}/target/release/bench-fandhe" "${FCB}/target/release/bench-candle" > "${LOGD}/sha-B-after.txt" 2>&1
sha256sum "${FCA}/target/release/bench-fandhe" "${FCA}/target/release/bench-candle" > "${LOGD}/sha-A.txt" 2>&1
grep -q 'fandhe-ai v0\.15\.0$' "${LOGD}/tree-A.txt" || die "A の版が 0.15.0 でない"
grep -q 'fandhe-ai v0\.17\.1$' "${LOGD}/tree-B.txt" || die "B の版が 0.17.1 でない"
log "B sha before/after: $(cut -c1-16 "${LOGD}/sha-B-before.txt" | tr '\n' ' ') / $(cut -c1-16 "${LOGD}/sha-B-after.txt" | tr '\n' ' ')"

gate() {
  local ok=0 start l g; start=$(date +%s)
  while :; do
    l=$(cut -d' ' -f1 /proc/loadavg)
    g=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>&1 | head -1 | tr -d ' ')
    echo "$(date -u +%FT%TZ) round=$1 load1=${l} gpu=${g} ok=${ok}" >> "${LOGD}/gate.log"
    if awk -v l="${l}" 'BEGIN{exit !(l<1.0)}' && [ "${g}" = "0" ]; then ok=$((ok+1)); else ok=0; fi
    [ "${ok}" -ge 3 ] && return 0
    [ $(( $(date +%s) - start )) -ge 1800 ] && return 1
    sleep 30
  done
}
cell() { # cell <fcdir> <bin> <mode> <n> <outfile>
  ( cd "$1" && "./target/release/$2" --task gemm --device cpu --size "$4" --mode "$3" --out "$5" ) > /dev/null 2>> "${LOGD}/run.err" || die "$2 $3 $4 rc!=0 ($5)"
  tail -1 "$5" | grep -q '"parity_fail_count":0[,}]' || die "$2 $3 $4 parity_fail_count!=0 ($5)"
}
arm_run() { # arm_run <arm> <round>
  local fc="${FCA}"; [ "$1" = B ] && fc="${FCB}"
  local o; o="${LOGD}/r$(printf %02d "$2")-$1.jsonl"; : > "${o}"
  for m in reuse fresh; do for n in 256 512 1024; do cell "${fc}" bench-fandhe "${m}" "${n}" "${o}"; done; done
}
for r in 1 2 3 4 5 6 7 8 9 10; do
  gate "${r}" || die "gate 未達（30 分） round ${r}"
  env | grep -qE '^(FANDHE_AI_[^=]*|RAYON_NUM_THREADS)=' && die "env 混入"
  apps="$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader 2>&1)"
  if [ $((r % 2)) -eq 1 ]; then order="A B"; else order="B A"; fi
  echo "round=${r} order=${order// /->} start=$(date -u +%FT%TZ) load=$(cut -d' ' -f1-3 /proc/loadavg) apps=[${apps}]" >> "${LOGD}/rounds.txt"
  log "round ${r} start order=${order}"
  oc="${LOGD}/r$(printf %02d "${r}")-candle.jsonl"; : > "${oc}"
  for n in 256 512 1024; do cell "${FCA}" bench-candle fresh "${n}" "${oc}"; done
  for arm in ${order}; do arm_run "${arm}" "${r}"; done
  log "round ${r} done"
done
log "measurement done"
python3 "${LOGD}/summarize.py" "${LOGD}" > "${LOGD}/summary.txt" 2>&1; log "summary rc=$?"
cat "${LOGD}/summary.txt"
