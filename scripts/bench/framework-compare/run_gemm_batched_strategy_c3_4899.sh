#!/usr/bin/env bash
# イシュー #4899: C3 形の gemm_batched の戦略選択・SME 選択・時間を Mac mini で測るランナー。
# 手順の正本: docs/perf/logs/gemm-batched-strategy-c3-4899/RULE.txt（計測前に固定。sha256 を env_info へ記録する）。
# backend-cpu の #[ignore] 診断を 5 round・別プロセスで起動し、各 round の前後にゲートを通す。
# 他ジョブを検出したら止めず・kill せずに中断し、終了コード 1 を返す。同種: run_conv_bwd_reduce_split_metal_4889.sh。
# 書式: `set -u`（bash 3.2 互換・mapfile／連想配列／eval 不使用）。
# 呼び出し例: bash run_gemm_batched_strategy_c3_4899.sh 4899-macmini
set -u
cd "$(dirname "$0")" || exit 1

LABEL=${1:-}
if [[ -z "$LABEL" || ! "$LABEL" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "usage: $0 <label>  (label: [A-Za-z0-9._-]+)" >&2
  exit 1
fi

brand="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
if [[ "$brand" != "Apple M4" ]]; then
  echo "error: 'Apple M4' のみ（got: ${brand:-unknown}）" >&2; exit 1
fi

sha256_of() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | awk '{print $1}'; else shasum -a 256 "$1" | awk '{print $1}'; fi; }
RUNNER_ROOT="$(cd ../../.. && pwd)"
RULE_FILE="$RUNNER_ROOT/docs/perf/logs/gemm-batched-strategy-c3-4899/RULE.txt"
[[ -f "$RULE_FILE" ]] || { echo "error: RULE.txt が無い" >&2; exit 1; }

stamp="$(head -n1 "$RUNNER_ROOT/.rev-stamp" 2>/dev/null || true)"
dirty="$(sed -n 2p "$RUNNER_ROOT/.rev-stamp" 2>/dev/null || true)"
if [[ -z "$stamp" || "$dirty" != "dirty=0" ]]; then
  echo "error: .rev-stamp が無い・dirty=0 でない" >&2; exit 1
fi

# Spotlight の合計 %CPU が 5% 未満になるまで待つ（上限 20 分）。
wait_spotlight_quiet() {
  local i=0 cpu
  while [[ $i -lt 120 ]]; do
    cpu="$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ { s += $1 } END { printf "%.1f", s + 0 }')"
    if awk -v c="$cpu" 'BEGIN { exit !(c < 5.0) }'; then return 0; fi
    sleep 10; i=$((i + 1))
  done
  return 1
}

# 待たずに 1 回だけ Spotlight の合計 %CPU が 5% 未満かを見る（round 後の確認用。RULE.txt の round 前後の静穏条件）。
spotlight_quiet_now() {
  local cpu
  cpu="$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ { s += $1 } END { printf "%.1f", s + 0 }')"
  awk -v c="$cpu" 'BEGIN { exit !(c < 5.0) }'
}

# 同じユーザーで自分のプロセスツリー以外に計測系のプロセスが動いていないか（ps_gate も同一ユーザーを見る。ここは計測系プロセス名に絞った追加の厳しめ検査）。
# 見つかれば該当行を出して 1 を返す。kill はしない。
other_same_user_jobs() {
  local me
  me="$(id -un)"
  ps -axo pid=,ppid=,user=,comm= | awk -v me="$me" -v self="$$" '
    { pid[NR]=$1; ppid[$1]=$2; user[NR]=$3; line[NR]=$0; comm[NR]=$0; sub(/^ *[0-9]+ +[0-9]+ +[^ ]+ +/, "", comm[NR]) }
    END {
      for (i = 1; i <= NR; i++) {
        if (user[i] != me) continue
        p = pid[i]; mine = 0; d = 0
        while (p != "" && p != 0 && d < 64) { if (p == self) { mine = 1; break } p = ppid[p]; d++ }
        if (mine) continue
        if (comm[i] ~ /(cargo|rustc|fandhe_ai_|c3_train|bench-fandhe)/) { print line[i]; found = 1 }
      }
      exit found ? 1 : 0
    }'
}

OUT="$PWD/results/raw"
mkdir -p "$OUT"
SKIP="$OUT/skipped-gemm-batched-c3-4899-${LABEL}.log"
ENV_INFO="$OUT/env_info-gemm-batched-c3-4899-${LABEL}.txt"
RES="$OUT/results-gemm-batched-c3-4899-${LABEL}.txt"
GATE_LOG="$OUT/ps_gate-gemm-batched-c3-4899-${LABEL}.log"
if [[ -e "$SKIP" || -e "$ENV_INFO" ]]; then
  echo "error: ラベル ${LABEL} の出力が既に存在する。新しいラベルを使うこと" >&2; exit 1
fi
: >"$SKIP"
: >"$GATE_LOG"
ANY_FAILED=0

# ビルドは計測の前に済ませる（計測中のビルド並走禁止）。
BUILD_JSON="$(cd "$RUNNER_ROOT" && cargo test --release -p fandhe-ai-backend-cpu --lib --no-run --message-format=json 2>"$OUT/build-gemm-batched-c3-4899-${LABEL}.err")" || {
  tail -40 "$OUT/build-gemm-batched-c3-4899-${LABEL}.err"; echo "BUILD FAILED" >>"$SKIP"; exit 1; }
BIN="$(printf '%s\n' "$BUILD_JSON" | python3 -I -c '
import json, sys
exe = None
for line in sys.stdin:
    try:
        m = json.loads(line)
    except ValueError:
        continue
    if m.get("reason") == "compiler-artifact" and m.get("executable") and m.get("target", {}).get("name") == "fandhe_ai_backend_cpu" and m.get("profile", {}).get("test"):
        exe = m["executable"]
print(exe or "")
')"
if [[ -z "$BIN" || ! -x "$BIN" ]]; then
  echo "error: テストバイナリを特定できない" >&2; echo "no test binary" >>"$SKIP"; exit 1
fi

{
  echo "host=masked"
  echo "uname=$(uname -srm)"
  echo "cpu_brand=${brand}"
  echo "rustc=$(rustc --version 2>/dev/null)"
  echo "rule_sha256=$(sha256_of "$RULE_FILE")"
  echo "rev_stamp_head=${stamp}"
  echo "bin_sha256=$(sha256_of "$BIN")"
  echo "rounds=5"
} >"$ENV_INFO"

gate() { # <label>
  local found
  if ! bash ./ps_gate_c3_4833.sh "$GATE_LOG" "$1" >/dev/null 2>&1; then return 1; fi
  if found="$(other_same_user_jobs)"; then return 0; fi
  { echo "== $1 same-user jobs"; echo "$found" | sed -E -e 's#/Users/[^/ ]+#<home>#g' -e "s#$(id -un)#<user>#g"; } >>"$GATE_LOG"
  return 1
}

for r in 1 2 3 4 5; do
  if ! wait_spotlight_quiet; then
    echo "round${r}: Spotlight が 20 分以内に 5% 未満へ収束せず; 未計測" >>"$SKIP"
    ANY_FAILED=$((ANY_FAILED + 1)); break
  fi
  if ! gate "round${r}-before"; then
    echo "round${r}: gate (before) stopped; 未計測" >>"$SKIP"
    ANY_FAILED=$((ANY_FAILED + 1)); break
  fi
  RLOG="$OUT/run-gemm-batched-c3-4899-${LABEL}-r${r}.log"
  ROUND_RES="$OUT/.round-gemm-batched-c3-4899-${LABEL}-r${r}.txt"
  echo "== gemm-batched-c3-4899 round=${r} =="
  if ! "$BIN" --ignored --exact --nocapture --test-threads=1 \
    ops::batch_strategy_c3_diag::c3_gemm_batched_strategy_report >"$RLOG" 2>&1; then
    echo "round${r}: $(tail -3 "$RLOG" | tr '\n' ' ')" >>"$SKIP"
    ANY_FAILED=$((ANY_FAILED + 1)); rm -f "$ROUND_RES"; break
  fi
  # libtest は --exact が 0 件一致でも exit 0 のため、C3DIAG が 9 行でない round は失敗にする（fail-closed）。
  # libtest は `test <name> ... ` を同じ行の先頭に出すため、行頭一致ではなく接頭辞を除去して C3DIAG／C3ENV 以降を抜く。
  grep -oE 'C3(DIAG|ENV) .*' "$RLOG" >"$ROUND_RES" || true
  if [[ "$(grep -c '^C3DIAG ' "$ROUND_RES")" -ne 9 ]]; then
    echo "round${r}: C3DIAG 行が 9 行でない" >>"$SKIP"
    ANY_FAILED=$((ANY_FAILED + 1)); rm -f "$ROUND_RES"; break
  fi
  if ! spotlight_quiet_now; then
    echo "round${r}: 計測後に Spotlight が 5% 以上; この round は無効（行は最終結果へ入れない）" >>"$SKIP"
    ANY_FAILED=$((ANY_FAILED + 1)); rm -f "$ROUND_RES"; break
  fi
  if ! gate "round${r}-after"; then
    echo "round${r}: gate (after) stopped; この round は無効（行は最終結果へ入れない）" >>"$SKIP"
    ANY_FAILED=$((ANY_FAILED + 1)); rm -f "$ROUND_RES"; break
  fi
  sed -e "s/^/round=${r} /" "$ROUND_RES" >>"$RES"
  rm -f "$ROUND_RES"
  echo "run ${r}: $(uptime)"
done
echo "done. results: ${RES}; skipped log: ${SKIP}"
if [[ "$ANY_FAILED" -gt 0 ]]; then echo "FAILED: ${ANY_FAILED}" >&2; exit 1; fi
