#!/usr/bin/env bash
# イシュー #4871: Mac mini の Metal 常駐 conv 逆伝播の読み戻し待ちの分解ランナー。
# 手順の正本: docs/perf/logs/conv-bwd-wait-split-4871/RULE.txt（計測前に固定。sha256 を env_info へ記録する）。
# backend-metal の #[ignore] 診断 conv_backward_wait_diag_tests_4871 を 5 round・k 別に別プロセスで起動する。
# 各 round の前後に ps_gate_c3_4833.sh を通し、他ジョブに当たったら止めずに中断して終了コード 1 を返す。
# 書式: 兄弟スクリプトに合わせ `set -u`（bash 3.2 互換・mapfile／連想配列／eval 不使用）。
# 呼び出し例: bash run_conv_bwd_wait_split_metal_4871.sh 4871-macmini
set -u
# #4921 で診断を現行の常駐経路へ置換したため、このランナーの対象テスト（conv_bwd_wait_4871_k*）は存在しない。
echo "error: #4921 で置換済み。run_conv_bwd_wait_split_metal_4921.sh を使う（4871 の生ログの再集計は summarize_conv_bwd_wait_split_4871.py）" >&2
exit 1
cd "$(dirname "$0")" || exit 1

LABEL=${1:-}
if [[ -z "$LABEL" || ! "$LABEL" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "usage: $0 <label>  (label: [A-Za-z0-9._-]+)" >&2
  exit 1
fi

# 機体同定（fail-closed）。Mac mini は M4 完全一致のみ。
brand="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
if [[ "$brand" != "Apple M4" ]]; then
  echo "error: 'Apple M4' のみ（got: ${brand:-unknown}）" >&2; exit 1
fi

sha256_of() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | awk '{print $1}'; else shasum -a 256 "$1" | awk '{print $1}'; fi; }
RUNNER_ROOT="$(cd ../../.. && pwd)"
RULE_FILE="$RUNNER_ROOT/docs/perf/logs/conv-bwd-wait-split-4871/RULE.txt"
[[ -f "$RULE_FILE" ]] || { echo "error: RULE.txt が無い" >&2; exit 1; }

# .rev-stamp（1 行目 HEAD・2 行目 dirty=0）の検証。.git がある展開先では git の HEAD・追跡ファイルの変更なしと突き合わせる。
# git が無い展開先（git archive）では stamp のみ検査する。
stamp="$(head -n1 "$RUNNER_ROOT/.rev-stamp" 2>/dev/null || true)"
dirty="$(sed -n 2p "$RUNNER_ROOT/.rev-stamp" 2>/dev/null || true)"
if [[ -z "$stamp" || "$dirty" != "dirty=0" ]]; then
  echo "error: .rev-stamp が無い・dirty=0 でない" >&2; exit 1
fi
if [[ -e "$RUNNER_ROOT/.git" ]]; then
  git_head="$(git -C "$RUNNER_ROOT" rev-parse HEAD 2>/dev/null || true)"
  if [[ "$git_head" != "$stamp" ]]; then
    echo "error: .rev-stamp（${stamp}）が git HEAD（${git_head}）と一致しない" >&2; exit 1
  fi
  if ! git -C "$RUNNER_ROOT" diff --quiet HEAD -- 2>/dev/null; then
    echo "error: 追跡ファイルに変更がある（stamp は dirty=0 だが git は dirty）" >&2; exit 1
  fi
fi

# Spotlight（mds_stores・mdworker_shared）の合計 %CPU が 5% 未満になるまで待つ（RULE.txt。上限 20 分）。
wait_spotlight_quiet() {
  local i=0 cpu
  while [[ $i -lt 120 ]]; do
    cpu="$(ps -axo pcpu=,comm= | awk '/mds_stores|mdworker_shared/ { s += $1 } END { printf "%.1f", s + 0 }')"
    if awk -v c="$cpu" 'BEGIN { exit !(c < 5.0) }'; then return 0; fi
    sleep 10; i=$((i + 1))
  done
  return 1
}

OUT="$PWD/results/raw"
mkdir -p "$OUT"
SKIP="$OUT/skipped-conv-bwd-wait-4871-${LABEL}.log"
ENV_INFO="$OUT/env_info-conv-bwd-wait-4871-${LABEL}.txt"
RES="$OUT/results-conv-bwd-wait-4871-${LABEL}.jsonl"
GATE_LOG="$OUT/ps_gate-conv-bwd-wait-4871-${LABEL}.log"
if [[ -e "$SKIP" || -e "$ENV_INFO" ]]; then
  echo "error: ラベル ${LABEL} の出力が既に存在する。新しいラベルを使うこと" >&2; exit 1
fi
: >"$SKIP"
: >"$GATE_LOG"
ANY_FAILED=0

# ビルドは計測の前に済ませる（計測中のビルド並走禁止）。テストバイナリのパスは JSON から抽出する。
BUILD_JSON="$(cd "$RUNNER_ROOT" && cargo test --release -p fandhe-ai-backend-metal --lib --no-run --message-format=json 2>"$OUT/build-conv-bwd-wait-4871-${LABEL}.err")" || {
  tail -40 "$OUT/build-conv-bwd-wait-4871-${LABEL}.err"; echo "BUILD FAILED" >>"$SKIP"; exit 1; }
BIN="$(printf '%s\n' "$BUILD_JSON" | python3 -I -c '
import json, sys
exe = None
for line in sys.stdin:
    try:
        m = json.loads(line)
    except ValueError:
        continue
    if m.get("reason") == "compiler-artifact" and m.get("executable") and m.get("target", {}).get("name") == "fandhe_ai_backend_metal" and m.get("profile", {}).get("test"):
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
  bash ./ps_gate_c3_4833.sh "$GATE_LOG" "$1" >/dev/null 2>&1
}

for r in 1 2 3 4 5; do
  if ! wait_spotlight_quiet; then
    echo "round${r}: Spotlight が 20 分以内に 5% 未満へ収束せず; 未計測" >>"$SKIP"
    echo "round${r}: spotlight not quiet" >&2
    ANY_FAILED=$((ANY_FAILED + 1)); break
  fi
  if ! gate "round${r}-before"; then
    echo "round${r}: ps gate (before) stopped; 未計測" >>"$SKIP"
    echo "round${r}: ps gate (before) stopped" >&2
    ANY_FAILED=$((ANY_FAILED + 1)); break
  fi
  # round の行は一時ファイルへ書き、k 全成功かつ事後ゲート通過後にだけ最終 JSONL へ確定する。
  ROUND_RES="$OUT/.round-conv-bwd-wait-4871-${LABEL}-r${r}.jsonl"
  : >"$ROUND_RES"
  ROUND_OK=1
  rev=0
  if [[ $((r % 2)) -eq 0 ]]; then rev=1; fi
  for k in 3 5 7; do
    echo "== conv-bwd-wait-4871 k=${k} round=${r} reverse=${rev} =="
    before_lines=$(wc -l <"$ROUND_RES" | tr -d ' ')
    KLOG="$OUT/run-conv-bwd-wait-4871-${LABEL}-k${k}-r${r}.log"
    if ! CONVBWD_4871_REVERSE="$rev" CONVBWD_4871_OUT="$ROUND_RES" "$BIN" --ignored --exact --nocapture --test-threads=1 \
      "conv_backward_wait_diag_tests_4871::conv_bwd_wait_4871_k${k}" >"$OUT/run-conv-bwd-wait-4871-${LABEL}-k${k}-r${r}.log" 2>&1; then
      echo "k=${k} round=${r}: $(tail -3 "$OUT/run-conv-bwd-wait-4871-${LABEL}-k${k}-r${r}.log" | tr '\n' ' ')" >>"$SKIP"
      ANY_FAILED=$((ANY_FAILED + 1)); ROUND_OK=0
    else
      # libtest は --exact が 0 件一致でも exit 0 のため、0 件実行と JSONL 行の未増加を失敗にする（fail-closed）。
      after_lines=$(wc -l <"$ROUND_RES" | tr -d ' ')
      if grep -q 'running 0 tests' "$KLOG" || [[ "$after_lines" -le "$before_lines" ]]; then
        echo "k=${k} round=${r}: テストが 0 件実行、または JSONL 行が増えていない（${before_lines}→${after_lines}）" >>"$SKIP"
        ANY_FAILED=$((ANY_FAILED + 1)); ROUND_OK=0
      fi
    fi
  done
  if ! gate "round${r}-after"; then
    echo "round${r}: ps gate (after) stopped; この round は無効（行は最終 JSONL へ入れない）" >>"$SKIP"
    ANY_FAILED=$((ANY_FAILED + 1)); rm -f "$ROUND_RES"; break
  fi
  if [[ "$ROUND_OK" -eq 1 ]]; then
    cat "$ROUND_RES" >>"$RES"
  else
    echo "round${r}: k の失敗あり; この round の行は最終 JSONL へ入れない" >>"$SKIP"
  fi
  rm -f "$ROUND_RES"
  echo "run ${r}: $(uptime)"
done
echo "done. results: ${RES}; skipped log: ${SKIP}"
if [[ "$ANY_FAILED" -gt 0 ]]; then echo "FAILED: ${ANY_FAILED}" >&2; exit 1; fi
