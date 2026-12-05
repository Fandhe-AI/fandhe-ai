#!/usr/bin/env bash
# イシュー #4833: C3 学習（層 0）の実行中に /usr/bin/sample でスタック標本を取り、匿名化して保存する。
# - 使い方: sample_train_c3_4833.sh <bin> <outdir> <cpu|metal> <seq-len> <steps> <tag>
# - 取得: 層 0・warmup 10 で起動し、DELAY 秒（既定 10）後に `sample <pid> 15 -file <tmp>`。
#   steps は学習が DELAY+15 秒より長く続くように与える（短いと終了コード 4）。
# - 出力: <outdir>/sample_<tag>.txt.gz（匿名化済みの全スレッドのコールツリー）・sample_<tag>.meta・sample_<tag>_run.jsonl
# - 集計: aggregate_sample_c3_4833.py。手順の正は docs/perf/logs/train-c3-breakdown-4701/sample/PROCEDURE.txt
# - 前提: macOS・bash 3.2 互換。未匿名の生ファイルは $HOME 配下の一時ディレクトリにだけ置き、終了時に消す。
set -euo pipefail

BIN=${1:?bin}
OUT=${2:?outdir}
DEV=${3:?device}
T=${4:?seq-len}
STEPS=${5:?steps}
TAG=${6:?tag}
case "$TAG$DEV$T$STEPS" in
  *[!A-Za-z0-9._-]*) echo "bad arg" >&2; exit 2 ;;
esac
DELAY=${DELAY:-10}
DUR=15
WARMUP=10
[[ -x "$BIN" ]] || { echo "bin not executable" >&2; exit 2; }
mkdir -p "$OUT"
tmp=$(mktemp -d "$HOME/c3sample.XXXXXX")
pid=
# 異常終了時に学習プロセスを残さない（起動した子の PID だけを対象にする）。
cleanup() {
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  fi
  rm -rf "$tmp"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

now() { perl -MTime::HiRes=time -e 'printf "%.3f\n", time'; }

t0=$(now)
"$BIN" --device "$DEV" --layer 0 --seq-len "$T" --steps "$STEPS" --warmup "$WARMUP" \
  --out "$OUT/sample_${TAG}_run.jsonl" &
pid=$!
sleep "$DELAY"
ts=$(now)
sample "$pid" "$DUR" -file "$tmp/raw.txt" >/dev/null 2>&1
te=$(now)
wait "$pid"
tend=$(now)
# 標本が 15 秒そろい、学習の終了前に取り終えたことを確かめる（足りなければ失敗）。
awk -v ts="$ts" -v te="$te" -v tend="$tend" -v d="$DUR" 'BEGIN{exit !((te-ts)>=d && (tend-te)>1)}' ||
  { echo "sample window short: ts=$ts te=$te tend=$tend" >&2; exit 4; }

# 匿名化: ホーム・/Users/<名前>・ユーザー名・ホスト名を伏せる。
host_l=$(hostname)
host_s=$(hostname -s)
sed -e "s#$HOME#<home>#g" -e "s#$host_l#<host>#g" -e "s#$host_s#<host>#g" \
  -e "s#/Users/[^/ ]*#<home>#g" -e "s#$USER#<user>#g" \
  "$tmp/raw.txt" | gzip -9 -n >"$OUT/sample_${TAG}.txt.gz"

med=$(sed -E 's/.*"step_us_median":([0-9.]+).*/\1/' "$OUT/sample_${TAG}_run.jsonl")
{
  echo "tag=$TAG device=$DEV seq_len=$T layer=0 warmup=$WARMUP steps=$STEPS"
  echo "run: c3_train_breakdown --device $DEV --layer 0 --seq-len $T --steps $STEPS --warmup $WARMUP --out sample_${TAG}_run.jsonl"
  echo "sample: sample <pid> $DUR -file <tmp>（起動 ${DELAY} 秒後）"
  awk -v t0="$t0" -v ts="$ts" -v te="$te" -v tend="$tend" -v med="$med" -v n=$((WARMUP + STEPS)) -v w=$WARMUP 'BEGIN{
    m=med/1e6; setup=(tend-t0)-n*m; if(setup<0)setup=0;
    printf "sample_start_s=%.2f sample_end_s=%.2f run_end_s=%.2f（起動からの秒）\n", ts-t0, te-t0, tend-t0;
    printf "step_us_median=%s setup_est_s=%.2f\n", med, setup;
    a=(ts-t0-setup)/m; b=(te-t0-setup)/m;
    printf "approx_step_range=%d-%d（0 起点・warmup は 0-%d。step 中央値からの推定）\n", a, b, w-1;
    printf "window_after_warmup=%s\n", (a>=w)?"yes":"no";
  }'
} >"$OUT/sample_${TAG}.meta"
cat "$OUT/sample_${TAG}.meta"
