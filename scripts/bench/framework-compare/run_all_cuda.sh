#!/bin/bash
# CUDA-host sweep (e.g. DGX Spark): cuda + cpu for all three frameworks.
# bench-candle / bench-burn are built with --no-default-features --features cuda
# (their default `metal` feature is macOS-only). Failures are recorded in
# results/raw/skipped-cuda.log (never fabricated).
set -u
cd "$(dirname "$0")"

# `GEMM_GATE_PATCH_FACADE_PATH`（任意。`crates/facade` への path patch）は
# `run_all.sh` と同じ。bench-candle／bench-burn は fandhe-ai に依存しないため
# patch 対象外。参考系列（HEAD ソース）計測用で、未指定時は registry 解決
# （承認ピン `fandhe-ai =0.15.0`）のまま通常ビルドする。

# A03 インジェクション対策（run_gemm_gate.sh と同一方針）。
CARGO_CONFIG_ARGS=()
if [[ -n "${GEMM_GATE_PATCH_FACADE_PATH:-}" ]]; then
  if [[ "$GEMM_GATE_PATCH_FACADE_PATH" == *'"'* || "$GEMM_GATE_PATCH_FACADE_PATH" == *'\'* ]]; then
    echo "ERROR: GEMM_GATE_PATCH_FACADE_PATH に '\"' または '\\' を含めることはできない" >&2
    exit 1
  fi
  CARGO_CONFIG_ARGS+=(--config "patch.crates-io.fandhe-ai.path=\"${GEMM_GATE_PATCH_FACADE_PATH}\"")
fi

OUT=results/raw/results-cuda.jsonl
SKIP=results/raw/skipped-cuda.log
mkdir -p results/raw
: > "$OUT"
: > "$SKIP"

# `bench-fandhe` のビルドだけに `CARGO_CONFIG_ARGS`（`--config
# patch.crates-io.fandhe-ai.path=...`）を付けるため、patch 解決で
# `Cargo.lock`（承認済みピン固定）が書き換わったまま残りうる。`run_all.sh` と
# 同じ `bench_fandhe_lock_restore.sh` が EXIT trap で終了経路に依らず復元する
# （未指定時も無害）。
source ./bench_fandhe_lock_restore.sh
bench_fandhe_setup_lock_restore_trap

run() { # run <binary> <task> <device> <size> [mode] [extra_flag]
  local bin=$1 task=$2 device=$3 size=$4 mode=${5:-fresh} extra_flag=${6:-}
  echo "== $bin $task $device size=$size mode=$mode extra=${extra_flag:-none} =="
  if ! "./target/release/$bin" --task "$task" --device "$device" --size "$size" --mode "$mode" ${extra_flag:+"$extra_flag"} --out "$OUT" 2>err.tmp; then
    echo "$bin task=$task device=$device size=$size mode=$mode extra=${extra_flag:-none} : $(cat err.tmp)" >> "$SKIP"
    echo "  -> FAILED (recorded in $SKIP)"
  fi
  rm -f err.tmp
}

build() { # build <crate> [extra cargo args...]
  local crate=$1; shift
  local extra_args=("$@")
  # bench-fandhe のみ patch 対象（fandhe-ai に依存するのは bench-fandhe だけ。
  # bench-candle／bench-burn へ付けても cargo は無害な unused-patch 警告を
  # 出すのみだが、意図を明確にするため対象を絞る）。
  if [[ "$crate" == "bench-fandhe" ]]; then
    extra_args+=("${CARGO_CONFIG_ARGS[@]}")
  fi
  echo "== build $crate ${extra_args[*]} =="
  if ! cargo build --release -p "$crate" "${extra_args[@]}" 2>build-err.tmp; then
    tail -40 build-err.tmp
    echo "$crate BUILD FAILED: $(tail -3 build-err.tmp | tr '\n' ' ')" >> "$SKIP"
    echo "  -> BUILD FAILED (recorded in $SKIP)"
    rm -f build-err.tmp
    return 1
  fi
  rm -f build-err.tmp
}

BINS=()
build bench-fandhe && BINS+=(bench-fandhe)
build bench-candle --no-default-features --features cuda && BINS+=(bench-candle)
build bench-burn --no-default-features --features cuda && BINS+=(bench-burn)

for bin in "${BINS[@]}"; do
  # (a) GEMM
  for n in 256 512 1024 2048 4096; do
    run "$bin" gemm cuda "$n"
  done
  for n in 256 512 1024 2048; do
    run "$bin" gemm cpu "$n"
  done
  # (b) MLP training, (c) inference
  for dev in cuda cpu; do
    run "$bin" train "$dev" 64
    run "$bin" infer "$dev" 64
  done
done

# (a') GEMM — デバイス/tape 再利用モード。bench-fandhe の gemm タスクのみ対応。
# bench-candle / bench-burn は reuse モードを必ず MEASURE_ERROR で fail-fast
# するため、含めると既知の対象外失敗（5 サイズ×2 バイナリの計 10 件）が
# skipped-cuda.log の「Failures」に混じり実際の計測失敗と判別しづらくなる。
# BINS に bench-fandhe が含まれる場合に限り、bench-fandhe のみ実行する。
if [[ " ${BINS[*]} " == *" bench-fandhe "* ]]; then
  for n in 256 512 1024 2048 4096; do
    run bench-fandhe gemm cuda "$n" reuse
  done
  # (b') MLP 学習 — デバイス常駐更新モード。上と同じ
  # ガード（BINS に bench-fandhe が含まれる場合のみ）・同じ理由（対象外の
  # bench-candle / bench-burn の既知失敗で skipped-cuda.log を汚さない）。
  for dev in cuda cpu; do
    run bench-fandhe train "$dev" 64 reuse
  done
  # (b'') MLP 学習 1 step のフェーズ分解。上と同じガード・
  # 同じ理由（--phases は必ず MEASURE_ERROR で fail-fast する仕様のため
  # bench-candle / bench-burn は対象外）。
  for dev in cuda cpu; do
    run bench-fandhe train "$dev" 64 fresh --phases
    run bench-fandhe train "$dev" 64 reuse --phases
  done
  # (c') 推論 — デバイス常駐パラメータ更新モード。上と同じガード・同じ理由。
  for dev in cuda cpu; do
    run bench-fandhe infer "$dev" 64 reuse
  done
  # (c'') 推論 1 反復のフェーズ分解。上と同じガード・同じ理由。
  for dev in cuda cpu; do
    run bench-fandhe infer "$dev" 64 fresh --phases
    run bench-fandhe infer "$dev" 64 reuse --phases
  done
fi

# (a-tf32) GEMM — TF32 Tensor Core opt-in スイープ。fresh のみ（`summarize.py` (a-tf32) 節は `mode="fresh"`
# 既定で行を拾う・bench-burn の cuda gemm 行も fresh のみ）。
# bench-fandhe は `--task gemm --device cuda` 限定で `--tf32` を受理する
# （`validate_tf32_flag`。他 task／device・`--phases`／`--device-checksum`／
# `--managed`／`--pinned-h2d` との併用は非対象）。bench-candle は `--tf32` を
# 結線済み。bench-burn は `--tf32` を必ず MEASURE_ERROR で
# fail-fast する仕様のため対象外とする（(a') と同じ理由: 対象外の既知
# 失敗で skipped-cuda.log を汚さない）。burn の cuda gemm 行は通常スイープ
# （(a)）で `tf32:true` として記録されるため、
# `summarize.py` (a-tf32) 節には fandhe-ai／candle／burn の 3 フレームワーク
# が並ぶ。
for bin in "${BINS[@]}"; do
  if [[ "$bin" == "bench-fandhe" || "$bin" == "bench-candle" ]]; then
    for n in 256 512 1024 2048 4096; do
      run "$bin" gemm cuda "$n" fresh --tf32
    done
  fi
done

echo "done. results in $OUT ; failures (if any) in $SKIP"
