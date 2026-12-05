#!/usr/bin/env python3
"""C3 内訳ランナーの出力（r<round>_<dev>_<layer>.jsonl）を記録の表の形に集計する（イシュー #4833）。

使い方: summarize_breakdown_c3_4833.py <outdir>...
- 層 0: 5 round の step 中央値の中央値と min–max（RULE 8）。
- 層 A: 区間を記録 §4.1 の行にまとめ、round 中央値（ms）と層 0 に対する割合。
- 層 B: op ごとの順伝播／逆伝播の round 中央値（ms）。
- hard 条件: all_finite・pad_row_zero・最初の step の loss。
"""

import glob
import json
import os
import statistics
import sys

GROUPS = [
    ("backward（全体）", ["backward"]),
    ("順伝播 conv1d（k=3/5/7 の合計）", ["fwd_conv1d_k3", "fwd_conv1d_k5", "fwd_conv1d_k7"]),
    ("順伝播 relu＋マスク＋max（3 本）", ["fwd_relu_mask_max"]),
    ("順伝播 embedding", ["fwd_embedding"]),
    ("順伝播 linear / dropout / cat / loss", ["fwd_linear", "fwd_dropout", "fwd_cat", "fwd_loss"]),
    ("AdamW 更新", ["adamw_update"]),
    ("データ準備・tape 作成・葉登録・勾配読み出し", ["data_prep", "tape_create", "leaf_upload", "grad_readout"]),
]


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(d):
    print(f"# {os.path.basename(os.path.normpath(d))}")
    for dev in ("cpu", "metal"):
        z = [load(p)[0] for p in sorted(glob.glob(f"{d}/r*_{dev}_0.jsonl"))]
        a = [load(p)[0] for p in sorted(glob.glob(f"{d}/r*_{dev}_a.jsonl"))]
        b = [load(p) for p in sorted(glob.glob(f"{d}/r*_{dev}_b.jsonl"))]
        if not z:
            continue
        s0 = [r["step_us_median"] for r in z]
        med0 = statistics.median(s0)
        print(f"## {dev}  T={z[0]['seq_len']}  rounds={len(z)}")
        print(f"層 0: {med0 / 1e3:.1f} ms（{min(s0) / 1e3:.1f}–{max(s0) / 1e3:.1f}）")
        hard = all(r["all_finite"] and r["pad_row_zero"] for r in z + a)
        print(f"hard: all_finite・pad_row_zero={hard} loss_first={sorted({r['loss_first'] for r in z + a})}")
        if a:
            sa = statistics.median(r["sum_of_sections_us"] for r in a)
            print(f"層 A: 区間の和 {sa / 1e3:.1f} ms（層 0 比 {100 * (sa - med0) / med0:+.1f}%）")
            for name, keys in GROUPS:
                v = statistics.median(sum(r["sections_us_median"].get(k, 0.0) for k in keys) for r in a)
                print(f"  {name:<34} {v / 1e3:7.1f} ms  {100 * v / med0:5.1f}%")
        if b:
            ops = [o["op"] for o in b[0]]
            print("層 B（ms・順/逆）:")
            for op in ops:
                fw = statistics.median(next(o for o in r if o["op"] == op)["fwd_us"] for r in b)
                bw = statistics.median(next(o for o in r if o["op"] == op)["bwd_us"] for r in b)
                print(f"  {op:<14} {fw / 1e3:7.1f} {bw / 1e3:7.1f}")
            conv_b = sum(
                statistics.median(next(o for o in r if o["op"] == op)["bwd_us"] for r in b)
                for op in ops
                if op.startswith("conv1d")
            )
            print(f"  conv1d 逆伝播の和 {conv_b / 1e3:.1f} ms（層 0 比 {100 * conv_b / med0:.1f}%）")
    print()


def main(argv):
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    for d in argv[1:]:
        summarize(d)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
