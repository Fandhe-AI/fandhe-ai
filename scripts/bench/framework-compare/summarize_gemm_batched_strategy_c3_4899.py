#!/usr/bin/env python3
"""イシュー #4899: run_gemm_batched_strategy_c3_4899.sh の結果（`round=N C3DIAG k=v ...` 行）を形ごとに集計する。

- 出力: Markdown の表（形ごとの戦略・SME 選択・両腕の中央値の中央値と min–max・bit 不一致の合計）。
- 見込み: sme_selected の形について per_gemm − batch の中央値差を出す（RULE.txt の算出規則）。
- python3 標準ライブラリのみ。使い方: python3 -I summarize_...py <results.txt> [step_ms]
"""
import statistics
import sys

STEP_MS_DEFAULT = 77.6  # train-c3-step-breakdown.md §15.1 の CPU step


def parse(lines):
    rows = []
    for line in lines:
        parts = line.split()
        if len(parts) < 3 or parts[1] != "C3DIAG":
            continue
        d = dict(p.split("=", 1) for p in parts if "=" in p)
        rows.append(d)
    return rows


def aggregate(rows):
    groups = {}
    for d in rows:
        groups.setdefault((int(d["k_conv"]), d["section"]), []).append(d)
    out = []
    for key in sorted(groups):
        g = groups[key]
        f = lambda name: [float(x[name]) for x in g]
        out.append({
            "k_conv": key[0], "section": key[1], "rounds": len(g),
            "mkn": (g[0]["m"], g[0]["k"], g[0]["n"]), "transpose": g[0]["transpose"],
            "auto": g[0]["auto"], "sme": g[0]["sme_selected"] == "true",
            "per_med": statistics.median(f("per_gemm_ms_median")),
            "per_min": min(f("per_gemm_ms_min")), "per_max": max(f("per_gemm_ms_max")),
            "bat_med": statistics.median(f("batch_ms_median")),
            "bat_min": min(f("batch_ms_min")), "bat_max": max(f("batch_ms_max")),
            "mismatch": sum(int(x["bit_mismatch"]) for x in g),
        })
    return out


def render(aggs, step_ms):
    lines = ["| k_conv | 区分 | m×k×n | 転置 | 自動の戦略 | SME | per_gemm ms（中央値の中央値・min–max） | batch ms（同） | bit 不一致 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for a in aggs:
        m, k, n = a["mkn"]
        lines.append(
            f"| {a['k_conv']} | {a['section']} | {m}×{k}×{n} | {a['transpose']} | {a['auto']} | {'選択' if a['sme'] else '-'} "
            f"| {a['per_med']:.3f}（{a['per_min']:.3f}–{a['per_max']:.3f}） "
            f"| {a['bat_med']:.3f}（{a['bat_min']:.3f}–{a['bat_max']:.3f}） | {a['mismatch']} |")
    sme = [a for a in aggs if a["sme"]]
    lines.append("")
    if not sme:
        lines.append("SME が選ばれる形: 該当なし。")
    for a in sme:
        d = a["per_med"] - a["bat_med"]
        lines.append(f"- 見込み k_conv={a['k_conv']} {a['section']}: 差 {d:+.3f} ms/回（1 step 1 回）= step {step_ms} ms の {d / step_ms * 100:+.1f}%")
    return "\n".join(lines)


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    step = float(argv[2]) if len(argv) > 2 else STEP_MS_DEFAULT
    with open(argv[1], encoding="utf-8") as fh:
        print(render(aggregate(parse(fh)), step))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
