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


ROUNDS = 5
KERNELS = (3, 5, 7)
SECTIONS = ("fwd", "dW", "dX")
EXPECTED = {(str(k), s) for k in KERNELS for s in SECTIONS}
SHAPES = len(EXPECTED)


def validate(rows):
    """round 1..ROUNDS それぞれに SHAPES 形が重複なく揃っているかを検査し、問題の説明を返す（空なら正常）。"""
    per_round = {}
    for d in rows:
        per_round.setdefault(d.get("round"), []).append((d["k_conv"], d["section"]))
    problems = []
    for r in range(1, ROUNDS + 1):
        keys = per_round.get(str(r), [])
        if len(keys) != SHAPES or set(keys) != EXPECTED:
            missing = sorted(EXPECTED - set(keys))
            extra_keys = sorted(set(keys) - EXPECTED)
            problems.append(f"round {r}: {len(keys)} 行（重複除き {len(set(keys))} 形。不足 {missing}・余剰 {extra_keys}。期待 k_conv=3/5/7 x fwd/dW/dX の {SHAPES} 形）")
    extra = sorted(k for k in per_round if k not in {str(r) for r in range(1, ROUNDS + 1)})
    if extra:
        problems.append(f"想定外の round: {extra}")
    return problems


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
        rows = parse(fh)
    problems = validate(rows)
    if problems:
        print("結果が不完全（規定の 5 round × 9 形が揃っていない）: " + "; ".join(problems), file=sys.stderr)
        return 1
    print(render(aggregate(rows), step))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
