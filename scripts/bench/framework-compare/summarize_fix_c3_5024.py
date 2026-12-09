#!/usr/bin/env python3
"""候補 E の修正前後（#5025）の判定表を作る（イシュー #5024）。標準ライブラリのみ。

- steps <root>: <root>/{before,after}-<sha>-{add,fill}-T135/（run_breakdown_train_c3_fixed_t_4833.sh の出力）を比べる。
- 判定式・閾値は remeasure-5024/PROCEDURE.txt で計測前に固定した値（下の定数）。丸め前の µs で判定する。
- 欠落・round 不足・hard 条件の不成立は判定不能（0 で埋めない）。
"""
import glob
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_candidates_c3_5012 as base  # noqa: E402

MIN_ROUNDS = base.MIN_ROUNDS
MODES = base.MODES
DEVICES = base.DEVICES
T_FILL_US = 950.0  # #5012 で固定した E の fill の閾値
SIDES = ("before", "after")
DIR_RE = re.compile(r"^(before|after)-([0-9a-f]{7,40})-(add|fill)-T135$")


def collect(root):
    found = {}
    for d in sorted(glob.glob(os.path.join(root, "*-T135"))):
        m = DIR_RE.match(os.path.basename(d))
        if not m:
            raise ValueError(f"{d}: ディレクトリ名が不正")
        key = (m.group(1), m.group(3))
        if key in found:
            raise ValueError(f"{d}: 重複")
        found[key] = (m.group(2), d)
    return found


def load_layer(d, device, mode, layer):
    """[(round 名, step_us_median, loss_first, hard_ok)]"""
    out = []
    suffix = f"_{device}_{layer}.jsonl"
    for p in sorted(glob.glob(os.path.join(d, f"r*{suffix}"))):
        r = base.step_row(p, device, mode, layer)
        out.append((os.path.basename(p)[: -len(suffix)], float(r["step_us_median"]),
                    float(r["loss_first"]), base.hard_ok(r)))
    return out


def load_cell(d, device, mode):
    """層 0・a の行を返す。round 集合が層で一致しなければ ValueError。"""
    l0, la = load_layer(d, device, mode, "0"), load_layer(d, device, mode, "a")
    if [x[0] for x in l0] != [x[0] for x in la]:
        raise ValueError(f"{d}: 層 0 と層 a の round 集合が一致しない")
    return {"0": l0, "a": la}


def stats(vals):
    return statistics.median(vals), min(vals), max(vals)


def build(root):
    found = collect(root)
    data, bad = {}, []
    shas = {side: {found[(side, m)][0] for m in MODES if (side, m) in found} for side in SIDES}
    for side in SIDES:
        if len(shas[side]) > 1:
            bad.append(f"rev: {side} のリビジョンが mode 間で一致しない: {sorted(shas[side])}")
    if len(shas["before"]) == 1 and shas["before"] == shas["after"]:
        bad.append("rev: before と after が同じリビジョン")
    for dev in DEVICES:
        for mode in MODES:
            losses = []
            for side in SIDES:
                k = (dev, mode, side)
                if (side, mode) not in found:
                    data[k] = None
                    bad.append(f"{dev}/{mode}/{side}: 記録なし")
                    continue
                try:
                    cell = load_cell(found[(side, mode)][1], dev, mode)
                except ValueError as e:
                    data[k] = None
                    bad.append(f"{dev}/{mode}/{side}: 測定条件が不一致: {e}")
                    continue
                data[k] = cell
                n = len(cell["0"])
                if n < MIN_ROUNDS:
                    bad.append(f"{dev}/{mode}/{side}: round が {n} < {MIN_ROUNDS}")
                if not all(x[3] for layer in cell.values() for x in layer):
                    bad.append(f"{dev}/{mode}/{side}: all_finite／pad_row_zero が層 0・a のいずれかで成り立たない")
                losses += [x[2] for layer in cell.values() for x in layer]
            if losses and not all(base.loss_close(losses[0], x) for x in losses):
                bad.append(f"{dev}/{mode}: loss_first が before と after の間で一致しない")
    return found, data, bad


def vals(cell, layer):
    return [x[1] for x in cell[layer]]


def gaps(cell):
    """round ごとの G = 層 0 − 層 a（同じ round の対）。"""
    return [a[1] - b[1] for a, b in zip(cell["0"], cell["a"])]


def usable(data, dev, mode):
    b, a = data[(dev, mode, "before")], data[(dev, mode, "after")]
    if not b or not a or len(b["0"]) < MIN_ROUNDS or len(a["0"]) < MIN_ROUNDS:
        return None
    return b, a


def pair(data, dev, mode, layer):
    ba = usable(data, dev, mode)
    if ba is None:
        return None
    mb, lb, hb = stats(vals(ba[0], layer))
    ma, la, ha = stats(vals(ba[1], layer))
    return {"delta": mb - ma, "s": max(hb - lb, ha - la)}


def gap_pair(data, dev, mode):  # dev: "metal" か "cpu"（呼び出しは data, 装置名, mode の 3 引数）
    ba = usable(data, dev, mode)
    if ba is None:
        return None
    mb, lb, hb = stats(gaps(ba[0]))
    ma, la, ha = stats(gaps(ba[1]))
    return {"before": (mb, lb, hb), "after": (ma, la, ha), "shrunk": (mb - ma) > max(hb - lb, ha - la)}


def verdict(p, t, unusable):
    if unusable or p is None:
        return "判定不能"
    if p["delta"] > p["s"] and p["delta"] >= t:
        return "効果あり"
    if p["delta"] < -p["s"]:
        return "悪化"
    return "効果なし"


def cell_text(cell, layer):
    if not cell or not cell[layer]:
        return "n/a"
    m, lo, hi = stats(vals(cell, layer))
    return f"{m / 1000:.3f}（{lo / 1000:.3f}–{hi / 1000:.3f}）"


def drift_row(p, unusable=False):
    if unusable or p is None:
        return "n/a | n/a | 判定不能"
    note = "ドリフトの疑い" if abs(p["delta"]) > p["s"] else "S_pair 以内"
    return f"{p['delta'] / 1000:+.3f} | {p['s'] / 1000:.3f} | {note}"


def steps(root):
    found, data, bad = build(root)
    rev_bad = any(b.startswith("rev:") for b in bad)
    unusable = {dev: rev_bad or any(b.startswith(dev + "/") for b in bad) for dev in DEVICES}
    out = ["# #5024 判定表（T=135・step_us_median。ms は 5 round の中央値、括弧は min–max）", ""]
    out.append("リビジョン: " + " ".join(f"{s}={found[(s, 'fill')][0] if (s, 'fill') in found else '-'}" for s in SIDES))
    out += ["", "## hard 条件・欠落"]
    out.extend(["- " + b for b in bad] or ["- 全て成立（all_finite・pad_row_zero・loss_first 一致・round >= 3）"])
    for dev in DEVICES:
        out += ["", f"## {dev} の層 0 と層 a", "", "| mode | 層 | before ms | after ms |", "|---|---|---|---|"]
        for mode in MODES:
            for layer in ("0", "a"):
                out.append(f"| {mode} | {layer} | {cell_text(data[(dev, mode, 'before')], layer)} | "
                           f"{cell_text(data[(dev, mode, 'after')], layer)} |")
    out += ["", "## Metal・層 0 の判定（Δ = before − after。正なら短縮）", "",
            "| mode | Δ ms | S_pair ms | 閾値 T ms | 判定 |", "|---|---|---|---|---|"]
    for mode in MODES:
        p = pair(data, "metal", mode, "0")
        ds = "n/a" if p is None else f"{p['delta'] / 1000:+.3f}"
        ss = "n/a" if p is None else f"{p['s'] / 1000:.3f}"
        if mode == "add":
            note = "判定しない（対照）"
            if unusable["metal"]:
                note += "・判定不能（hard 条件・リビジョン不成立）"
            elif p is not None and abs(p["delta"]) > p["s"]:
                note += "・ドリフトの疑い（|Δ| > S_pair）"
            out.append(f"| {mode} | {ds} | {ss} | - | {note} |")
        else:
            v = verdict(p, T_FILL_US, unusable["metal"])
            out.append(f"| {mode} | {ds} | {ss} | {T_FILL_US / 1000:.2f} | **{v}** |")
    out += ["", "## 層 a の対照（判定しない。|Δ_a| > S_pair はドリフトの疑い）", "",
            "| device | mode | Δ_a ms | S_pair ms | 注記 |", "|---|---|---|---|---|"]
    for dev in DEVICES:
        for mode in MODES:
            out.append(f"| {dev} | {mode} | {drift_row(pair(data, dev, mode, 'a'), unusable[dev])} |")
    out += ["", "## CPU・層 0 の対照（判定しない）", "", "| mode | Δ ms | S_pair ms | 注記 |", "|---|---|---|---|"]
    for mode in MODES:
        out.append(f"| {mode} | {drift_row(pair(data, 'cpu', mode, '0'), unusable['cpu'])} |")
    out += ["", "## Metal の G = 層 0 − 層 a（同じ round の対。ms の中央値と min–max）", "",
            "| mode | before G | after G | 縮んだ |", "|---|---|---|---|"]
    for mode in MODES:
        g = gap_pair(data, "metal", mode)
        if g is None:
            out.append(f"| {mode} | n/a | n/a | 判定不能 |")
            continue

        def f(t):
            return f"{t[0] / 1000:+.3f}（{t[1] / 1000:+.3f}–{t[2] / 1000:+.3f}）"

        v = "判定不能" if unusable["metal"] else ("縮んだ" if g["shrunk"] else "縮んでいない")
        out.append(f"| {mode} | {f(g['before'])} | {f(g['after'])} | {v} |")
    return "\n".join(out) + "\n"


def main(argv):
    if len(argv) != 3 or argv[1] != "steps":
        print("usage: summarize_fix_c3_5024.py steps <root>", file=sys.stderr)
        return 2
    try:
        sys.stdout.write(steps(argv[2]))
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as e:
        print(f"中断: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
