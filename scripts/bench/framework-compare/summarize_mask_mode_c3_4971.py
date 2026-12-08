#!/usr/bin/env python3
"""#4962 Phase 1 の改善後の C3 学習の判定表を作る（イシュー #4971）。

使い方: summarize_mask_mode_c3_4971.py <root> <基準 rev ラベル> <最新 rev ラベル>
- 入力: <root>/<rev>-{add,fill}-T135/（run_breakdown_train_c3_fixed_t_4833.sh の出力。層 0/a/b）と
  <root>/<rev>-{add,fill}-T135-d/（run_backward_breakdown_c3_4922.sh の出力。層 d）。
- 判定式は PROCEDURE.txt で計測前に固定した値（下の定数）。丸め前のマイクロ秒で判定し、表示だけ ms に丸める。
- round が MIN_ROUNDS 未満・hard 条件の不成立・初回 loss の不一致は判定不能にする。標準ライブラリのみ。
"""

import glob
import json
import os
import re
import statistics
import sys

SEQ = 135
MIN_ROUNDS = 3
DEVICES = ("cpu", "metal")
MODES = ("add", "fill")
LOSS_REL_TOL = 1e-3
LOSS_ABS_TOL = 1e-5
RELU_MASK_MAX_GAIN_US = 5000.0  # #4963: 層 A・fill の fwd_relu_mask_max の短縮幅
HALF = 0.5  # #4964 Reshape・#4966 Max の VJP
TWO_THIRDS = 2.0 / 3.0  # #4967 Relu の VJP
DEFERRED_GAIN_US = 1000.0  # #4965: count=0 でなければ短縮幅
CONV_SECTIONS = ("fwd_conv1d_k3", "fwd_conv1d_k5", "fwd_conv1d_k7")
LAYER_A_SECTIONS = ("fwd_relu_mask_max", "backward", "fwd_embedding")
D_LABELS = ("Reshape", "Max", "Relu", "MaskedFill", "Amax")


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def med(xs):
    xs = list(xs)
    return statistics.median(xs) if xs else 0.0


def stat(xs):
    """round ごとの値の (中央値, 最小, 最大, 個数)。"""
    xs = list(xs)
    return (med(xs), min(xs), max(xs), len(xs)) if xs else (0.0, 0.0, 0.0, 0)


def read_rounds(outdir, dev, layer):
    """round 番号 → 行リスト。ファイル名 r<round>_<dev>_<layer>.jsonl。"""
    rows = {}
    for p in glob.glob(os.path.join(outdir, f"r*_{dev}_{layer}.jsonl")):
        m = re.fullmatch(rf"r(\d+)_{dev}_{layer}\.jsonl", os.path.basename(p))
        if m:
            rows[int(m.group(1))] = load(p)
    return rows


def step_rows(rounds):
    return [r for rows in rounds.values() for r in rows if r.get("kind") == "step"]


def collect(root, rev, mode, dev):
    """1 つの (rev, mode, dev) の round 別データ。"""
    base = os.path.join(root, f"{rev}-{mode}-T{SEQ}")
    return {
        "0": read_rounds(base, dev, "0"),
        "a": read_rounds(base, dev, "a"),
        "d": read_rounds(base + "-d", dev, "d"),
    }


def step0_us(data):
    return stat(r["step_us_median"] for r in step_rows(data["0"]))


def section_us(data, name):
    names = name if isinstance(name, tuple) else (name,)
    return stat(sum(r["sections_us_median"].get(n, 0.0) for n in names) for r in step_rows(data["a"]))


def d_rows(data):
    return [r for rows in data["d"].values() for r in rows if r.get("kind") == "backward_breakdown"]


def vjp_us(data, label):
    return stat(r["vjp_by_label"].get(label, {}).get("us", 0.0) for r in d_rows(data))


def vjp_count(data, label):
    return stat(r["vjp_by_label"].get(label, {}).get("count", 0.0) for r in d_rows(data))


def deferred(data):
    us = stat(r["total_inner"]["deferred_recompute"]["us"] for r in d_rows(data))
    cnt = stat(r["total_inner"]["deferred_recompute"]["count"] for r in d_rows(data))
    return us, cnt


def loss_mismatch(v, ref):
    """初回 loss の一致判定（相対 1e-3 未満 または 絶対 1e-5 未満なら一致）。"""
    d = abs(v - ref)
    return not (d < LOSS_ABS_TOL or d < LOSS_REL_TOL * abs(ref))


def required_metric_violations(tag, mode, data):
    """判定に使う行・指標が round ごとに揃っているか。欠落は 0.0 扱いにせず判定不能にする。"""
    out = []
    for layer in ("0", "a"):
        n = sum(1 for rows in data[layer].values() if any(r.get("kind") == "step" for r in rows))
        if n < MIN_ROUNDS:
            out.append(f"{tag}: 層 {layer} の step 行を持つ round が {n}（{MIN_ROUNDS} 未満）")
    d_ok = sum(
        1 for rows in data["d"].values()
        if any(r.get("kind") == "step" for r in rows) and any(r.get("kind") == "backward_breakdown" for r in rows)
    )
    if d_ok < MIN_ROUNDS:
        out.append(f"{tag}: 層 d の step 行と backward_breakdown 行を両方持つ round が {d_ok}（{MIN_ROUNDS} 未満）")
    for r in step_rows(data["0"]):
        if "step_us_median" not in r:
            out.append(f"{tag}: 層 0 の step 行に step_us_median がない")
    for r in step_rows(data["a"]):
        sec = r.get("sections_us_median")
        if not isinstance(sec, dict) or not all(n in sec for n in LAYER_A_SECTIONS + CONV_SECTIONS):
            out.append(f"{tag}: 層 a の step 行に必須区間（sections_us_median）が欠落")
    for r in d_rows(data):
        by = r.get("vjp_by_label")
        if not isinstance(by, dict):
            out.append(f"{tag}: 層 d の行に vjp_by_label がない")
        elif mode == "add" and not all(isinstance(by.get(lab), dict) and "us" in by[lab]
                                       for lab in ("Reshape", "Max", "Relu")):
            out.append(f"{tag}: 層 d の VJP ラベル（Reshape・Max・Relu）または us が欠落")
        dr = (r.get("total_inner") or {}).get("deferred_recompute")
        if not isinstance(dr, dict) or "us" not in dr or "count" not in dr:
            out.append(f"{tag}: 層 d の total_inner.deferred_recompute（us・count）が欠落")
    return sorted(set(out))


def hard_violations(datas):
    """datas: {(rev, mode, dev): data}。round 数・all_finite・pad_row_zero・seq_len・初回 loss の一致。"""
    out = []
    first = {}
    for (rev, mode, dev), data in datas.items():
        tag = f"{rev}/{mode}/{dev}"
        for layer in ("0", "a", "d"):
            if len(data[layer]) < MIN_ROUNDS:
                out.append(f"{tag}: 層 {layer} の round が {len(data[layer])}（{MIN_ROUNDS} 未満）")
        out += required_metric_violations(tag, mode, data)
        rows = step_rows(data["0"]) + step_rows(data["a"]) + step_rows(data["d"])
        for r in rows:
            if not r["all_finite"]:
                out.append(f"{tag}: all_finite が false")
            if not r["pad_row_zero"]:
                out.append(f"{tag}: pad_row_zero が false")
            if r["seq_len"] != SEQ:
                out.append(f"{tag}: seq_len={r['seq_len']}")
            first.setdefault(dev, []).append((tag, r["loss_first"]))
    for dev, items in first.items():
        ref = items[0][1]
        for tag, v in items:
            if loss_mismatch(v, ref):
                out.append(f"{dev}: loss_first 不一致 {tag}={v} 基準={ref}")
    return out


def verdict_gain(base, after, need_us):
    """短縮幅 base-after が need_us 以上なら達成（丸め前）。"""
    return "達成" if base - after >= need_us else "未達"


def verdict_ratio(base, after, ratio):
    """after <= base*ratio なら達成（丸め前）。base が 0 以下は判定不能。"""
    if base <= 0:
        return "判定不能"
    return "達成" if after <= base * ratio else "未達"


def verdict_deferred(base_us, after_us, after_count):
    if after_count == 0:
        return "達成"
    return verdict_gain(base_us, after_us, DEFERRED_GAIN_US)


def ms(us):
    return f"{us / 1000.0:.2f}"


def cell(s):
    return f"{ms(s[0])}（{ms(s[1])}–{ms(s[2])}）"


def ratio_txt(a, b):
    return "n/a" if b <= 0 else f"{a / b:.3f}"


def judgement_rows(base, after):
    """基準・最新の {mode: data}（同じ dev）から判定行 (子, 内容, 基準, 最新, 比・差, 判定) を作る。"""
    rows = []
    b = section_us(base["fill"], "fwd_relu_mask_max")
    a = section_us(after["fill"], "fwd_relu_mask_max")
    rows.append(("#4963", "層 A・fill の fwd_relu_mask_max（差 ≥ 5 ms）", cell(b), cell(a),
                 f"差 {ms(b[0] - a[0])} ms（比 {ratio_txt(a[0], b[0])}）",
                 verdict_gain(b[0], a[0], RELU_MASK_MAX_GAIN_US)))
    for rid, label, ratio, text in (
        ("#4964", "Reshape", HALF, "≤ 1/2"),
        ("#4966", "Max", HALF, "≤ 1/2"),
        ("#4967", "Relu", TWO_THIRDS, "≤ 2/3"),
    ):
        b = vjp_us(base["add"], label)
        a = vjp_us(after["add"], label)
        rows.append((rid, f"層 d・add の {label} の VJP（{text}）", cell(b), cell(a),
                     f"比 {ratio_txt(a[0], b[0])}", verdict_ratio(b[0], a[0], ratio)))
    bu, bc = deferred(base["add"])
    au, ac = deferred(after["add"])
    rows.append(("#4965", "層 d・add の total_inner.deferred_recompute（0 回、または差 ≥ 1 ms）",
                 f"{cell(bu)} / {bc[0]:.0f} 回", f"{cell(au)} / {ac[0]:.0f} 回",
                 f"差 {ms(bu[0] - au[0])} ms", verdict_deferred(bu[0], au[0], ac[0])))
    return rows


def render(root, base_rev, after_rev):
    datas = {}
    for rev in (base_rev, after_rev):
        for mode in MODES:
            for dev in DEVICES:
                datas[(rev, mode, dev)] = collect(root, rev, mode, dev)
    bad = hard_violations(datas)
    out = [f"# #4971 判定表（T={SEQ}・基準 {base_rev}・最新 {after_rev}）", ""]
    if bad:
        out.append("判定不能（hard 条件・入力検査）:")
        out += [f"- {x}" for x in bad]
        return "\n".join(out) + "\n", False
    for dev in DEVICES:
        base = {m: datas[(base_rev, m, dev)] for m in MODES}
        after = {m: datas[(after_rev, m, dev)] for m in MODES}
        out += [f"## {dev}", "", "| 子 | 内容 | 基準 ms（min–max） | 最新 ms（min–max） | 比・差 | 判定 |",
                "|---|---|---|---|---|---|"]
        for r in judgement_rows(base, after):
            out.append("| " + " | ".join(r) + " |")
        out += ["", "層 0 の step 時間（判定なし）:", "", "| mode | 基準 ms | 最新 ms |", "|---|---|---|"]
        for m in MODES:
            out.append(f"| {m} | {cell(step0_us(base[m]))} | {cell(step0_us(after[m]))} |")
        out += ["", "層 A の主要区間:", "", "| mode | 区間 | 基準 ms | 最新 ms |", "|---|---|---|---|"]
        for m in MODES:
            for name in LAYER_A_SECTIONS + (CONV_SECTIONS,):
                label = "conv1d 順伝播の和" if isinstance(name, tuple) else name
                out.append(f"| {m} | {label} | {cell(section_us(base[m], name))} | {cell(section_us(after[m], name))} |")
        out += ["", "層 d の VJP ラベル:", "",
                "| mode | label | 基準 ms | 基準 count | 最新 ms | 最新 count |", "|---|---|---|---|---|---|"]
        for m in MODES:
            present = {k for d in (base[m], after[m]) for r in d_rows(d) for k in r["vjp_by_label"]}
            for lab in [x for x in D_LABELS if x in present]:
                out.append(f"| {m} | {lab} | {cell(vjp_us(base[m], lab))} | {vjp_count(base[m], lab)[0]:.0f} | "
                           f"{cell(vjp_us(after[m], lab))} | {vjp_count(after[m], lab)[0]:.0f} |")
            bu, bc = deferred(base[m])
            au, ac = deferred(after[m])
            out.append(f"| {m} | deferred_recompute | {cell(bu)} | {bc[0]:.0f} | {cell(au)} | {ac[0]:.0f} |")
        out.append("")
    return "\n".join(out) + "\n", True


def main(argv):
    if len(argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    text, ok = render(argv[1], argv[2], argv[3])
    sys.stdout.write(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
