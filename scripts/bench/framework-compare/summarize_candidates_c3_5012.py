#!/usr/bin/env python3
"""候補 D・E の効果の判定表を作る（イシュー #5012）。標準ライブラリのみ。

- steps <root>: <root>/rev{0..3}-<sha>-{add,fill}-T135/（run_breakdown_train_c3_fixed_t_4833.sh の出力）の層 0 を比べる。
- power <gpu-power-root>: <root>/{rev0-*,rev3-*}/r{1,2}/{c3-add,c3-fill}/ の idle residency を (0) と (3) で比べる。
- 判定式・閾値は remeasure-5012/PROCEDURE.txt で計測前に固定した値（下の定数）。丸め前の µs で判定する。
- 欠落・round 不足・hard 条件の不成立は判定不能（0 で埋めない）。
"""
import glob
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_gpu_power_c3_5000 as gp  # noqa: E402

MIN_ROUNDS = 3
MODES = ("add", "fill")
DEVICES = ("metal", "cpu")
LOSS_REL, LOSS_ABS = 1e-3, 1e-5
# (候補, 前の rev, 後の rev, {mode: 閾値 µs。None は判定しない})
CANDIDATES = (
    ("D1", 0, 1, {"add": 750.0, "fill": 750.0}),
    ("D2", 1, 2, {"add": 500.0, "fill": 500.0}),
    ("E", 2, 3, {"add": None, "fill": 950.0}),
)
SIZE_LIMIT = 16 * 1024 * 1024
DIR_RE = re.compile(r"^rev([0-3])-([0-9a-f]{7,40})-(add|fill)-T135$")


def read_rows(path):
    if os.path.getsize(path) > SIZE_LIMIT:
        raise ValueError(f"{path}: サイズ上限超え")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    if not all(isinstance(r, dict) for r in rows):
        raise ValueError(f"{path}: オブジェクトでない行")
    return rows


SEQ_LEN, STEPS = 135, 60
LAYERS = ("0", "a")  # step 行を持つ層（層 b は op 行だけで hard 条件の項目がない）


def step_row(path, device, mode, layer):
    """step 行を 1 つ読み、測定条件（device・layer・mask_mode・seq_len・steps）が期待と違えば ValueError。"""
    step = [r for r in read_rows(path) if r.get("kind") == "step"]
    if len(step) != 1:
        raise ValueError(f"{path}: step 行が 1 行でない")
    r = step[0]
    want = {"device": device, "layer": layer, "mask_mode": mode, "seq_len": SEQ_LEN, "steps": STEPS}
    for k, v in want.items():
        if r.get(k) != v:
            raise ValueError(f"{path}: {k}={r.get(k)!r} が期待 {v!r} と違う")
    return r


def hard_ok(r):
    return r.get("all_finite") is True and r.get("pad_row_zero") is True


def load_layer0(d, device, mode):
    """round ごとの層 0 の step 行。[(step_us_median, loss_first, hard_ok)]"""
    out = []
    for p in sorted(glob.glob(os.path.join(d, f"r*_{device}_0.jsonl"))):
        r = step_row(p, device, mode, "0")
        out.append((float(r["step_us_median"]), float(r["loss_first"]), hard_ok(r)))
    return out


def layers_hard_ok(d, device, mode):
    """(層 0・a の全 run で all_finite・pad_row_zero が成り立つか, 層 a の loss_first 一覧)。

    層 a は時間の判定に使わない。loss_first は rev 間一致の検査用に返す。

    層ごとの round 集合が層 0 と一致しない（欠落・過不足）ときは ValueError（判定不能）。
    """
    files = {layer: sorted(glob.glob(os.path.join(d, f"r*_{device}_{layer}.jsonl"))) for layer in LAYERS}
    suffix = {layer: f"_{device}_{layer}.jsonl" for layer in LAYERS}
    rounds = {layer: [os.path.basename(p)[: -len(suffix[layer])] for p in ps] for layer, ps in files.items()}
    base = rounds[LAYERS[0]]
    for layer in LAYERS:
        if rounds[layer] != base:
            raise ValueError(f"{d}: 層 {layer} の round 集合 {rounds[layer]} が層 {LAYERS[0]} の {base} と一致しない")
    ok, losses = True, []
    for layer in LAYERS:
        for p in files[layer]:
            r = step_row(p, device, mode, layer)
            ok = ok and hard_ok(r)
            if layer != LAYERS[0]:
                if not isinstance(r.get("loss_first"), (int, float)):
                    raise ValueError(f"{p}: loss_first が数値でない")
                losses.append(float(r["loss_first"]))
    return ok, losses


def loss_close(a, b):
    d = abs(a - b)
    return d < LOSS_ABS or d / max(abs(a), abs(b), 1e-30) < LOSS_REL


def collect(root):
    revs = {}  # (rev, mode) -> (sha, dir)
    for d in sorted(glob.glob(os.path.join(root, "rev*-T135"))):
        m = DIR_RE.match(os.path.basename(d))
        if not m:
            raise ValueError(f"{d}: ディレクトリ名が不正")
        key = (int(m.group(1)), m.group(3))
        if key in revs:
            raise ValueError(f"{d}: 重複")
        revs[key] = (m.group(2), d)
    return revs


def stats(rows):
    v = [r[0] for r in rows]
    return statistics.median(v), min(v), max(v)


def build(root):
    """data[(device, mode, rev)] = rows または None（欠落）。不成立の理由は bad に集める。"""
    revs = collect(root)
    data, bad = {}, []
    for dev in DEVICES:
        for mode in MODES:
            a_losses = []
            for rev in range(4):
                k = (rev, mode)
                if k not in revs:
                    data[(dev, mode, rev)] = None
                    bad.append(f"{dev}/{mode}/rev{rev}: 記録なし")
                    continue
                try:
                    rows = load_layer0(revs[k][1], dev, mode)
                    layers_ok, a_loss = layers_hard_ok(revs[k][1], dev, mode)
                except ValueError as e:  # 測定条件の不一致は判定不能（採用しない）
                    data[(dev, mode, rev)] = None
                    bad.append(f"{dev}/{mode}/rev{rev}: 測定条件が不一致: {e}")
                    continue
                data[(dev, mode, rev)] = rows
                a_losses.extend(a_loss)
                if len(rows) < MIN_ROUNDS:
                    bad.append(f"{dev}/{mode}/rev{rev}: round が {len(rows)} < {MIN_ROUNDS}")
                if not (all(r[2] for r in rows) and layers_ok):
                    bad.append(f"{dev}/{mode}/rev{rev}: all_finite／pad_row_zero が層 0・a のいずれかで成り立たない")
            ok = [data[(dev, mode, r)] for r in range(4) if data[(dev, mode, r)]]
            lf = [x[1] for rows in ok for x in rows] + a_losses
            if lf and not all(loss_close(lf[0], x) for x in lf):
                bad.append(f"{dev}/{mode}: loss_first が rev の間で一致しない")
    return revs, data, bad


def pair(data, dev, mode, a, b):
    ra, rb = data[(dev, mode, a)], data[(dev, mode, b)]
    if not ra or not rb or len(ra) < MIN_ROUNDS or len(rb) < MIN_ROUNDS:
        return None
    ma, mina, maxa = stats(ra)
    mb, minb, maxb = stats(rb)
    return {"delta": ma - mb, "s": max(maxa - mina, maxb - minb)}


def verdict_mode(p, t, unusable):
    if unusable or p is None:
        return "判定不能"
    if p["delta"] > p["s"] and p["delta"] >= t:
        return "効果あり"
    if p["delta"] < -p["s"]:
        return "悪化"
    return "効果なし"


def overall(vs):
    if any(v == "判定不能" for v in vs):
        return "判定不能"
    if any(v == "効果あり" for v in vs) and not any(v == "悪化" for v in vs):
        return "効果あり"
    return "効果なし"


def steps(root):
    revs, data, bad = build(root)
    # 判定不能は同じ device の不備のうち、その候補が使う rev・mode に限らず保守的に device 全体で扱う。
    unusable = {dev: any(b.startswith(dev + "/") for b in bad) for dev in DEVICES}
    out = ["# #5012 判定表（T=135・層 0・step_us_median。ms は 5 round の中央値、括弧は min–max）", ""]
    out.append("rev: " + " ".join(f"({r}) {revs[(r, 'add')][0] if (r, 'add') in revs else '-'}" for r in range(4)))
    out.append("")
    out.append("## hard 条件・欠落")
    out.extend(["- " + b for b in bad] or ["- 全て成立（all_finite・pad_row_zero・loss_first 一致・round >= 3）"])
    for dev in DEVICES:
        out += ["", f"## {dev} の層 0", "", "| mode | (0) ms | (1) ms | (2) ms | (3) ms |", "|---|---|---|---|---|"]
        for mode in MODES:
            cells = []
            for r in range(4):
                rows = data[(dev, mode, r)]
                if not rows:
                    cells.append("n/a")
                else:
                    m, lo, hi = stats(rows)
                    cells.append(f"{m / 1000:.3f}（{lo / 1000:.3f}–{hi / 1000:.3f}）")
            out.append(f"| {mode} | " + " | ".join(cells) + " |")
    out += ["", "## Metal の候補別の判定（Δ = 前 - 後。正なら短縮）", "",
            "| 候補 | mode | Δ ms | S_pair ms | 閾値 T ms | 判定 |", "|---|---|---|---|---|---|"]
    for name, a, b, ts in CANDIDATES:
        vs = []
        for mode in MODES:
            p = pair(data, "metal", mode, a, b)
            t = ts[mode]
            ds = "n/a" if p is None else f"{p['delta'] / 1000:+.3f}"
            ss = "n/a" if p is None else f"{p['s'] / 1000:.3f}"
            if t is None:
                note = "判定しない（対照）"
                if p is not None and abs(p["delta"]) > p["s"]:
                    note += "・ドリフトの疑い（|Δ| > S_pair）"
                out.append(f"| {name}（({a})→({b})） | {mode} | {ds} | {ss} | - | {note} |")
                continue
            v = verdict_mode(p, t, unusable["metal"])
            vs.append(v)
            out.append(f"| {name}（({a})→({b})） | {mode} | {ds} | {ss} | {t / 1000:.2f} | {v} |")
        out.append(f"| **{name} 総合** | | | | | **{overall(vs)}** |")
    out += ["", "## CPU の対照（判定しない。|Δ| > S_pair はドリフトの疑い）", "",
            "| 区間 | mode | Δ ms | S_pair ms | 注記 |", "|---|---|---|---|---|"]
    for name, a, b, _ in CANDIDATES:
        for mode in MODES:
            p = pair(data, "cpu", mode, a, b)
            if p is None:
                out.append(f"| {name}（({a})→({b})） | {mode} | n/a | n/a | 判定不能 |")
                continue
            note = "ドリフトの疑い" if abs(p["delta"]) > p["s"] else "S_pair 以内"
            out.append(f"| {name}（({a})→({b})） | {mode} | {p['delta'] / 1000:+.3f} | {p['s'] / 1000:.3f} | {note} |")
    return "\n".join(out) + "\n"


def power_judge(i0, i3):
    """idle residency（% ・[r1, r2]）の (0) と (3) を比べる。戻り値 (d, s, 判定)。"""
    s = max(abs(i0[0] - i0[1]), abs(i3[0] - i3[1]))
    d = [i0[k] - i3[k] for k in range(2)]
    v = "減った" if all(x > s for x in d) else "増えた" if all(-x > s for x in d) else "差は S 以内"
    return d, s, v


def power(root):
    sets = {}
    for rev in (0, 3):
        ds = glob.glob(os.path.join(root, f"rev{rev}-*"))
        if len(ds) != 1:
            raise ValueError(f"rev{rev} の記録ディレクトリが 1 つでない")
        sets[rev] = ds[0]
    agg = {}
    for rev, d in sets.items():
        for cond in ("c3-add", "c3-fill"):
            for rnd in gp.ROUNDS:
                run = os.path.join(d, rnd, cond)
                c, samples, info = gp.check_run(run)
                if c != cond:
                    raise ValueError(f"{run}: 条件が違う")
                agg[(rev, cond, rnd)] = (gp.aggregate(samples[gp.SKIP:]), info["step_us_median"])
    out = ["# #5012 powermetrics: (0) と (3) の idle residency（先頭 50 サンプルを除く 550 サンプルの時間加重平均）", ""]
    out += ["| 条件 | rev | r1 idle % | r2 idle % | r1 step ms | r2 step ms | step あたり idle ms（r1／r2） |",
            "|---|---|---|---|---|---|---|"]
    for cond in ("c3-add", "c3-fill"):
        for rev in (0, 3):
            a = [agg[(rev, cond, r)] for r in gp.ROUNDS]
            per = "／".join(f"{x[0]['idle'] / 100 * x[1] / 1000:.2f}" for x in a)
            out.append(f"| {cond} | ({rev}) | {a[0][0]['idle']:.2f} | {a[1][0]['idle']:.2f} | "
                       f"{a[0][1] / 1000:.2f} | {a[1][1] / 1000:.2f} | {per} |")
    out += ["", "## 判定（S = max(|(0) の r1-r2|, |(3) の r1-r2|)。両 round で (0)-(3) > S なら減った）", ""]
    for cond in ("c3-add", "c3-fill"):
        i0 = [agg[(0, cond, r)][0]["idle"] for r in gp.ROUNDS]
        i3 = [agg[(3, cond, r)][0]["idle"] for r in gp.ROUNDS]
        d, s, v = power_judge(i0, i3)
        out.append(f"- {cond}: (0)-(3) = {d[0]:+.2f}・{d[1]:+.2f}（r1・r2）、S = {s:.2f} → **{v}**")
    out.append("- 100 ms 集計のため cb ごとの空きは直接とらえられない。")
    return "\n".join(out) + "\n"


def main(argv):
    if len(argv) != 3 or argv[1] not in ("steps", "power"):
        print("usage: summarize_candidates_c3_5012.py steps|power <root>", file=sys.stderr)
        return 2
    try:
        sys.stdout.write((steps if argv[1] == "steps" else power)(argv[2]))
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as e:
        print(f"中断: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
