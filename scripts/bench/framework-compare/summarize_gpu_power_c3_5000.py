#!/usr/bin/env python3
"""イシュー #5000: powermetrics（--samplers gpu_power -i 100 -n 600）の記録を条件ごとに集計し、候補 (1) を判定する。

- summary <outdir> : <outdir>/r*/<label>/ の各記録を検査・集計し、条件ごとの表と判定を出す（検査の失敗で非 0）。
- 入力は run_gpu_power_c3_5000.sh が書く powermetrics.txt.gz・timing.txt・example.jsonl／hold.jsonl。
- パースは fail-closed（未知の行・欠けた項目・周波数の並びの不一致・サンプル数 != 600 は ValueError）。
- 手順・判定規則は docs/perf/logs/train-c3-breakdown-4701/gpu-power-5000/PROCEDURE.txt を正とする。標準ライブラリのみ。
"""
import glob
import gzip
import json
import os
import re
import sys

N_SAMPLES = 600
SKIP = 50  # 主の集計で除く先頭サンプル数（約 5 秒。負荷の起動と warmup）。
SIZE_LIMIT = 64 * 1024 * 1024
CONDS = ["idle", "c3-add", "c3-fill", "burst-small-k16", "sync-small-g1000", "sync-small-g5000"]

HEADER_RE = re.compile(r"^(Machine model|OS version|Boot arguments|Boot time):.*$")
SAMPLE_RE = re.compile(r"^\*\*\* Sampled system activity \(.*\) \(([0-9.]+)ms elapsed\) \*\*\*$")
# 値は "96%"・"97.36%"・".85%"（先頭の 0 なし）の形で出る。
PCT = r"([0-9]*\.?[0-9]+)%"
LINE_RES = {
    "active_freq": re.compile(r"^GPU HW active frequency: ([0-9]+) MHz$"),
    "active": re.compile(r"^GPU HW active residency: +" + PCT + r" \((.*)\)$"),
    "sw_req": re.compile(r"^GPU SW requested state: \((.*)\)$"),
    "sw_state": re.compile(r"^GPU SW state: \((.*)\)$"),
    "idle": re.compile(r"^GPU idle residency: +" + PCT + r"$"),
    "power": re.compile(r"^GPU Power: ([0-9]+) mW$"),
}
FREQ_ITEM = re.compile(r"([0-9]+) MHz: +" + PCT)
STATE_ITEM = re.compile(r"([A-Z_]+[0-9]+) : +" + PCT)


def _items(body, item_re, conv):
    """`(k: v% k: v% ...)` の中身を [(k, v)] にする。全体を item で覆えなければ ValueError。"""
    items = [(conv(m.group(1)), float(m.group(2))) for m in item_re.finditer(body)]
    if not items or item_re.sub("", body).strip():
        raise ValueError(f"項目の形が不正: {body!r}")
    return items


def parse(text):
    """powermetrics の gpu_power 出力を [サンプル dict] にする。"""
    samples, cur = [], None
    for ln, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line == "**** GPU usage ****":
            continue
        m = SAMPLE_RE.match(line)
        if m:
            samples.append(_close(cur, ln))
            cur = {"elapsed_ms": float(m.group(1))}
            continue
        if cur is None:
            if HEADER_RE.match(line):
                continue
            raise ValueError(f"{ln} 行: サンプルの前に未知の行: {line!r}")
        for key, rx in LINE_RES.items():
            m = rx.match(line)
            if not m:
                continue
            if key in cur:
                raise ValueError(f"{ln} 行: {key} が重複")
            if key == "active":
                cur["active"] = float(m.group(1))
                cur["freqs"] = _items(m.group(2), FREQ_ITEM, int)
            elif key in ("sw_req", "sw_state"):
                cur[key] = _items(m.group(1), STATE_ITEM, str)
            else:
                cur[key] = float(m.group(1))
            break
        else:
            raise ValueError(f"{ln} 行: 未知の行: {line!r}")
    samples.append(_close(cur, len(text.splitlines())))
    samples = [s for s in samples if s is not None]
    # 集計は先頭サンプルの位置で各サンプルの値を引くため、並びが全サンプルで同じことを確かめる。
    for field in ("freqs", "sw_req", "sw_state"):
        keys = [k for k, _ in samples[0][field]] if samples else []
        for i, smp in enumerate(samples):
            if [k for k, _ in smp[field]] != keys:
                raise ValueError(f"サンプル {i}: {field} の並びが先頭と違う")
    return samples


def _close(cur, ln):
    if cur is None:
        return None
    missing = [k for k in ("active_freq", "active", "sw_req", "sw_state", "idle", "power") if k not in cur]
    if missing:
        raise ValueError(f"{ln} 行の手前のサンプルに項目がない: {missing}")
    return cur


def aggregate(samples):
    """サンプルの経過時間で重みを付けた平均（% は壁時計に対する %）。"""
    if not samples:
        raise ValueError("サンプルがない")
    w = [s["elapsed_ms"] for s in samples]
    tw = sum(w)
    if tw <= 0:
        raise ValueError("サンプルの経過時間の合計が 0")

    def wmean(f):
        return sum(f(s) * x for s, x in zip(samples, w)) / tw

    freqs = [f for f, _ in samples[0]["freqs"]]
    per = [wmean(lambda s, i=i: s["freqs"][i][1]) for i in range(len(freqs))]
    act_sum = sum(per)
    share = [p / act_sum * 100 if act_sum > 0 else 0.0 for p in per]
    mean_f = sum(f * p for f, p in zip(freqs, per)) / act_sum if act_sum > 0 else None
    states = [k for k, _ in samples[0]["sw_req"]]
    req = [wmean(lambda s, i=i: s["sw_req"][i][1]) for i in range(len(states))]
    req_sum = sum(req)
    return {
        "n": len(samples),
        "seconds": tw / 1000,
        "idle": wmean(lambda s: s["idle"]),
        "active": wmean(lambda s: s["active"]),
        "freq_sum": act_sum,
        "freqs": freqs,
        "freq_res": per,
        "freq_share": share,
        "mean_freq": mean_f,
        "low_share": share[freqs.index(min(freqs))] if act_sum > 0 else None,
        "power": wmean(lambda s: s["power"]),
        "states": states,
        "req_share": [r / req_sum * 100 if req_sum > 0 else 0.0 for r in req],
        "busy_samples": sum(1 for s in samples if s["active"] > 0),
        "mismatch": sum(1 for s in samples if abs(sum(p for _, p in s["freqs"]) - s["active"]) > 1.0),
    }


def read_text(path):
    try:
        with gzip.open(path, "rt") as f:
            data = f.read(SIZE_LIMIT + 1)
    except EOFError as e:  # 途中で切れた gzip
        raise ValueError(f"{path}: gzip が途中で切れている") from e
    if len(data) > SIZE_LIMIT:
        raise ValueError(f"{path}: サイズ上限超え")
    return data


def read_timing(path):
    kv = {}
    with open(path) as f:
        for line in f:
            for tok in line.split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k] = v
    return kv


def read_jsonl(path):
    """jsonl を読む。各行が JSON オブジェクトでなければ ValueError。"""
    with open(path) as f:
        rows = [json.loads(x) for x in f if x.strip()]
    if not all(isinstance(r, dict) for r in rows):
        raise ValueError(f"{path}: オブジェクトでない行がある")
    return rows


def load_info(run_dir, cond):
    """負荷側の要約と hard 条件。問題があれば (info, [理由])。"""
    bad, info = [], {}
    if cond.startswith("c3-"):
        rows = read_jsonl(os.path.join(run_dir, "example.jsonl"))
        step = [r for r in rows if r.get("kind") == "step"]
        if len(step) != 1:
            return info, ["example.jsonl の step 行が 1 行でない"]
        r = step[0]
        info = {"step_us_median": r["step_us_median"], "steps": r["steps"]}
        want = {"device": "metal", "layer": "0", "mask_mode": cond[len("c3-"):]}
        got = {k: r.get(k) for k in want}
        if got != want:
            bad.append(f"example.jsonl の条件が記録の条件と違う: {got}")
        if not (r.get("all_finite") and r.get("pad_row_zero")):
            bad.append("all_finite／pad_row_zero が成り立たない")
    elif cond != "idle":
        rows = read_jsonl(os.path.join(run_dir, "hold.jsonl"))
        h = [r for r in rows if r.get("hold")]
        if len(h) != 1 or h[0]["cond"] != cond:
            return info, ["hold.jsonl の要約行が 1 行でない、または条件名が違う"]
        info = {k: h[0][k] for k in ("n_cb", "host_commit_to_gpu_median", "host_round_trip_per_cb_median")}
    return info, bad


def check_run(run_dir):
    """1 記録を検査して (cond, samples, info) を返す。不備は ValueError。"""
    t = read_timing(os.path.join(run_dir, "timing.txt"))
    cond = t.get("cond")
    if cond not in CONDS:
        raise ValueError(f"{run_dir}: 条件名が不正: {cond}")
    if t.get("pm_rc") != "0":
        raise ValueError(f"{run_dir}: powermetrics が失敗")
    if cond != "idle" and (t.get("load_rc") != "0" or t.get("load_alive_at_pm_end") != "1"):
        raise ValueError(f"{run_dir}: 負荷が失敗、または powermetrics より先に終わった")
    samples = parse(read_text(os.path.join(run_dir, "powermetrics.txt.gz")))
    if len(samples) != N_SAMPLES:
        raise ValueError(f"{run_dir}: サンプル数 {len(samples)} != {N_SAMPLES}")
    info, bad = load_info(run_dir, cond)
    if bad:
        raise ValueError(f"{run_dir}: " + "・".join(bad))
    return cond, samples, info


ROUNDS = ("r1", "r2")


def judge(runs):
    """PROCEDURE の判定規則。runs: {cond: {round: [aggregate]}}。戻り値 (判定, 理由の行)。
    - 前提: g1000・g5000 がそれぞれ r1・r2 に 1 記録ずつ（ほかの round・重複があれば判定不能）"""
    a, b = [], []
    for cond, dst in (("sync-small-g1000", a), ("sync-small-g5000", b)):
        by = runs.get(cond, {})
        if sorted(by) != list(ROUNDS) or any(len(by[r]) != 1 for r in ROUNDS):
            return "判定不能", [f"{cond} が r1・r2 に 1 記録ずつ揃っていない"]
        dst.extend(by[r][0] for r in ROUNDS)
    lines, ok_any = [], False
    for key, sign, name in (("mean_freq", -1, "active 平均周波数"), ("low_share", +1, "最低周波数の割合")):
        va, vb = [r[key] for r in a], [r[key] for r in b]
        if None in va or None in vb:
            lines.append(f"{name}: active 時間がない round があり比べられない")
            continue
        s = max(abs(va[0] - va[1]), abs(vb[0] - vb[1]))
        d = [vb[i] - va[i] for i in range(2)]
        ok = all(sign * x > s for x in d)
        ok_any = ok_any or ok
        lines.append(f"{name}: g5000-g1000 = {d[0]:+.2f}・{d[1]:+.2f}（r1・r2）、S = {s:.2f} → "
                     f"{'候補 (1) と同じ向きで S を超える' if ok else '条件を満たさない'}")
    return ("支持（間接）" if ok_any else "判定不能"), lines


def fmt_agg(a):
    mf = "n/a" if a["mean_freq"] is None else f"{a['mean_freq']:.0f}"
    lo = "n/a" if a["low_share"] is None else f"{a['low_share']:.1f}"
    return (f"idle={a['idle']:.2f}% active={a['active']:.2f}% freq_sum={a['freq_sum']:.2f}% "
            f"mean_freq={mf}MHz low_share={lo}% power={a['power']:.1f}mW "
            f"busy_samples={a['busy_samples']}/{a['n']} mismatch={a['mismatch']} sec={a['seconds']:.2f}")


def summary(outdir):
    runs_main, by_round, out = {}, {}, []
    out.append("# 単位: % は壁時計に対する時間加重平均、mean_freq は active 時間で重み付けた平均周波数、"
               "low_share は active 時間に占める最低周波数の割合、power は時間加重平均（mW）。")
    out.append(f"# 主の集計は先頭 {SKIP} サンプルを除く {N_SAMPLES - SKIP} サンプル（main）。all は全 {N_SAMPLES}。")
    rows = []
    for d in sorted(glob.glob(os.path.join(outdir, "r*", "*", ""))):
        rd = d.rstrip("/")
        cond, samples, info = check_run(rd)
        rnd = os.path.basename(os.path.dirname(rd))
        m, a = aggregate(samples[SKIP:]), aggregate(samples)
        rows.append((rnd, os.path.basename(rd), cond, m, a, info))
        runs_main.setdefault(cond, []).append(m)
        by_round.setdefault(cond, {}).setdefault(rnd, []).append(m)
    if not rows:
        raise ValueError("記録がない")
    out.append("")
    out.append("## 記録ごと（round/label cond）")
    for rnd, label, cond, m, a, info in rows:
        out.append(f"{rnd}/{label} {cond}")
        out.append(f"  main: {fmt_agg(m)}")
        out.append(f"  all : {fmt_agg(a)}")
        if info:
            out.append("  load: " + " ".join(f"{k}={v}" for k, v in info.items()))
        if m["freq_sum"] > 0:
            out.append("  active の周波数別の割合 (main): " + " ".join(
                f"{f}:{s:.1f}%" for f, s in zip(m["freqs"], m["freq_share"]) if s >= 0.05))
            out.append("  SW requested state の割合 (main): " + " ".join(
                f"{k}:{s:.1f}%" for k, s in zip(m["states"], m["req_share"]) if s >= 0.05))
    out.append("")
    out.append("## 条件ごと（main。記録順に並べ、S は記録間の最大 - 最小）")
    for cond in CONDS:
        rs = runs_main.get(cond, [])
        if not rs:
            out.append(f"{cond}: 記録なし")
            continue
        parts = []
        for key, f in (("idle", "{:.2f}"), ("active", "{:.2f}"), ("mean_freq", "{:.0f}"),
                       ("low_share", "{:.1f}"), ("power", "{:.1f}")):
            vals = [r[key] for r in rs]
            s = "" if len(vals) < 2 or None in vals else f" S={max(vals) - min(vals):{f[2:-1]}}"
            parts.append(f"{key}=" + "/".join("n/a" if v is None else f.format(v) for v in vals) + s)
        out.append(f"{cond}: " + " ".join(parts))
    verdict, lines = judge(by_round)
    out.append("")
    out.append(f"## 候補 (1) の判定: {verdict}")
    out.extend("- " + x for x in lines)
    out.append("- 100 ms 集計のため、cb ごとの 0.3 ms の跳ねは直接とらえられない（状態の分布からの間接的な証拠）。")
    return "\n".join(out) + "\n"


def main(argv):
    if len(argv) != 3 or argv[1] != "summary":
        print("usage: summarize_gpu_power_c3_5000.py summary <outdir>", file=sys.stderr)
        return 2
    try:
        sys.stdout.write(summary(argv[2]))
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as e:
        print(f"中断: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
