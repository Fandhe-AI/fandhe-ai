#!/usr/bin/env python3
"""イシュー #4990: cmdbuf_fixed_cost の記録（jsonl と Metal System Trace の XML）を検査・集計する。

- extract <run_dir>... : XML 3 表から cb.tsv.gz を書く。GPU 区間・完了通知の行がない cb も空欄で残す。
- check <dir>          : 期待 cb 数・条件の区切り・status・時刻順序を検査する（失敗で非 0）。
- summary <dir>        : 条件 x 指標の「round 中央値の中央値 (min-max)」を出す。
- compare <dir>        : 1 cb あたりの固定費 x C3 の cb 数 を docs/perf/train-c3-step-breakdown.md §23.1 と並べる。
- <dir> は plain/R<n>/cbs.jsonl.gz と trace/R<n>/{cb.tsv.gz,cbs.jsonl.gz} を持つ。標準ライブラリのみ。
- 手順・判定規則は PROCEDURE.txt を正とする（条件表・巡回順は Rust 側 `core` と同一）。
"""
import glob
import gzip
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize_gpu_trace_c3_4972 import num, read_xml_table  # noqa: E402

GAPS_US = [0, 250, 1000, 5000, 20000]
BURST_KS = [16, 22]
SYNC_COUNT = 200
BURST_BATCHES = 30
WARMUP_COUNT = 50
SEPARATOR_NS = 150_000_000  # 条件間は 200 ms 空ける。sync の最大間隔 20 ms より十分大きい境界に使う。
STATUS_COMPLETED = 4

# §23.1（docs/perf/train-c3-step-breakdown.md）: C3 1 step の GPU 空き時間 (ms) と cb 数。
SEC231 = {
    "add": {"n": 16, "commit_to_gpu": 3.04, "gpu_to_done": 2.39},
    "fill": {"n": 22, "commit_to_gpu": 4.41, "gpu_to_done": 3.00},
}
MATCH_LO, MATCH_HI = 0.8, 1.25


def conds():
    v = []
    for kind in ("empty", "small"):
        for g in GAPS_US:
            v.append((f"sync-{kind}-g{g}", "sync", kind, SYNC_COUNT, 1))
    for kind in ("empty", "small"):
        for k in BURST_KS:
            v.append((f"burst-{kind}-k{k}", "burst", kind, k * BURST_BATCHES, k))
    return v


def rotated(cs, rnd):
    s = (max(rnd, 1) - 1) % len(cs)
    return cs[s:] + cs[:s]


def expected_segments(rnd):
    """warmup の後に、巡回順の条件が並ぶ。(名前, cb 数) の列。"""
    return [("warmup", WARMUP_COUNT)] + [(c[0], c[3]) for c in rotated(conds(), rnd)]


def extract(run):
    sub = read_xml_table(os.path.join(run, "metal-application-command-buffer-submissions.xml.gz"))
    gpu = read_xml_table(os.path.join(run, "metal-gpu-intervals.xml.gz"))
    comp = read_xml_table(os.path.join(run, "metal-command-buffer-completed.xml.gz"))
    g = {r["cmdbuffer-id"].text: r for r in gpu}
    c = {r["cmdbuffer-id"].text: r for r in comp}
    out = []
    for r in sub:
        cid = r["cmdbuffer-id"].text
        gr, cr = g.get(cid), c.get(cid)
        out.append((num(r["start"]), num(r["duration"]),
                    num(gr["start"]) if gr else None, num(gr["duration"]) if gr else None,
                    num(cr["timestamp"]) if cr else None))
    out.sort(key=lambda x: x[0])
    with gzip.open(os.path.join(run, "cb.tsv.gz"), "wt") as f:
        f.write("sub_start_ns\tsub_dur_ns\tgpu_start_ns\tgpu_dur_ns\tcompleted_ns\n")
        for row in out:
            f.write("\t".join("" if x is None else str(x) for x in row) + "\n")
    return len(out)


def read_cb_tsv(path):
    with gzip.open(path, "rt") as f:
        lines = f.read().splitlines()[1:]
    return [tuple(int(x) if x else None for x in l.split("\t")) for l in lines if l]


def split_segments(cbs, gap_ns=SEPARATOR_NS):
    """sub_start の間隔が gap_ns 以上の箇所で分割する。"""
    segs, cur = [], []
    for i, cb in enumerate(cbs):
        if cur and cb[0] - cbs[i - 1][0] >= gap_ns:
            segs.append(cur)
            cur = []
        cur.append(cb)
    if cur:
        segs.append(cur)
    return segs


def segment_by_expected(cbs, rnd):
    """期待する条件の区切りと一致しなければ ValueError。{条件名: cb 列} を返す。"""
    exp = expected_segments(rnd)
    if len(cbs) != sum(n for _, n in exp):
        raise ValueError(f"cb 数が期待と不一致: {len(cbs)} != {sum(n for _, n in exp)}")
    segs = split_segments(cbs)
    if [len(s) for s in segs] != [n for _, n in exp]:
        raise ValueError(f"条件の区切りが期待と不一致: {[len(s) for s in segs]}")
    return {name: s for (name, _), s in zip(exp, segs)}


def read_jsonl(path):
    rows = []
    with gzip.open(path, "rt") as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                r = json.loads(line)
                if "meta" not in r:
                    rows.append(r)
    return rows


def host_by_cond(rows):
    d = {}
    for r in rows:
        if not r["warmup"]:
            d.setdefault(r["cond"], []).append(r)
    return d


def check_host_layout(rows, rnd):
    """行の並びが expected_segments(rnd) と一致するか（条件順・件数・round・idx）。"""
    bad = []
    pos = 0
    for name, n in expected_segments(rnd):
        seg = rows[pos:pos + n]
        pos += n
        if len(seg) != n:
            bad.append(f"layout {name}: 行数 {len(seg)} != {n}")
            continue
        for i, r in enumerate(seg):
            if r["cond"] != name or r["round"] != rnd or r["idx"] != i:
                bad.append(f"layout {name}#{i}: cond={r['cond']} round={r['round']} idx={r['idx']}")
                break
    if pos != len(rows):
        bad.append(f"layout: 余剰行 {len(rows) - pos}")
    return bad


def check_host_rows(rows):
    """status と時刻順序の検査。違反の文字列一覧を返す。"""
    bad = []
    for r in rows:
        if r["status"] != STATUS_COMPLETED:
            bad.append(f"status={r['status']} {r['cond']}#{r['idx']}")
    for name, rs in host_by_cond(rows).items():
        if rs[0]["kind"] != "small":
            continue
        if rs[0]["mode"] == "sync":
            for r in rs:
                ok = (r["gpu_start"] > 0 and r["host_pre_commit"] <= r["gpu_start"] <= r["gpu_end"]
                      <= r["host_post_wait"])
                if not ok:
                    bad.append(f"order {name}#{r['idx']}")
        else:
            k = rs[0]["k"]
            for b in range(len(rs) // k):
                batch = rs[b * k:(b + 1) * k]
                post = batch[-1]["host_post_wait"]
                for x in batch:
                    ok = (x["gpu_start"] > 0 and x["host_pre_commit"] <= x["gpu_start"] <= x["gpu_end"]
                          <= post)
                    if not ok:
                        bad.append(f"burst order {name} batch {b} #{x['idx']}")
    return bad


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def trace_metrics(cond, cbs):
    """条件 1 つの cb 列 -> {指標: [値 (ms)]}。GPU 側が欠ける cb は commit_to_gpu・gpu_to_done に入れない。"""
    _, mode, _, _, k = cond
    m = {"commit_to_gpu": [], "gpu_to_done": [], "round_trip": []}
    for s, d, gs, gd, done in cbs:
        if gs is not None:
            m["commit_to_gpu"].append((gs - (s + d)) / 1e6)
        if gs is not None and gd is not None and done is not None:
            m["gpu_to_done"].append((done - (gs + gd)) / 1e6)
        if mode == "sync" and done is not None:
            m["round_trip"].append((done - s) / 1e6)
    if mode == "burst":
        for b in range(len(cbs) // k):
            batch = cbs[b * k:(b + 1) * k]
            if batch[-1][4] is not None:
                m["round_trip"].append((batch[-1][4] - batch[0][0]) / 1e6 / k)
    return m


def host_metrics(cond, rows):
    _, mode, _, _, k = cond
    m = {"commit_to_gpu": [], "gpu_to_done": [], "round_trip": []}
    for r in rows:
        if r["gpu_start"] > 0:
            m["commit_to_gpu"].append((r["gpu_start"] - r["host_post_commit"]) * 1e3)
        if mode == "sync":
            if r["gpu_end"] > 0:
                m["gpu_to_done"].append((r["host_post_wait"] - r["gpu_end"]) * 1e3)
            m["round_trip"].append((r["host_post_wait"] - r["host_pre_commit"]) * 1e3)
    if mode == "burst":
        for b in range(len(rows) // k):
            batch = rows[b * k:(b + 1) * k]
            m["round_trip"].append((batch[-1]["host_post_wait"] - batch[0]["host_pre_commit"]) * 1e3 / k)
    return m


def round_dirs(base):
    out = []
    for p in sorted(glob.glob(os.path.join(base, "R*"))):
        try:
            out.append((int(os.path.basename(p)[1:]), p))
        except ValueError:
            pass
    return out


def probe_empty_gpu_available(root):
    """事前 probe（空 cb）で GPU 側の行が出たか。trace の gpu-intervals 行と host の GPUStartTime > 0 が
    全 cb でそろうときだけ True。probe がない・欠けるときは False（n/a 側へ倒す）。"""
    run = os.path.join(root, "probe", "empty")
    tsv, js = os.path.join(run, "cb.tsv.gz"), os.path.join(run, "cbs.jsonl.gz")
    if not (os.path.exists(tsv) and os.path.exists(js)):
        return False
    cbs, rows = read_cb_tsv(tsv), read_jsonl(js)
    if not cbs or not rows:
        return False
    return all(c[2] is not None and c[3] is not None for c in cbs) and all(r["gpu_start"] > 0 for r in rows)


def blank_empty_gpu(cond, m, available):
    """probe で GPU 側が出なかった empty は commit_to_gpu・gpu_to_done を n/a（空）にする。"""
    if cond[2] == "empty" and not available:
        m["commit_to_gpu"], m["gpu_to_done"] = [], []
    return m


def collect(root):
    """{source: {cond: {metric: [round ごとの中央値]}}}。source は trace / host-plain / host-traced。"""
    avail = probe_empty_gpu_available(root)
    res = {"trace": {}, "host-plain": {}, "host-traced": {}}
    cs = {c[0]: c for c in conds()}
    for rnd, p in round_dirs(os.path.join(root, "trace")):
        seg = segment_by_expected(read_cb_tsv(os.path.join(p, "cb.tsv.gz")), rnd)
        for name, cbs in seg.items():
            if name == "warmup":
                continue
            for mt, xs in blank_empty_gpu(cs[name], trace_metrics(cs[name], cbs), avail).items():
                res["trace"].setdefault(name, {}).setdefault(mt, []).append(med(xs))
        hb = host_by_cond(read_jsonl(os.path.join(p, "cbs.jsonl.gz")))
        for name, rs in hb.items():
            for mt, xs in blank_empty_gpu(cs[name], host_metrics(cs[name], rs), avail).items():
                res["host-traced"].setdefault(name, {}).setdefault(mt, []).append(med(xs))
    for rnd, p in round_dirs(os.path.join(root, "plain")):
        hb = host_by_cond(read_jsonl(os.path.join(p, "cbs.jsonl.gz")))
        for name, rs in hb.items():
            for mt, xs in blank_empty_gpu(cs[name], host_metrics(cs[name], rs), avail).items():
                res["host-plain"].setdefault(name, {}).setdefault(mt, []).append(med(xs))
    return res


def agg(vals):
    """round 中央値の列 -> (中央値, min, max, n)。全て None なら None。"""
    v = [x for x in vals if x is not None]
    if not v:
        return None
    return (statistics.median(v), min(v), max(v), len(v))


def fmt(a):
    return "n/a" if a is None else f"{a[0]:.3f} ({a[1]:.3f}-{a[2]:.3f}) n={a[3]}"


PROBE_COUNT = 20  # --probe-empty が流す空 cb の数（Rust 側と同一）


def check_trace_rows(cbs, rnd):
    """trace の cb 列の検査。0 行・完了通知の欠落・small の GPU 区間の欠落を違反として返す。"""
    if not cbs:
        return ["export が 0 行"]
    bad = []
    miss = sum(1 for c in cbs if c[4] is None)
    if miss:
        bad.append(f"完了通知の行が submissions より {miss} 行少ない")
    try:
        seg = segment_by_expected(cbs, rnd)
    except ValueError as e:
        return bad + [str(e)]
    for name, rows in seg.items():
        if ("small" in name or name == "warmup") and any(c[2] is None or c[3] is None for c in rows):
            bad.append(f"{name}: GPU 区間の行が欠落")
    return bad


def check_probe(root):
    """probe/ の検査: probe/ が空でなく、各 run が cb.tsv.gz（submissions・completed が PROBE_COUNT 行）と
    cbs.jsonl.gz（PROBE_COUNT 行・status 完了）を持つ。欠落は違反（fail-closed）。"""
    bad = []
    runs = sorted(p for p in glob.glob(os.path.join(root, "probe", "*")) if os.path.isdir(p))
    if not runs:
        return ["probe/ が空または存在しない"]
    for run in runs:
        nm = os.path.basename(run)
        tsv = os.path.join(run, "cb.tsv.gz")
        if os.path.exists(tsv):
            cbs = read_cb_tsv(tsv)
            done = sum(1 for c in cbs if c[4] is not None)
            if len(cbs) != PROBE_COUNT or done != PROBE_COUNT:
                bad.append(f"probe {nm}: submissions {len(cbs)} / completed {done} != {PROBE_COUNT}")
        else:
            bad.append(f"probe {nm}: cb.tsv.gz がない")
        js = os.path.join(run, "cbs.jsonl.gz")
        if os.path.exists(js):
            rows = read_jsonl(js)
            if len(rows) != PROBE_COUNT:
                bad.append(f"probe {nm}: jsonl 行数 {len(rows)} != {PROBE_COUNT}")
            bad += [f"probe {nm}: status={r['status']}" for r in rows if r["status"] != STATUS_COMPLETED]
        else:
            bad.append(f"probe {nm}: cbs.jsonl.gz がない")
    return bad


ROUNDS = 5


def check_layout(root):
    """plain・trace の R1..R5 と必須ファイルの存在を検査する（入力先の誤り・round 欠落を fail-closed にする）。"""
    bad = []
    for src, files in (("plain", ("cbs.jsonl.gz",)), ("trace", ("cb.tsv.gz", "cbs.jsonl.gz"))):
        for r in range(1, ROUNDS + 1):
            d = os.path.join(root, src, f"R{r}")
            if not os.path.isdir(d):
                bad.append(f"{src}/R{r} がない")
                continue
            bad += [f"{src}/R{r}/{f} がない" for f in files if not os.path.exists(os.path.join(d, f))]
    return bad


def cmd_check(root):
    problems = check_layout(root)
    if not problems:
        for rnd, p in round_dirs(os.path.join(root, "trace")):
            problems += [f"trace R{rnd}: {b}" for b in check_trace_rows(read_cb_tsv(os.path.join(p, "cb.tsv.gz")), rnd)]
        for src in ("trace", "plain"):
            for rnd, p in round_dirs(os.path.join(root, src)):
                rows = read_jsonl(os.path.join(p, "cbs.jsonl.gz"))
                total = sum(n for _, n in expected_segments(rnd))
                if len(rows) != total:
                    problems.append(f"{src} R{rnd}: jsonl 行数 {len(rows)} != {total}")
                problems += [f"{src} R{rnd}: {b}" for b in check_host_layout(rows, rnd)]
                problems += [f"{src} R{rnd}: {b}" for b in check_host_rows(rows)]
    problems += check_probe(root)
    for x in problems:
        print("NG", x, file=sys.stderr)
    print("check:", "FAIL" if problems else "OK")
    return 1 if problems else 0


def cmd_summary(root):
    res = collect(root)
    print("# 単位 ms。round 中央値の中央値 (min-max of round medians)")
    for src, d in res.items():
        print(f"\n## {src}")
        for c in conds():
            m = d.get(c[0])
            if not m:
                continue
            print(f"{c[0]:22s} " + "  ".join(f"{k}={fmt(agg(v))}" for k, v in m.items()))
    return 0


def ratio_verdict(r):
    return "一致" if MATCH_LO <= r <= MATCH_HI else "不一致"


def cmd_compare(root):
    res = collect(root)
    print("# 1 cb あたり固定費 x C3 の cb 数 と §23.1 の比較。比 0.8-1.25 を一致とする。事実のみ（原因は #4991）。")
    for src in ("trace", "host-plain"):
        for kind in ("small", "empty"):
            for g in GAPS_US:
                name = f"sync-{kind}-g{g}"
                m = res[src].get(name)
                if not m:
                    continue
                for label, key in (("commit_to_gpu", "commit_to_gpu"), ("gpu_to_done", "gpu_to_done")):
                    a = agg(m.get(key, []))
                    if a is None:
                        print(f"{src} {name} {label}: n/a")
                        continue
                    for lay, s in SEC231.items():
                        prod = a[0] * s["n"]
                        r = prod / s[key]
                        print(f"{src} {name} {label}: {a[0]:.3f} ms x {s['n']} = {prod:.2f} ms "
                              f"vs §23.1 {lay} {s[key]:.2f} ms  比 {r:.2f} {ratio_verdict(r)}")
    return 0


def main(argv):
    if len(argv) >= 3 and argv[1] == "extract":
        for r in argv[2:]:
            print(r, extract(r))
        return 0
    if len(argv) == 3 and argv[1] in ("check", "summary", "compare"):
        return {"check": cmd_check, "summary": cmd_summary, "compare": cmd_compare}[argv[1]](argv[2])
    print("usage: extract <run>... | check <dir> | summary <dir> | compare <dir>", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
