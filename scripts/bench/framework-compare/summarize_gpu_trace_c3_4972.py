#!/usr/bin/env python3
"""イシュー #4972: Metal System Trace の表（xctrace export の XML）から C3 学習 1 step の GPU 内訳を集計する。

- extract <run_dir>... : *.xml.gz から cb.tsv.gz（コマンドバッファ別）と main_state.tsv.gz（Thread Activity 時のみ）
  を書く。XML は DOCTYPE・ENTITY・巨大入力を拒否する。
- summary <warmup> <run_dir>... / agg <warmup> name=dir,dir... : run 別・run 間中央値の表を出す。
- 標準ライブラリのみ。時刻は trace 先頭からの ns。
- step の区切り: GPU 時間が TINY_NS 未満のコマンドバッファが TINY_RUN 個以上続く区間の直後を次 step の先頭とする。
  trace がデータを落とした step（cb 数が最頻値でない・周期が中央値の 1.5 倍超）は除き、intact が min_intact 未満なら失敗する。
- 分解の前提: 次の commit は常に直前の完了通知より後（ホストが cb ごとに同期）。周期 = ホスト処理 + commit + 完了待ち。
"""
import gzip
import json
import os
import statistics
import sys
import xml.etree.ElementTree as ET

MAX_XML_BYTES = 256 * 1024 * 1024
TINY_NS = 30_000
TINY_RUN = 3
SYNC_SLACK_NS = 0


def read_xml_table(path):
    """gz の XML を (mnemonic 一覧, 行ごとの要素列) として返す。ref は参照先へ解決する。"""
    with gzip.open(path, "rb") as f:
        data = f.read(MAX_XML_BYTES + 1)
    if len(data) > MAX_XML_BYTES:
        raise ValueError("xml too large: " + path)
    head = data[:65536].lower()
    if b"<!doctype" in head or b"<!entity" in data.lower():
        raise ValueError("DOCTYPE/ENTITY is not allowed: " + path)
    root = ET.fromstring(data)
    ids = {e.attrib["id"]: e for e in root.iter() if "id" in e.attrib}
    schema = root.find(".//schema")
    if schema is None:
        raise ValueError("no schema: " + path)
    mn = [m.text for m in schema.iter("mnemonic")]
    rows = []
    for r in root.iter("row"):
        cells = []
        for c in r:
            if "ref" in c.attrib:
                c = ids[c.attrib["ref"]]
            cells.append(c)
        if len(cells) != len(mn):
            raise ValueError("column count mismatch: " + path)
        rows.append({m: c for m, c in zip(mn, cells)})
    return rows


def num(el):
    return int(el.text) if el is not None and el.text and el.tag != "sentinel" else None


def extract(run):
    sub = read_xml_table(os.path.join(run, "metal-application-command-buffer-submissions.xml.gz"))
    gpu = read_xml_table(os.path.join(run, "metal-gpu-intervals.xml.gz"))
    comp = read_xml_table(os.path.join(run, "metal-command-buffer-completed.xml.gz"))
    g = {r["cmdbuffer-id"].text: r for r in gpu}
    c = {r["cmdbuffer-id"].text: r for r in comp}
    out = []
    for r in sub:
        cid = r["cmdbuffer-id"].text
        if cid not in g or cid not in c:
            continue
        out.append((num(r["start"]), num(r["duration"]), num(g[cid]["start"]), num(g[cid]["duration"]),
                    num(g[cid]["start-latency"]), num(c[cid]["timestamp"])))
    out.sort()
    with gzip.open(os.path.join(run, "cb.tsv.gz"), "wt") as f:
        f.write("sub_start_ns\tsub_dur_ns\tgpu_start_ns\tgpu_dur_ns\tstart_latency_ns\tcompleted_ns\n")
        for row in out:
            f.write("\t".join(str(x) for x in row) + "\n")
    tp = os.path.join(run, "thread-state.xml.gz")
    if not os.path.exists(tp):
        with gzip.open(os.path.join(run, "main_state.tsv.gz"), "wt") as f:
            f.write("start_ns\tdur_ns\tstate\n")
        return len(out), 0
    ts = read_xml_table(tp)
    main = [(num(r["start"]), num(r["duration"]), r["state"].text)
            for r in ts if (r["thread"].attrib.get("fmt") or "").startswith("Main Thread")]
    main.sort()
    with gzip.open(os.path.join(run, "main_state.tsv.gz"), "wt") as f:
        f.write("start_ns\tdur_ns\tstate\n")
        for row in main:
            f.write("\t".join(str(x) for x in row) + "\n")
    return len(out), len(main)


def read_tsv(path, conv):
    with gzip.open(path, "rt") as f:
        lines = f.read().splitlines()[1:]
    return [conv(l.split("\t")) for l in lines if l]


def load_run(run):
    cbs = read_tsv(os.path.join(run, "cb.tsv.gz"), lambda p: tuple(int(x) for x in p))
    mp = os.path.join(run, "main_state.tsv.gz")
    main = read_tsv(mp, lambda p: (int(p[0]), int(p[1]), p[2])) if os.path.exists(mp) else []
    meta = {}
    jp = os.path.join(run, "example.jsonl")
    if os.path.exists(jp):
        with open(jp) as f:
            for line in f:
                line = line.strip()
                if line.startswith("{"):
                    rec = json.loads(line)
                    # 層 d は backward_breakdown の行も出すため、step の行だけを採る。
                    if rec.get("kind") == "step":
                        meta = rec
    return cbs, main, meta


def segment_steps(cbs):
    """タイニー列の直後を step 先頭とする。戻り値は [(開始 idx, 終了 idx（含まない）)]。最後の未完 step は含めない。"""
    n = len(cbs)
    ends = []
    i = 0
    while i < n:
        if cbs[i][3] < TINY_NS:
            j = i
            while j < n and cbs[j][3] < TINY_NS:
                j += 1
            if j - i >= TINY_RUN:
                ends.append(j)
            i = j
        else:
            i += 1
    steps = []
    prev = 0
    for e in ends:
        steps.append((prev, e))
        prev = e
    return steps, prev


def overlap(intervals, a, b):
    """区間列（(s, e)）と [a, b) の重なりの合計。"""
    t = 0
    for s, e in intervals:
        lo, hi = max(s, a), min(e, b)
        if hi > lo:
            t += hi - lo
    return t


def merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def subtract(a, b):
    """a の各区間から b（マージ済み）を引いた区間列。"""
    out = []
    for s, e in a:
        cur = s
        for bs, be in b:
            if be <= cur or bs >= e:
                continue
            if bs > cur:
                out.append((cur, bs))
            cur = max(cur, be)
        if cur < e:
            out.append((cur, e))
    return out


def step_metrics(cbs, main, steps, next_start_of_last, lo_step):
    """lo_step 以降（warmup を除く）の step ごとの指標 dict の列。"""
    gpu_iv = merge([(c[2], c[2] + c[3]) for c in cbs])
    blocked = merge([(s, s + d) for s, d, st in main if st == "Blocked"])
    running = merge([(s, s + d) for s, d, st in main if st == "Running"])
    res = []
    for k in range(lo_step, len(steps)):
        a, b = steps[k]
        t0 = cbs[a][0]
        t1 = cbs[steps[k + 1][0]][0] if k + 1 < len(steps) else next_start_of_last
        if t1 is None or t1 <= t0:
            continue
        wall = t1 - t0
        busy = overlap(gpu_iv, t0, t1)
        idle_iv = subtract([(t0, t1)], gpu_iv)
        blk = overlap(blocked, t0, t1)
        blk_busy = sum(overlap(blocked, s, e) for s, e in [(t0, t1)]) - sum(overlap(blocked, s, e) for s, e in idle_iv)
        blk_idle = blk - blk_busy
        run_idle = sum(overlap(running, s, e) for s, e in idle_iv)
        idle = wall - busy
        # GPU 空き中の Blocked を、完了通知待ち（GPU 終了→完了通知）・起動待ち（提出→GPU 開始）に分ける。
        post_idle = subtract(merge([(c[2] + c[3], max(c[5], c[2] + c[3])) for c in cbs[a:b]]), gpu_iv)
        pre_idle = subtract(subtract(merge([(c[0], c[2]) for c in cbs[a:b] if c[2] > c[0]]), gpu_iv), post_idle)
        blk_post = sum(overlap(blocked, max(s, t0), min(e, t1)) for s, e in post_idle if min(e, t1) > max(s, t0))
        blk_pre = sum(overlap(blocked, max(s, t0), min(e, t1)) for s, e in pre_idle if min(e, t1) > max(s, t0))
        pos = []
        prev_end = cbs[a - 1][2] + cbs[a - 1][3] if a > 0 else None
        for i in range(a, b):
            c = cbs[i]
            gap = (c[2] - prev_end) if prev_end is not None else None
            pos.append({"gpu_dur": c[3], "gap_before": gap, "latency": c[4],
                        "sub_gap": (c[0] - cbs[i - 1][0]) if i > 0 else None,
                        "notify": c[5] - (c[2] + c[3]),
                        "build": (c[0] - cbs[i - 1][5]) if i > 0 else None, "commit": c[1],
                        "wait_pre": c[2] - (c[0] + c[1]), "wait": c[5] - (c[0] + c[1])})
            prev_end = c[2] + c[3]
        sums = {k: sum(x[k] for x in pos if x[k] is not None) for k in ("build", "commit", "wait", "wait_pre", "notify")}
        sums["gpu"] = sum(x["gpu_dur"] for x in pos)
        res.append({"sums": sums, "wall": wall, "busy": busy, "idle": idle, "blocked": blk,
                    "blocked_gpu_busy": blk_busy, "blocked_gpu_idle": blk_idle,
                    "running_gpu_idle": run_idle, "blocked_idle_notify": blk_post,
                    "blocked_idle_prestart": blk_pre, "n_cb": b - a, "pos": pos, "span": (a, b)})
    return res


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def intact(m_all):
    """欠落（trace のデータ落ち）を含む step を除く。cb 数が最頻値で、周期が中央値の 1.5 倍以下のものだけ残す。"""
    counts = [x["n_cb"] for x in m_all]
    mode = statistics.mode(counts)
    wall_med = statistics.median([x["wall"] for x in m_all])
    return [x for x in m_all if x["n_cb"] == mode and x["wall"] <= 1.5 * wall_med]


def summarize_run(run, warmup, min_intact=15):
    cbs, main, meta = load_run(run)
    steps, tail_start = segment_steps(cbs)
    nxt = cbs[tail_start][0] if tail_start < len(cbs) else None
    m_all = step_metrics(cbs, main, steps, nxt, warmup)
    m = intact(m_all) if m_all else []
    if len(m) < min_intact:
        raise SystemExit("too few intact steps in %s: %d" % (run, len(m)))
    out = {k: med([x[k] for x in m]) for k in
           ("wall", "busy", "idle", "blocked", "blocked_gpu_busy", "blocked_gpu_idle", "running_gpu_idle",
            "blocked_idle_notify", "blocked_idle_prestart", "n_cb")}
    npos = int(statistics.median([x["n_cb"] for x in m]))
    per_pos = []
    for p in range(npos):
        col = [x["pos"][p] for x in m if len(x["pos"]) == len(m[0]["pos"]) and p < len(x["pos"])]
        per_pos.append({k: med([c[k] for c in col]) for k in ("gpu_dur", "gap_before", "latency", "sub_gap", "notify",
                                                         "build", "commit", "wait_pre", "wait")})
    out["sums"] = {k: med([x["sums"][k] for x in m]) for k in m[0]["sums"]}
    out["n_cb"] = npos
    out["pos"] = per_pos
    out["steps_measured"] = len(m)
    out["steps_found"] = len(steps)
    out["steps_executed"] = meta.get("steps", 0) + warmup
    out["jsonl_step_us"] = meta.get("step_us_median")
    return out


def us(x):
    return "-" if x is None else "%.1f" % (x / 1000.0)


def cmd_summary(runs, warmup):
    for run in runs:
        s = summarize_run(run, warmup)
        print("== %s intact_steps=%d found=%d executed=%d n_cb/step=%d" % (
            os.path.basename(run), s["steps_measured"], s["steps_found"], s["steps_executed"], s["n_cb"]))
        print("wall_us=%s jsonl_step_us=%s gpu_busy_us=%s gpu_idle_us=%s" % (
            us(s["wall"]), s["jsonl_step_us"], us(s["busy"]), us(s["idle"])))
        print("main_blocked_us=%s (gpu_busy=%s gpu_idle=%s) main_running_while_gpu_idle_us=%s" % (
            us(s["blocked"]), us(s["blocked_gpu_busy"]), us(s["blocked_gpu_idle"]), us(s["running_gpu_idle"])))
        print("pos\tgpu_us\tgap_before_us\tstart_latency_us\tsub_gap_us\tnotify_us")
        for i, p in enumerate(s["pos"]):
            print("%d\t%s\t%s\t%s\t%s\t%s" % (i, us(p["gpu_dur"]), us(p["gap_before"]), us(p["latency"]),
                                              us(p["sub_gap"]), us(p["notify"])))


POS_NAMES = {
    "add": ["backward 側 #0", "backward 側 #1", "backward 側 #2", "backward 側 #3", "fwd_embedding",
            "fwd_conv1d_k3", "fwd_relu_mask_max k3", "fwd_conv1d_k5", "fwd_relu_mask_max k5",
            "fwd_conv1d_k7", "fwd_relu_mask_max k7"] + ["後続の小 cb #%d" % i for i in range(5)],
    "fill": ["backward 側 #0", "backward 側 #1", "backward 側 #2", "backward 側 #3", "fwd_embedding",
             "fwd_conv1d_k3", "rmm k3 #a", "rmm k3 #b", "rmm k3 #c", "fwd_conv1d_k5", "rmm k5 #a", "rmm k5 #b",
             "rmm k5 #c", "fwd_conv1d_k7", "rmm k7 #a", "rmm k7 #b", "rmm k7 #c"]
    + ["後続の小 cb #%d" % i for i in range(5)],
}


def cmd_agg(groups, warmup):
    """name=dir,dir,... を run 間の中央値で集計し、markdown 表を出す。"""
    f = lambda x: "-" if x is None else "%.2f" % (x / 1e6)
    for g in groups:
        name, dirs = g.split("=", 1)
        runs = [summarize_run(d, warmup) for d in dirs.split(",")]
        mode = "fill" if "fill" in name else "add"
        sm = {k: med([r["sums"][k] for r in runs]) for k in runs[0]["sums"]}
        cyc = sm["build"] + sm["commit"] + sm["wait"]
        print("### %s（run %d 本・intact step 計 %d・jsonl の step 中央値 %s µs）" % (
            name, len(runs), sum(r["steps_measured"] for r in runs), med([r["jsonl_step_us"] for r in runs])))
        print("| 区間 | ms | step 比 |\n| --- | --- | --- |")
        rows = [("step の周期（完了〜完了）", cyc), ("GPU 稼働（コマンドバッファの GPU 区間の和）", sm["gpu"]),
                ("ホストの処理（直前の完了通知〜次の commit）", sm["build"]),
                ("commit 呼び出し自体（ホスト）", sm["commit"]),
                ("完了待ち（提出後〜完了通知）", sm["wait"]), ("　GPU が計算している間", sm["gpu"]),
                ("　GPU が空いている間: 提出後〜GPU 開始前", sm["wait_pre"]),
                ("　GPU が空いている間: GPU 終了後〜完了通知", sm["notify"])]
        for lab, v in rows:
            print("| %s | %.2f | %.1f%% |" % (lab, v / 1e6, 100.0 * v / cyc))
        print("| コマンドバッファ数/step | %d | |" % runs[0]["n_cb"])
        tm = {k: med([r[k] for r in runs]) for k in ("wall", "busy", "blocked", "blocked_gpu_busy", "blocked_gpu_idle",
                                                     "blocked_idle_prestart", "blocked_idle_notify", "running_gpu_idle")}
        if tm["blocked"] > 0:
            print("\nThread Activity 付き（観測負荷あり）: 周期 %.2f ms・GPU 稼働 %.2f ms・メインの Blocked %.2f ms"
                  "（GPU 稼働中 %.2f・空き中 %.2f〔起動待ち %.2f・完了通知待ち %.2f〕）・GPU 空き中のメイン Running %.2f ms" % (
                      tm["wall"] / 1e6, tm["busy"] / 1e6, tm["blocked"] / 1e6, tm["blocked_gpu_busy"] / 1e6,
                      tm["blocked_gpu_idle"] / 1e6, tm["blocked_idle_prestart"] / 1e6,
                      tm["blocked_idle_notify"] / 1e6, tm["running_gpu_idle"] / 1e6))
        print()
        print("| 位置 | 推定の内容 | 直前のホスト処理 ms | GPU 時間 ms | 起動待ち ms | 完了通知 µs | 周期への寄与 ms | 10% 超 |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- |")
        names = POS_NAMES[mode]
        for i in range(runs[0]["n_cb"]):
            col = {k: med([r["pos"][i][k] for r in runs if i < len(r["pos"])])
                   for k in ("gpu_dur", "build", "commit", "wait_pre", "notify", "wait")}
            tot = (col["build"] or 0) + col["commit"] + col["wait"]
            flags = []
            if col["gpu_dur"] > 0.1 * cyc:
                flags.append("GPU 稼働")
            if (col["build"] or 0) > 0.1 * cyc:
                flags.append("ホスト処理")
            if tot > 0.1 * cyc:
                flags.append("周期への寄与")
            nm = names[i] if i < len(names) else "?"
            print("| %d | %s | %s | %s | %s | %.0f | %s | %s |" % (
                i, nm, f(col["build"]), f(col["gpu_dur"]), f(col["wait_pre"]), (col["notify"] or 0) / 1e3,
                f(tot), "・".join(flags)))
        print()


def main(argv):
    if len(argv) >= 3 and argv[1] == "extract":
        for r in argv[2:]:
            print(r, extract(r))
        return 0
    if len(argv) >= 4 and argv[1] == "summary":
        cmd_summary(argv[3:], int(argv[2]))
        return 0
    if len(argv) >= 4 and argv[1] == "agg":
        cmd_agg(argv[3:], int(argv[2]))
        return 0
    print("usage: extract <run>... | summary <warmup> <run>... | agg <warmup> name=dir,dir...", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
