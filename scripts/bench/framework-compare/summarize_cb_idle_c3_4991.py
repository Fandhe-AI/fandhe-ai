#!/usr/bin/env python3
"""イシュー #4991: C3 の cb ごとの GPU 空き時間を、空 cb／小 cb の固定費（#4990）と比べて分解する。

- percb <warmup> name=dir,dir...   : 位置ごとの gpu_dur・gap_before・build・commit・wait_pre・notify（µs・run 間 min-max）。
- fixed <4990_root>                : 固定費（commit_to_gpu・gpu_to_done）と build 相当・gap_before 相当の分布。
- explain <warmup> <4990_root> name=dir,dir... : 固定費で説明できる分・できない分・短い分を出す（name が ref: で始まれば合計のみ）。
- corr <warmup> name=dir,dir...    : 起動待ちと build・gap_before の帯ごとの表。
- 標準ライブラリのみ。step 区切りは #4972、期待ラベルは #4989、固定費の読み込みは #4990 を使う。XML は読まない。
"""
import gzip
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_cb_labels_c3_4989 as L  # noqa: E402
import summarize_cmdbuf_fixed_cost_4990 as F  # noqa: E402
import summarize_gpu_trace_c3_4972 as B  # noqa: E402

MAX_INPUT_BYTES = 64 * 1024 * 1024
MIN_INTACT = 15
BAND_EDGES_US = (250, 1000, 5000)
METRICS = ("gpu_dur", "gap_before", "build", "commit", "wait_pre", "notify")
# CB_MAP.md §2・§3 のコード順の名前。
CODE_NAMES = {
    "add": ["埋め込み順伝播", "conv k=3 順伝播", "relu+mask+max k=3", "conv k=5 順伝播", "relu+mask+max k=5",
            "conv k=7 順伝播", "relu+mask+max k=7", "dropout 乗算", "linear gemm", "バイアス加算",
            "linear 逆伝播 dX gemm", "linear 逆伝播 dW gemm", "conv k=7 逆伝播", "conv k=5 逆伝播",
            "conv k=3 逆伝播", "埋め込み逆伝播"],
    "fill": ["埋め込み順伝播", "conv k=3 順伝播", "relu k=3", "masked_fill k=3", "amax k=3", "conv k=5 順伝播",
             "relu k=5", "masked_fill k=5", "amax k=5", "conv k=7 順伝播", "relu k=7", "masked_fill k=7",
             "amax k=7", "dropout 乗算", "linear gemm", "バイアス加算", "linear 逆伝播 dX gemm",
             "linear 逆伝播 dW gemm", "conv k=7 逆伝播", "conv k=5 逆伝播", "conv k=3 逆伝播", "埋め込み逆伝播"],
}
# §23.1（docs/perf/train-c3-step-breakdown.md）の add／fill の ms。
SEC231 = {"add": {"wait_pre": 3.04, "notify": 2.39, "build": 9.23},
          "fill": {"wait_pre": 4.41, "notify": 3.00, "build": 13.49}}


def check_size(path):
    """展開後サイズの上限検査。読み込み側はサイズ無制限のため、先に読み切らず超過を検出する。"""
    opener = gzip.open if path.endswith(".gz") else open
    n = 0
    with opener(path, "rb") as f:
        while True:
            c = f.read(1 << 20)
            if not c:
                return
            n += len(c)
            if n > MAX_INPUT_BYTES:
                raise SystemExit("input too large: " + os.path.basename(path))


def mode_of(name):
    for m in ("add", "fill"):
        if m in name.split(":")[-1].split("-")[:2]:
            return m
    raise SystemExit("mode (add|fill) not in name: " + name)


def code_of(mode, pos):
    """trace の位置 -> CB_MAP のコード順（1 始まり）。位置 0〜3 は前の step の逆伝播で、位置 p>=4 はコード順 p-3。"""
    n = len(CODE_NAMES[mode])
    return n - 3 + pos if pos < 4 else pos - 3


def ms_to_ns(x):
    return x * 1e6


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def run_steps(run, warmup, mode, labeled):
    """intact step の dict 列。cb 数が mode の期待列と違う・intact が少ない・ラベルが不一致のときは失敗する。"""
    for fn in ("cb.tsv.gz", "cb_labels.tsv.gz", "main_state.tsv.gz", "example.jsonl"):
        p = os.path.join(run, fn)
        if os.path.exists(p):
            check_size(p)
    cbs, main, _ = B.load_run(run)
    steps, tail = B.segment_steps(cbs)
    nxt = cbs[tail][0] if tail < len(cbs) else None
    m_all = B.step_metrics(cbs, main, steps, nxt, warmup)
    m = B.intact(m_all) if m_all else []
    n = len(L.EXPECTED[mode])
    if len(m) < MIN_INTACT or any(x["n_cb"] != n for x in m):
        raise SystemExit("too few intact steps or cb count != %d: %s" % (n, os.path.basename(run)))
    if labeled:
        check_labels(L.step_label_columns(run, warmup, mode), mode, run)
    return m


def check_labels(cols, mode, run):
    if not cols or any(c != L.EXPECTED[mode] for c in cols):
        raise SystemExit("label mismatch: " + os.path.basename(run))


def load_group(spec, warmup):
    name, dirs = spec.split("=", 1)
    mode = mode_of(name)
    ds = dirs.split(",")
    labeled = "-B" in name  # ラベルあり（#4989 の B arm）だけ期待列と照合する。A arm・P0 は cb 数だけ検査する。
    return name, mode, [os.path.basename(d) for d in ds], [run_steps(d, warmup, mode, labeled) for d in ds], ds


def run_pos_median(steps, p, k):
    return med([s["pos"][p][k] for s in steps])


def run_pos_median_all(runs, p, k):
    return med([run_pos_median(r, p, k) for r in runs])


def spread(vals):
    return med(vals), min(vals), max(vals)


def us(x):
    return "-" if x is None else "%.1f" % (x / 1e3)


def ms(x):
    return "%.2f" % (x / 1e6)


def cmd_percb(groups, warmup):
    print("group\tpos\tcode\tname\tlabel\t" + "\t".join("%s_us\t%s_min\t%s_max" % (k, k, k) for k in METRICS))
    for g in groups:
        name, mode, bases, runs, dirs = load_group(g, warmup)
        labeled = "-B" in name
        n = len(runs[0][0]["pos"])
        for p in range(n):
            c = code_of(mode, p)
            cols = []
            for k in METRICS:
                v, lo, hi = spread([run_pos_median(r, p, k) for r in runs])
                cols += [us(v), us(lo), us(hi)]
            print("\t".join([name, str(p), str(c), CODE_NAMES[mode][c - 1],
                             L.EXPECTED[mode][p] if labeled else "-"] + cols))
        for lab in ("SUM_STEP", "SUM_POS"):
            cols = []
            for k in METRICS:
                if lab == "SUM_STEP":
                    sk = {"gpu_dur": "gpu"}.get(k, k)
                    if sk not in runs[0][0]["sums"]:
                        cols += ["-", "-", "-"]
                        continue
                    vals = [med([s["sums"][sk] for s in r]) for r in runs]
                else:
                    vals = [sum(run_pos_median(r, p, k) or 0 for p in range(n)) for r in runs]
                v, lo, hi = spread(vals)
                cols += [us(v), us(lo), us(hi)]
            print("\t".join([name, lab, "-", "-", "-"] + cols))
        print("# %s: run=%s intact_steps=%s" % (name, ",".join(bases), ",".join(str(len(r)) for r in runs)))


def eq_values(cbs):
    """4990 の cb 列（s, d, gs, gd, done）から build 相当・gap_before 相当（ns）。先頭の cb は直前が別条件なので除く。"""
    b, g = [], []
    for i in range(1, len(cbs)):
        s, _, gs, _, _ = cbs[i]
        _, _, pgs, pgd, pdone = cbs[i - 1]
        if pdone is not None:
            b.append(s - pdone)
        if gs is not None and pgs is not None and pgd is not None:
            g.append(gs - (pgs + pgd))
    return b, g


def fixed_tables(root):
    """4990 の trace から {間隔 µs: {commit_to_gpu, gpu_to_done, build_eq, gap_eq: (中央値, min, max)}}（ns）。"""
    for dp, _, fs in os.walk(root):
        for fn in fs:
            if fn.endswith((".gz", ".jsonl")):
                check_size(os.path.join(dp, fn))
    col = F.collect(root)["trace"]
    out = {}
    for g in F.GAPS_US:
        c = col["sync-small-g%d" % g]
        out[g] = {k: tuple(ms_to_ns(x) for x in F.agg(c[k])[:3]) for k in ("commit_to_gpu", "gpu_to_done")}
    eq = {g: {"build_eq": [], "gap_eq": []} for g in out}
    for rnd, p in F.round_dirs(os.path.join(root, "trace")):
        seg = F.segment_by_expected(F.read_cb_tsv(os.path.join(p, "cb.tsv.gz")), rnd)
        for g in out:
            b, ge = eq_values(seg["sync-small-g%d" % g])
            eq[g]["build_eq"].append(med(b))
            eq[g]["gap_eq"].append(med(ge))
    for g in out:
        for k in ("build_eq", "gap_eq"):
            out[g][k] = spread(eq[g][k])
    return out


def cmd_fixed(root):
    t = fixed_tables(root)
    print("# 4990 trace・sync-small。µs・round 中央値の中央値（round 間 min-max）")
    print("g_us\tcommit_to_gpu\tgpu_to_done\tbuild_eq\tgap_eq")
    for g, v in t.items():
        print("%d\t%s" % (g, "\t".join("%s (%s-%s)" % (us(v[k][0]), us(v[k][1]), us(v[k][2]))
                                       for k in ("commit_to_gpu", "gpu_to_done", "build_eq", "gap_eq"))))


def assign(v_us):
    """build（または gap_before）の µs -> 固定費の条件（下限・上限の間隔 µs）。未計測の区間では下限 != 上限。"""
    if v_us <= 1000:
        g = min((0, 250, 1000), key=lambda x: (abs(v_us - x), x))
        return g, g
    if v_us >= 5000:
        return 5000, 5000
    return 1000, 5000


def explain_step(step, fx, axis="build", axis_us=None):
    """step 1 つの {metric: {lo|hi: {obs, fixed, expl, pos, neg}}}（ns）。axis_us があれば位置ごとの値で割り当てる。"""
    res = {}
    for m, key in (("wait_pre", "commit_to_gpu"), ("notify", "gpu_to_done")):
        res[m] = {}
        for bi, bound in enumerate(("lo", "hi")):
            t = {"obs": 0, "fixed": 0, "expl": 0, "pos": 0, "neg": 0}
            for p, c in enumerate(step["pos"]):
                v = axis_us[p] if axis_us is not None else c[axis] / 1e3
                f = fx[assign(v)[bi]][key][0]
                o = c[m]
                t["obs"] += o
                t["fixed"] += f
                t["expl"] += min(o, f)
                t["pos"] += max(o - f, 0)
                t["neg"] += max(f - o, 0)
            assert abs(t["obs"] - t["expl"] - t["pos"]) < 1e-6
            res[m][bound] = t
    return res


def totals(runs, fx, axis="build", pos_med=False):
    """run ごとに step 中央値を取り、run 間の (中央値, min, max) を {metric: {bound: {field: ...}}} で返す。"""
    per_run = []
    for r in runs:
        if pos_med:
            ax = [run_pos_median(r, p, "build") / 1e3 for p in range(len(r[0]["pos"]))]
            xs = [explain_step(s, fx, axis_us=ax) for s in r]
        else:
            xs = [explain_step(s, fx, axis=axis) for s in r]
        per_run.append({m: {b: {f: med([x[m][b][f] for x in xs]) for f in xs[0][m][b]} for b in ("lo", "hi")}
                        for m in ("wait_pre", "notify")})
    return {m: {b: {f: spread([pr[m][b][f] for pr in per_run]) for f in per_run[0][m][b]} for b in ("lo", "hi")}
            for m in ("wait_pre", "notify")}


def big_build(runs, mode):
    n = len(runs[0][0]["pos"])
    bs = [(run_pos_median_all(runs, p, "build"), p) for p in range(n)]
    total = med([med([s["sums"]["build"] for s in r]) for r in runs])
    cum, big = 0, []
    for v, p in sorted(bs, reverse=True):
        if v >= 500_000 or cum < 0.8 * total:
            big.append((p, v))
            cum += v
    print("# 大きい build（位置の中央値 0.5 ms 以上、または大きい順の和が step 合計 %s ms の 80%% に達するまで）" % ms(total))
    print("pos\tcode\t前の cb → この cb\tbuild_ms")
    for p, v in big:
        c = code_of(mode, p)
        prev = CODE_NAMES[mode][(c - 2) % len(CODE_NAMES[mode])]
        print("%d\t%d\t%s → %s\t%s" % (p, c, prev, CODE_NAMES[mode][c - 1], ms(v)))


def cmd_explain(groups, root, warmup):
    t = fixed_tables(root)
    print("# 固定費（4990 trace・sync-small。µs）: " + "・".join(
        "g%d: commit_to_gpu %s・gpu_to_done %s" % (g, us(t[g]["commit_to_gpu"][0]), us(t[g]["gpu_to_done"][0]))
        for g in (0, 250, 1000, 5000)))
    for spec in groups:
        ref = spec.startswith("ref:")
        name, mode, bases, runs, _ = load_group(spec[4:] if ref else spec, warmup)
        n = len(runs[0][0]["pos"])
        print("\n## %s（run %s・intact step %s）" % (name, ",".join(bases), ",".join(str(len(r)) for r in runs)))
        if not ref:
            print("# 位置ごと（位置の build 中央値で割り当て。µs。残差 = 観測 - 固定費で符号付き。未計測の区間は下限/上限の両方）")
            print("pos\tcode\tname\tbuild\t区分\twait_pre\t固定(下/上)\t残差(下/上)\tnotify\t固定(下/上)\t残差(下/上)")
            for p in range(n):
                b = run_pos_median_all(runs, p, "build")
                lo, hi = assign(b / 1e3)
                row = [str(p), str(code_of(mode, p)), CODE_NAMES[mode][code_of(mode, p) - 1], us(b),
                       "未計測" if lo != hi else "g%d" % lo]
                for m, key in (("wait_pre", "commit_to_gpu"), ("notify", "gpu_to_done")):
                    o = run_pos_median_all(runs, p, m)
                    fl, fh = t[lo][key][0], t[hi][key][0]
                    row += [us(o), "%s/%s" % (us(fl), us(fh)), "%s/%s" % (us(o - fl), us(o - fh))]
                print("\t".join(row))
        for label, kw in (("主: step ごとに build で割り当て", {"axis": "build"}),
                          ("参考1: 位置の build 中央値で割り当て", {"pos_med": True}),
                          ("参考2: gap_before で割り当て", {"axis": "gap_before"})):
            tt = totals(runs, t, **kw)
            print("# 合計（ms/step。run 間中央値〔min-max〕）: " + label)
            print("指標\t下限/上限\t観測\t固定費の和\t説明できる分\t説明できない分(+)\t固定費より短い分(-)\t純(観測-固定)\t§23.1")
            for m in ("wait_pre", "notify"):
                for b in ("lo", "hi"):
                    d = tt[m][b]
                    cell = lambda f: "%s (%s-%s)" % (ms(d[f][0]), ms(d[f][1]), ms(d[f][2]))
                    print("%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%.2f" % (
                        m, b, cell("obs"), cell("fixed"), cell("expl"), cell("pos"), cell("neg"),
                        ms(d["obs"][0] - d["fixed"][0]), SEC231[mode][m]))
        print("# step ごとの和の中央値（ms・run 間 min-max）・位置中央値の和（参考）・§23.1・差")
        for k in ("wait_pre", "notify", "build"):
            sm = spread([med([s["sums"][k] for s in r]) for r in runs])
            pm = spread([sum(run_pos_median(r, p, k) or 0 for p in range(n)) for r in runs])
            print("%s\tstep和 %s (%s-%s)\t位置和 %s\t§23.1 %.2f\t差(step和-§23.1) %+.2f" % (
                k, ms(sm[0]), ms(sm[1]), ms(sm[2]), ms(pm[0]), SEC231[mode][k], sm[0] / 1e6 - SEC231[mode][k]))
        if not ref:
            big_build(runs, mode)


def band(v_us):
    for i, e in enumerate(BAND_EDGES_US):
        if v_us < e:
            return i
    return len(BAND_EDGES_US)


def band_label(i):
    e = (0,) + BAND_EDGES_US + (None,)
    return "%d-%s µs" % (e[i], "" if e[i + 1] is None else e[i + 1])


def cmd_corr(groups, warmup):
    sel = {"add": (0, 3, 1, 2), "fill": (0,)}
    print("group\tpos\t軸\t帯\t件数\twait_pre_us(中央値)\tnotify_us(中央値)")
    for g in groups:
        name, mode, _, runs, _ = load_group(g, warmup)
        steps = [s for r in runs for s in r]
        for p in sel[mode]:
            for axis in ("build", "gap_before"):
                bk = {}
                for s in steps:
                    c = s["pos"][p]
                    bk.setdefault(band(c[axis] / 1e3), []).append(c)
                for i in sorted(bk):
                    print("%s\t%d\t%s\t%s\t%d\t%s\t%s" % (
                        name, p, axis, band_label(i), len(bk[i]),
                        us(med([c["wait_pre"] for c in bk[i]])), us(med([c["notify"] for c in bk[i]]))))
        # 全位置・全 step をまとめた帯別（cb の種類が混ざるため、位置ごとの表の補助）。
        bk = {}
        for s in steps:
            for c in s["pos"]:
                bk.setdefault(band(c["build"] / 1e3), []).append(c)
        for i in sorted(bk):
            print("%s\t全位置\tbuild\t%s\t%d\t%s\t%s" % (
                name, band_label(i), len(bk[i]),
                us(med([c["wait_pre"] for c in bk[i]])), us(med([c["notify"] for c in bk[i]]))))


def main(argv):
    if len(argv) >= 4 and argv[1] == "percb":
        cmd_percb(argv[3:], int(argv[2]))
    elif len(argv) == 3 and argv[1] == "fixed":
        cmd_fixed(argv[2])
    elif len(argv) >= 5 and argv[1] == "explain":
        cmd_explain(argv[4:], argv[3], int(argv[2]))
    elif len(argv) >= 4 and argv[1] == "corr":
        cmd_corr(argv[3:], int(argv[2]))
    else:
        print("usage: percb <warmup> g... | fixed <root> | explain <warmup> <root> g... | corr <warmup> g...",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
