import json, os, sys, statistics as st
d = sys.argv[1]
def load(p):
    rows = {}
    for line in open(p):
        line = line.strip()
        if not line: continue
        j = json.loads(line)
        rows[(j.get("mode", "fresh"), j["size"])] = j
    return rows
R = []
for r in range(1, 11):
    f = lambda s: os.path.join(d, "r%02d-%s.jsonl" % (r, s))
    if not os.path.exists(f("B")): break
    R.append((r, load(f("A")), load(f("B")), load(f("candle"))))
cells = [("reuse", 256), ("reuse", 512), ("reuse", 1024), ("fresh", 256), ("fresh", 512), ("fresh", 1024)]
print("rounds:", len(R))
print("round | order | " + " | ".join("%s%d A/B" % (m[0].upper(), n) for m, n in cells) + " | candle 256/512/1024 (us)")
for r, a, b, c in R:
    order = "A->B" if r % 2 else "B->A"
    s = " | ".join("%.1f/%.1f" % (a[k]["median_s"] * 1e6, b[k]["median_s"] * 1e6) for k in cells)
    cs = "/".join("%.1f" % (c[("fresh", n)]["median_s"] * 1e6) for n in (256, 512, 1024))
    print("%d | %s | %s | %s" % (r, order, s, cs))
print()
verdict = None
for k in cells:
    rs = [b[k]["median_s"] / a[k]["median_s"] for _, a, b, _ in R]
    med = st.median(rs); gt = sum(x > 1 for x in rs)
    odd = [x for (r, *_), x in zip(R, rs) if r % 2]; even = [x for (r, *_), x in zip(R, rs) if not r % 2]
    medA = st.median([a[k]["median_s"] for _, a, _, _ in R]) * 1e6; medB = st.median([b[k]["median_s"] for _, _, b, _ in R]) * 1e6
    print("%s N=%d: r=[%s] median=%.4f B>A=%d/%d odd(A->B)med=%.4f even(B->A)med=%.4f | medA=%.1fus medB=%.1fus min/max r=%.3f/%.3f" % (
        k[0], k[1], ", ".join("%.3f" % x for x in rs), med, gt, len(rs), st.median(odd) if odd else float("nan"), st.median(even) if even else float("nan"), medA, medB, min(rs), max(rs)))
    if k == ("reuse", 512):
        if med >= 1.08 and gt >= 8: verdict = "再現"
        elif 0.95 <= med <= 1.05: verdict = "再現せず"
        else: verdict = "不確定"
print()
for n in (256, 512, 1024):
    v = [c[("fresh", n)]["median_s"] * 1e6 for *_, c in R]
    print("candle N=%d: median=%.1f min=%.1f max=%.1f max/min=%.3f" % (n, st.median(v), min(v), max(v), max(v) / min(v)))
print()
for arm, idx in (("A", 1), ("B", 2)):
    rr = [x[idx][("reuse", 512)] for x in R]
    print("reuse512 %s: init_s med=%.1fus q1 med=%.1fus q3 med=%.1fus iqr/med med=%.3f" % (arm,
        st.median(j["init_s"] for j in rr) * 1e6, st.median(j["q1_s"] for j in rr) * 1e6, st.median(j["q3_s"] for j in rr) * 1e6,
        st.median((j["q3_s"] - j["q1_s"]) / j["median_s"] for j in rr)))
print()
print("VERDICT (N=512 reuse, %d rounds): %s" % (len(R), verdict if len(R) == 10 else "rounds不足(%s)" % verdict))
