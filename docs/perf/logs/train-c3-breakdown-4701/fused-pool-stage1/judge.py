"""RULE.txt（段 1）の判定。usage: judge.py <このディレクトリ> <revision>（例: judge.py . c09c9d084）"""
import json, sys, statistics as st, pathlib
root, rev = pathlib.Path(sys.argv[1]), sys.argv[2]
def load(d, a):
    out = []
    for r in range(1, 6):
        rows = [json.loads(l) for l in open(d / f"r{r}-{a}.jsonl")]
        out.append(next(x for x in rows if x.get("kind") == "step"))
    return out
def rng(v): return max(v) - min(v)
def phase(d, arms, pair, fused, ctrl):
    data = {a: load(d, a) for a in arms}
    v = {a: [x["step_us_median"] for x in xs] for a, xs in data.items()}
    print(f"== {d.name}")
    for a in arms:
        print(f"  {a:7s} med={st.median(v[a]):9.1f} min={min(v[a]):9.1f} max={max(v[a]):9.1f}  rounds={v[a]}")
    hard = []
    allx = [x for xs in data.values() for x in xs]
    hard.append(("finite/pad_row_zero", all(x["all_finite"] and x["pad_row_zero"] for x in allx)))
    hard.append(("loss_first bit", len({x["loss_first"] for x in allx}) == 1))
    for a in arms:
        if a == "ctrl": continue
        want = (0, 0) if a == "off" else ((3, 0) if fused else (0, 3))
        ok = True
        for x in data[a]:
            n = x["steps"] if "steps" in x else 60
            e = x["fused_fwd_eager_total"]
            ok &= x["fused_fwd_per_step_min"] == x["fused_fwd_per_step_max"] == want[0] and (e == 0 if want[1] == 0 else e % 3 == 0 and e == want[1] * n)
        hard.append((f"counts {a} {want}", ok, {(x["fused_fwd_total"], x["fused_fwd_eager_total"]) for x in data[a]}))
    if ctrl:
        diff = abs(st.median(v["off"]) - st.median(v["ctrl"])); lim = max(rng(v["off"]), rng(v["ctrl"]))
        hard.append((f"off vs ctrl |{diff:.1f}| <= {lim:.1f}", diff <= lim))
    for h in hard: print("  HARD", *h)
    p, q = v[pair[0]], v[pair[1]]
    s = max(rng(p), rng(q)); delta = st.median(p) - st.median(q)
    print(f"  {pair[0]} - {pair[1]} = {delta:+.1f} us, S_pair = {s:.1f} -> {'PASS' if delta <= s else 'FAIL'}")
phase(root / f"cpu-{rev}", ["off", "on", "public", "ctrl"], ("public", "on"), True, True)
phase(root / f"metal-{rev}", ["off", "on", "public", "ctrl"], ("public", "on"), True, True)
phase(root / f"metal124-{rev}", ["off", "public"], ("public", "off"), False, False)
phase(root / f"cuda-{rev}", ["off", "public"], ("public", "off"), False, False)
