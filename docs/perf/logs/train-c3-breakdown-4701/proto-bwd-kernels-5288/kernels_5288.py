#!/usr/bin/env python3
"""イシュー #5288: 融合逆伝播カーネルの変種（base・p3・p4・p3p4）の cb2 の GPU 時間と、分割時の融合逆伝播の排他時間を集計する
（PROCEDURE.txt）。python3 標準ライブラリのみ。extract・排他時間・groups は kernels_5282.py と同じ。

使い方:
  kernels_5288.py extract <run_dir>    xctrace export の XML から c3_train_breakdown の cb の GPU 区間とラベルを cbk.tsv.gz に書く
  kernels_5288.py aggregate <out_dir>  k/・trace/ を集計して標準出力へ
  kernels_5288.py self-test            固定ケース
"""
import gzip
import json
import os
import statistics as st
import sys
import xml.etree.ElementTree as ET

PROC = "c3_train_breakdown"
STEPS = 80          # 計測 step 数（trace の run）
ROUNDS = 5
FALLBACK_OK = {"state_not_imported": 1}
VARIANTS = ["base", "p3", "p4", "p3p4"]
KINDS = ["b", "s"]   # b = 分割なし（パッチなし）、s = 分割あり（split.patch）
ARMS = ["%s-%s" % (k, v) for k in KINDS for v in VARIANTS]
STRETCH_LIMIT = 0.05
GATE_LIMIT = 0.05
# 同じ実装どうしの比較の分解能の目安（docs/perf/train-c3-step-breakdown.md §44.2 の spin_p − spin の S_pair。µs。参考であって判定ではない）。
RESOLUTION_HINT_US = 29.4

# 1 step の cb のラベルの並び（先頭一致）。b は 2 個、s は 14 個（kernels_5282.py と同じ並び）。
FWD = "embed_conv_pool_multi_forward"
GEMM = "gemm_weight_and_bias_grad"
BWD = "conv_pool_multi_backward"
SPLIT_PATTERN = [
    FWD, "replay_concat_dropout", "replay_pad_copy", "replay_transpose", "replay_nonfinite",
    GEMM, GEMM, "replay_split_dropout_bwd", BWD, "replay_embedding_bwd_csr",
    "replay_transpose", "adam_step_f32", "replay_fill_rows", "replay_nonfinite",
]
PLAIN_PATTERN = [FWD, GEMM]
N_CB1 = 5
IX_BWD = 8


def pattern(arm):
    return PLAIN_PATTERN if arm.startswith("b-") else SPLIT_PATTERN


def variant(arm):
    return arm.split("-", 1)[1]


def read_xml_table(path):
    with gzip.open(path, "rb") as f:
        root = ET.parse(f).getroot()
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
        rows.append(dict(zip(mn, cells)))
    return rows


def num(el):
    return int(el.text) if el is not None and el.tag != "sentinel" and el.text else None


def fmt(el):
    if el is None or el.tag == "sentinel":
        return None
    return el.attrib.get("fmt") or el.text


def extract(run):
    gpu = read_xml_table(os.path.join(run, "metal-gpu-intervals.xml.gz"))
    enc = read_xml_table(os.path.join(run, "metal-application-encoders-list.xml.gz"))
    label = {}
    for r in enc:
        e = fmt(r.get("encoder-id"))
        if e is not None:
            label[e] = fmt(r.get("encoder-label")) or ""
    out = []
    for r in gpu:
        if PROC not in (fmt(r.get("process")) or ""):
            continue
        cb = num(r.get("cmdbuffer-id"))
        s, d = num(r.get("start")), num(r.get("duration"))
        if cb is None or s is None or d is None:
            continue
        lab = label.get(fmt(r.get("encoder-id")), "")
        if not lab or any(ch in lab for ch in "\t\n/ "):
            lab = "-"
        out.append((cb, s, d, lab))
    out.sort()
    with gzip.open(os.path.join(run, "cbk.tsv.gz"), "wt") as f:
        f.write("cb\tgpu_start_ns\tgpu_dur_ns\tlabel\n")
        for row in out:
            f.write("%d\t%d\t%d\t%s\n" % row)
    print("extract %s rows=%d" % (os.path.basename(run), len(out)))


def load_cbk(run):
    cbs = {}
    with gzip.open(os.path.join(run, "cbk.tsv.gz"), "rt") as f:
        next(f)
        for line in f:
            cb, s, d, lab = line.rstrip("\n").split("\t")
            c = cbs.setdefault(int(cb), {"segs": [], "label": lab})
            c["segs"].append((int(s), int(s) + int(d)))
    return [(k, sorted(v["segs"]), v["label"]) for k, v in sorted(cbs.items())]


def merge(segs):
    out = []
    for s, x in sorted(segs):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], x))
        else:
            out.append((s, x))
    return out


def covered(done, s, x):
    return sum(max(0, min(x, b) - max(s, a)) for a, b in done)


def exclusive_all(g):
    """組 g の各 cb の排他時間（ns。それより前の cb の区間の和集合に含まれない長さ）と区間の長さ。"""
    done = []
    excl, raw = [], []
    for _, segs, _ in g:
        t = 0
        for s, x in segs:
            t += (x - s) - covered(done, s, x)
            done = merge(done + [(s, x)])
        excl.append(t)
        raw.append(sum(x - s for s, x in segs))
    return excl, raw


def med(v):
    return st.median(v)


def cell(v, f="%.1f"):
    return (f + "（" + f + "–" + f + "）") % (med(v), min(v), max(v))


def read_last_json(path, kind):
    rec = None
    if not os.path.exists(path):
        return None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                o = json.loads(line)
                if o.get("kind") == kind:
                    rec = o
    return rec



def groups(cbs, pat, n):
    """末尾から K 個ずつ n 組（時間順）。ラベルは先頭一致。合わなければ (None, 理由)。"""
    k = len(pat)
    end = len(cbs)
    while end > 0 and cbs[end - 1][2] != pat[-1]:
        end -= 1
    if end < k * n:
        return None, "cb が足りない（%d）" % end
    gs = [cbs[end - k * (i + 1): end - k * i] for i in range(n)][::-1]
    for g in gs:
        for want, c in zip(pat, g):
            if c[2] != want:
                return None, "ラベル不一致（%s ≠ %s）" % (c[2], want)
    return gs, ""


def jsonl_ok(arm, p):
    """example.jsonl（最後の kind:"step" 行）の有効条件。不成立の名前のリストを返す（空なら有効）。"""
    var = variant(arm)
    why = []
    chk = [
        ("all_finite", p.get("all_finite") is True), ("pad_row_zero", p.get("pad_row_zero") is True),
        ("steps", p.get("steps") == STEPS), ("replay", p.get("replay") == "on"),
        ("applied", p.get("replay_applied_steps") == STEPS), ("eager", p.get("replay_eager_steps") == 0),
        ("waits", p.get("replay_waits_per_step_min") == 2 and p.get("replay_waits_per_step_max") == 2),
        ("batches", p.get("replay_batches_per_step_min") == 2 and p.get("replay_batches_per_step_max") == 2),
        ("diverged", p.get("replay_steps_diverged") == 0), ("shadow", p.get("replay_shadows_mismatched") == 0),
        ("fallbacks", p.get("replay_fallbacks") == FALLBACK_OK), ("lowering", p.get("replay_lowering") == "b"),
        ("nonfinite", p.get("replay_nonfinite") == "gpu"), ("prefetch", p.get("replay_prefetch") == "l2"),
        ("prefetch_hits", p.get("replay_prefetch_hits") == p.get("replay_prefetch_staged")
         and p.get("replay_prefetch_discarded") == {}),
        ("wait", p.get("replay_wait") == "spin"), ("spin_fallbacks", p.get("replay_spin_fallbacks") == 0),
        ("spin_waits", isinstance(p.get("replay_spin_waits"), int) and p.get("replay_spin_waits") > 0),
    ]
    chk += bwd_kernel_checks(var, p)
    for name, ok in chk:
        if not ok:
            why.append(name)
    return why


def bwd_kernel_checks(var, p):
    """変種が効いている（on なのに効いていないことがない）条件。base はキーが出ない（出力不変）。"""
    if var == "base":
        return [("bwd_kernel_absent", "replay_bwd_kernel" not in p and "replay_bwd_kernel_dispatches" not in p)]
    d = p.get("replay_bwd_kernel_dispatches")
    ok = isinstance(d, dict) and set(d) == set(VARIANTS)
    return [
        ("bwd_kernel_name", p.get("replay_bwd_kernel") == var),
        ("bwd_kernel_used", ok and d.get(var, 0) >= STEPS),
        ("bwd_kernel_only", ok and all(v == 0 for k, v in d.items() if k != var)),
    ]


def analyze_run(run, arm):
    p = read_last_json(os.path.join(run, "example.jsonl"), "step")
    if p is None:
        return None, "jsonl なし"
    bad = jsonl_ok(arm, p)
    if bad:
        return None, "jsonl の条件不成立: " + ",".join(bad)
    gs, why = groups(load_cbk(run), pattern(arm), STEPS)
    if gs is None:
        return None, why
    starts = [g[0][1][0][0] for g in gs]
    period = med([b - a for a, b in zip(starts, starts[1:])]) / 1000.0
    if abs(period - p["step_us_median"]) > GATE_LIMIT * p["step_us_median"]:
        return None, "周期 %.1f µs と jsonl %.1f µs の差が 5%% 超" % (period, p["step_us_median"])
    res = {"period": period, "step": p["step_us_median"], "loss_first": p["loss_first"]}
    if arm.startswith("b-"):
        g1 = [sum(x - s for s, x in g[0][1]) for g in gs]
        g2 = [sum(x - s for s, x in g[1][1]) for g in gs]
        res.update({"g1": med(g1) / 1000.0, "g2": med(g2) / 1000.0})
        res["g"] = res["g1"] + res["g2"]
        return res, ""
    per = [exclusive_all(g) for g in gs]
    k = len(SPLIT_PATTERN)
    res["excl"] = [med([x[0][i] for x in per]) / 1000.0 for i in range(k)]
    res["u1"] = med([sum(x[0][:N_CB1]) for x in per]) / 1000.0
    res["u2"] = med([sum(x[0][N_CB1:]) for x in per]) / 1000.0
    res["bwd"] = res["excl"][IX_BWD]
    return res, ""


def run_dirs(out, arm):
    return [("%s-r%d" % (arm, r), os.path.join(out, "trace", "%s-r%d" % (arm, r))) for r in range(1, ROUNDS + 1)]


def verify_ok(var, o):
    if o is None or o.get("pass") is not True or o.get("replay_lowering") != "b" or o.get("mismatch_elems") != 0:
        return False
    return not [n for n, ok in bwd_kernel_checks_verify(var, o) if not ok]


def bwd_kernel_checks_verify(var, o):
    if var == "base":
        return [("absent", "replay_bwd_kernel" not in o)]
    d = o.get("replay_bwd_kernel_dispatches")
    ok = isinstance(d, dict) and set(d) == set(VARIANTS)
    return [("name", o.get("replay_bwd_kernel") == var), ("used", ok and d.get(var, 0) > 0),
            ("only", ok and all(v == 0 for k, v in d.items() if k != var))]


def paired(vals, kind, var, key):
    """round ごとの（変種 − base）。同じ round に両方が有効なものだけ（腕の順は round ごとに替えてある）。"""
    out = []
    for r in range(ROUNDS):
        a, b = vals["%s-%s" % (kind, var)], vals["%s-base" % kind]
        if r < len(a) and r < len(b):
            out.append(a[r][key] - b[r][key])
    return out


def aggregate(out):
    print("== 0. 正しさ（--verify-replay 60・metal・全部入り spin。不一致 0・pass・変種の計数が 0 でない）")
    for a in ARMS:
        o = read_last_json(os.path.join(out, "k", "verify-replay-%s.jsonl" % a), "verify_replay")
        print("%s ok=%s pass=%s mismatch_elems=%s replayed_steps=%s dispatches=%s" % (
            a, verify_ok(variant(a), o), o and o.get("pass"), o and o.get("mismatch_elems"),
            o and o.get("replayed_steps"), o and o.get("replay_bwd_kernel_dispatches")))

    vals = {}
    print("\n== 1. run の有効性（trace。計測 %d step・%d round）" % (STEPS, ROUNDS))
    for arm in ARMS:
        vals[arm] = []
        for lab, d in run_dirs(out, arm):
            if not os.path.isdir(d):
                print("%s 欠け" % lab)
                continue
            res, why = analyze_run(d, arm)
            if res is None:
                print("%s 無効: %s" % (lab, why))
                continue
            vals[arm].append(res)
            print("%s 有効 step=%.1f period=%.1f loss_first=%s" % (lab, res["step"], res["period"], res["loss_first"]))
    losses = sorted(set(x["loss_first"] for a in ARMS for x in vals[a]))
    print("loss_first（全 run）: %s → 一致 %s" % (losses, len(losses) == 1))
    need = {a: len(vals[a]) == ROUNDS for a in ARMS}
    print("有効 run 数: " + "・".join("%s %d／%d" % (a, len(vals[a]), ROUNDS) for a in ARMS))

    print("\n== 2. 分割なし（b）の cb の GPU 時間（µs。%d run の中央値（min–max））" % ROUNDS)
    for var in VARIANTS:
        arm = "b-" + var
        if not need[arm]:
            print("%s: 不成立（有効 run が足りない）" % arm)
            continue
        v = vals[arm]
        print("%s: G2（cb2）%s／G1（cb1）%s／G %s／step %s" % (
            arm, cell([x["g2"] for x in v]), cell([x["g1"] for x in v]), cell([x["g"] for x in v]),
            cell([x["step"] for x in v])))
    print("-- base との差（変種の中央値 − base の中央値。幅は導かない。目安 %.1f µs は §44.2 の S_pair で判定ではない）" % RESOLUTION_HINT_US)
    diff_table(vals, need, "b", ["g2", "g", "step"])

    print("\n== 3. 分割あり（s）の融合逆伝播の排他時間と cb2 の和（µs。%d run の中央値（min–max））" % ROUNDS)
    for var in VARIANTS:
        arm = "s-" + var
        if not need[arm]:
            print("%s: 不成立（有効 run が足りない）" % arm)
            continue
        v = vals[arm]
        print("%s: 融合逆伝播 %s／U2（cb2 の和）%s／U1 %s／step %s" % (
            arm, cell([x["bwd"] for x in v]), cell([x["u2"] for x in v]), cell([x["u1"] for x in v]),
            cell([x["step"] for x in v])))
    print("-- base との差（変種の中央値 − base の中央値。幅は導かない）")
    diff_table(vals, need, "s", ["bwd", "u2", "step"])

    print("\n== 4. 分割による伸び（s の U2 ÷ b の G2。規則 5%。変種ごと）")
    for var in VARIANTS:
        sb, bb = "s-" + var, "b-" + var
        if need[sb] and need[bb]:
            u2, g2 = med([x["u2"] for x in vals[sb]]), med([x["g2"] for x in vals[bb]])
            r = u2 / g2 - 1
            print("%s: U2 %.1f ÷ G2 %.1f = %.4f（%+.2f%%）→ %s" % (
                var, u2, g2, u2 / g2, 100 * r,
                "成立" if abs(r) <= STRETCH_LIMIT else "不成立（融合逆伝播の排他時間は分割下の参考）"))
        else:
            print("%s: 判定不能" % var)


def diff_table(vals, need, kind, keys):
    base = "%s-base" % kind
    for var in VARIANTS[1:]:
        arm = "%s-%s" % (kind, var)
        if not (need[arm] and need[base]):
            print("%s: 判定不能" % arm)
            continue
        cols = []
        for k in keys:
            d = med([x[k] for x in vals[arm]]) - med([x[k] for x in vals[base]])
            pr = paired(vals, kind, var, k)
            signs = "全 round で減" if all(x < 0 for x in pr) else ("全 round で増" if all(x > 0 for x in pr) else "向きが割れる")
            cols.append("%s %+.1f（round 別の差 %s・%s）" % (k, d, "[" + ", ".join("%+.1f" % x for x in pr) + "]", signs))
        print("%s: %s" % (arm, "／".join(cols)))


def self_test():
    g = [(1, [(0, 100)], "a"), (2, [(50, 150)], "b"), (3, [(300, 340)], "c")]
    e, r = exclusive_all(g)
    assert e == [100, 50, 40], e
    assert r == [100, 100, 40], r
    cbs = [(i, [(i * 10, i * 10 + 5)], l) for i, l in enumerate(["x", "a", "b", "a", "b"])]
    gs, why = groups(cbs, ["a", "b"], 2)
    assert gs is not None and [c[0] for c in gs[0]] == [1, 2], why
    gs, why = groups(cbs, ["a", "b"], 3)
    assert gs is None
    base = {"all_finite": True, "pad_row_zero": True, "steps": STEPS, "replay": "on", "replay_applied_steps": STEPS,
            "replay_eager_steps": 0, "replay_waits_per_step_min": 2, "replay_waits_per_step_max": 2,
            "replay_batches_per_step_min": 2, "replay_batches_per_step_max": 2, "replay_steps_diverged": 0,
            "replay_shadows_mismatched": 0, "replay_fallbacks": FALLBACK_OK, "replay_lowering": "b",
            "replay_nonfinite": "gpu", "replay_prefetch": "l2", "replay_prefetch_hits": 5, "replay_prefetch_staged": 5,
            "replay_prefetch_discarded": {}, "replay_wait": "spin", "replay_spin_fallbacks": 0, "replay_spin_waits": 9}
    assert jsonl_ok("b-base", base) == []
    assert jsonl_ok("s-base", base) == []
    # base にキーが出ていたら無効、変種でキーが無ければ無効
    assert jsonl_ok("b-base", dict(base, replay_bwd_kernel="p3")) != []
    assert "bwd_kernel_name" in jsonl_ok("b-p3", base)
    d = {"base": 0, "p3": STEPS + 10, "p4": 0, "p3p4": 0}
    ok = dict(base, replay_bwd_kernel="p3", replay_bwd_kernel_dispatches=d)
    assert jsonl_ok("b-p3", ok) == []
    assert jsonl_ok("s-p3", ok) == []
    assert jsonl_ok("b-p4", dict(ok, replay_bwd_kernel="p4")) != []   # p4 の計数が 0
    assert jsonl_ok("b-p3", dict(ok, replay_bwd_kernel_dispatches=dict(d, p4=1))) != []  # 別の変種が動いた
    assert jsonl_ok("b-p3", dict(ok, replay_bwd_kernel_dispatches=dict(d, p3=STEPS - 1))) != []
    assert verify_ok("base", {"pass": True, "replay_lowering": "b", "mismatch_elems": 0})
    assert not verify_ok("base", {"pass": True, "replay_lowering": "b", "mismatch_elems": 1})
    assert not verify_ok("p3", {"pass": True, "replay_lowering": "b", "mismatch_elems": 0})
    assert verify_ok("p3", {"pass": True, "replay_lowering": "b", "mismatch_elems": 0, "replay_bwd_kernel": "p3",
                            "replay_bwd_kernel_dispatches": {"base": 0, "p3": 59, "p4": 0, "p3p4": 0}})
    vals = {"b-base": [{"g2": 10.0}] * ROUNDS, "b-p3": [{"g2": 9.0}] * 3}
    assert paired(vals, "b", "p3", "g2") == [-1.0, -1.0, -1.0]
    assert pattern("b-p3") == PLAIN_PATTERN and pattern("s-p3p4") == SPLIT_PATTERN and variant("s-p3p4") == "p3p4"
    print("self-test ok")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "extract":
        extract(sys.argv[2])
    elif cmd == "aggregate":
        aggregate(sys.argv[2])
    elif cmd == "self-test":
        self_test()
    else:
        print(__doc__)
        sys.exit(2)
