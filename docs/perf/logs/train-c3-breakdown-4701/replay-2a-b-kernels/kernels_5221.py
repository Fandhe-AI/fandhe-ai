#!/usr/bin/env python3
"""イシュー #5221: 下ろし方 B の再生 cb2 をカーネル別に集計する（PROCEDURE.txt の 0〜3）。python3 標準ライブラリのみ（3.9 可）。

使い方:
  kernels_5221.py extract <run_dir>   xctrace export の XML（metal-gpu-intervals・metal-application-encoders-list）から
                                      c3_train_breakdown の cb の GPU 区間とラベルを cbk.tsv.gz に書く
  kernels_5221.py aggregate <out_dir> [<proto_dir>]
                                      k/・count/・trace/ と試作の出力（任意）を集計して標準出力へ
  kernels_5221.py self-test           排他時間と step の切り出しの固定ケース
"""
import gzip
import json
import os
import statistics as st
import sys
import xml.etree.ElementTree as ET

PROC = "c3_train_breakdown"
STEPS = 40
FALLBACK_OK = {"state_not_imported": 1}
GEMM = "gemm_weight_and_bias_grad"
FWD_B = "embed_conv_pool_multi_forward"
PATTERNS = {
    "bsplit": [FWD_B, GEMM, GEMM, "replay_split_dropout_bwd", "conv_pool_multi_backward",
               "replay_embedding_bwd_csr", "replay_transpose", "adam_step_f32", "replay_fill_rows"],
    "bbase": [FWD_B, GEMM],
    "abase": [None, GEMM],
}
NAMES = {
    "bsplit": ["cb1 順伝播（分割なし）", "linear dX GEMM", "linear dW GEMM", "split_dropout_bwd ×3",
               "conv_pool_multi_backward", "embedding_bwd_csr", "予備のコピー（transpose ×3）",
               "adam_step ×9", "fill_rows"],
}
ARMS = ["bsplit", "bbase", "abase"]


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


def groups(cbs, pattern, n):
    """末尾から K 個ずつ n 組。ラベルが合わなければ (None, 理由)。"""
    k = len(pattern)
    last = pattern[-1]
    end = len(cbs)
    while end > 0 and cbs[end - 1][2] != last:
        end -= 1
    if end < k * n:
        return None, "cb が足りない（%d）" % end
    gs = [cbs[end - k * (i + 1): end - k * i] for i in range(n)][::-1]
    first = set()
    for g in gs:
        for want, c in zip(pattern, g):
            if want is not None and c[2] != want:
                return None, "ラベル不一致（%s ≠ %s）" % (c[2], want)
        if pattern[0] is None:
            first.add(g[0][2])
    if len(first) > 1:
        return None, "1 個目のラベルが複数（%s）" % sorted(first)
    return gs, ""


def merge(segs):
    """区間の和集合（開始順の重ならない列）。"""
    out = []
    for s, x in sorted(segs):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], x))
        else:
            out.append((s, x))
    return out


def covered(done, s, x):
    """[s, x) のうち和集合 done に含まれる長さ。"""
    return sum(max(0, min(x, b) - max(s, a)) for a, b in done)


def exclusive(g):
    """組 g の 2 個目以降の cb の排他時間（ns）と区間の長さ（ns）、1 個目の長さ。"""
    done = merge(g[0][1])
    excl, raw = [], []
    for _, segs, _ in g[1:]:
        t = 0
        for s, x in segs:
            t += (x - s) - covered(done, s, x)
            done = merge(done + [(s, x)])
        excl.append(t)
        raw.append(sum(x - s for s, x in segs))
    return excl, raw, sum(x - s for s, x in g[0][1])


def med(v):
    return st.median(v)


def mmm(v):
    return "%.3f（%.3f–%.3f）" % (med(v), min(v), max(v))


def read_last_json(path, kind):
    rec = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                o = json.loads(line)
                if o.get("kind") == kind:
                    rec = o
    return rec


def run_ok(arm, p):
    want_low = None if arm == "abase" else "b"
    low_ok = ("replay_lowering" not in p) if want_low is None else (p.get("replay_lowering") == want_low)
    return (p.get("all_finite") is True and p.get("pad_row_zero") is True and p.get("steps") == STEPS
            and p.get("replay") == "on" and p.get("replay_applied_steps") == STEPS and p.get("replay_eager_steps") == 0
            and p.get("replay_waits_per_step_min") == 2 and p.get("replay_waits_per_step_max") == 2
            and p.get("replay_batches_per_step_min") == 2 and p.get("replay_batches_per_step_max") == 2
            and p.get("replay_steps_diverged") == 0 and p.get("replay_shadows_mismatched") == 0
            and p.get("replay_fallbacks") == FALLBACK_OK and low_ok)


def analyze_run(run, arm):
    p = read_last_json(os.path.join(run, "example.jsonl"), "step")
    if p is None:
        return None, "jsonl なし"
    if not run_ok(arm, p):
        return None, "jsonl の条件不成立"
    gs, why = groups(load_cbk(run), PATTERNS[arm], STEPS)
    if gs is None:
        return None, why
    starts = [g[0][1][0][0] for g in gs]
    period_us = med([b - a for a, b in zip(starts, starts[1:])]) / 1000.0
    if abs(period_us - p["step_us_median"]) > 0.05 * p["step_us_median"]:
        return None, "周期 %.1f µs と jsonl %.1f µs の差が 5%% 超" % (period_us, p["step_us_median"])
    per = [exclusive(g) for g in gs]
    k = len(PATTERNS[arm]) - 1
    res = {
        "excl": [med([x[0][i] for x in per]) / 1e6 for i in range(k)],
        "raw": [med([x[1][i] for x in per]) / 1e6 for i in range(k)],
        "u": med([sum(x[0]) for x in per]) / 1e6,
        "cb1": med([x[2] for x in per]) / 1e6,
        "period": period_us / 1000.0,
        "step": p["step_us_median"] / 1000.0,
        "loss_first": p["loss_first"],
        "first_label": gs[0][0][2],
    }
    return res, ""


def aggregate(out, proto_dir=None):
    print("== 0. 正しさ（--verify-replay 60・metal・下ろし方 B）")
    for v in ("base", "split"):
        path = os.path.join(out, "k", "verify-replay-metal-b-%s.jsonl" % v)
        o = read_last_json(path, "verify_replay") if os.path.exists(path) else None
        ok = o is not None and o.get("pass") is True and o.get("replay_lowering") == "b"
        print("%s pass=%s mismatch_elems=%s replayed_steps=%s" % (
            v, ok, o and o.get("mismatch_elems"), o and o.get("replayed_steps")))

    print("\n== 1. info の読み出し回数（count。値は (n, s) 8640 位置の和。カーネル全体は × c_groups）")
    cdir = os.path.join(out, "count")
    runs = []
    for name in ("c1.jsonl", "c2.jsonl"):
        path = os.path.join(cdir, name)
        if os.path.exists(path):
            with open(path) as f:
                runs.append([json.loads(x) for x in f if x.strip()])
    if len(runs) == 2 and runs[0] and runs[0] == runs[1]:
        rows = runs[0]
        print("決定的: 2 回の %d 行が完全に一致" % len(rows))
        keys = ["bit_checks", "bits_set", "info_reads", "hits", "hits_from_arg", "pad_positions",
                "pad_info_reads", "pad_hits", "word32_reads", "active_lanes", "dw_terms"]
        cg = rows[0]["c_groups"]
        print("c_groups=%d positions=%d" % (cg, rows[0]["positions"]))
        for k in keys:
            v = [r[k] for r in rows]
            print("%s med=%d min=%d max=%d（カーネル全体 med × c_groups = %d）" % (
                k, med(v), min(v), max(v), med(v) * (cg if k not in ("active_lanes", "dw_terms") else 1)))
        agree = all(r["hits"] == r["hits_from_arg"] for r in rows)
        ratio = [r["info_reads"] / r["hits"] for r in rows if r["hits"] > 0]
        print("hits == hits_from_arg（全行）: %s" % agree)
        print("info_reads / hits: med=%.2f min=%.2f max=%.2f" % (med(ratio), min(ratio), max(ratio)))
        rp = [r["bits_set"] / r["bit_checks"] for r in rows]
        print("bits_set / bit_checks: med=%.3f" % med(rp))
        print("info_reads / 位置: med=%.1f、hits / 位置: med=%.2f" % (
            med([r["info_reads"] / r["positions"] for r in rows]), med([r["hits"] / r["positions"] for r in rows])))
    else:
        print("判定不能（2 回の行が一致しない、または欠けている）")

    print("\n== 2. カーネル別の GPU 時間（ms。run 内は 40 step の中央値、表は 6 run の中央値（min–max））")
    vals = {}
    for arm in ARMS:
        vals[arm] = []
        for r in (1, 2, 3):
            for ab in ("a", "b"):
                lab = "%s-r%d-%s" % (arm, r, ab)
                run = os.path.join(out, "trace", lab)
                if not os.path.isdir(run):
                    print("%s 欠け" % lab)
                    continue
                res, why = analyze_run(run, arm)
                if res is None:
                    print("%s 無効: %s" % (lab, why))
                    continue
                vals[arm].append(res)
                print("%s 有効 step=%.3f period=%.3f cb1=%.3f U=%.3f loss_first=%s first=%s" % (
                    lab, res["step"], res["period"], res["cb1"], res["u"], res["loss_first"], res["first_label"]))
    losses = {arm: sorted(set(x["loss_first"] for x in vals[arm])) for arm in ARMS}
    print("loss_first: %s" % losses)
    loss_ok = all(len(v) == 1 for v in losses.values() if v) and losses["bsplit"] == losses["bbase"]
    print("loss_first の一致（経路内・bsplit と bbase）: %s" % loss_ok)
    for arm in ARMS:
        v = vals[arm]
        if len(v) != 6:
            print("%s: 有効 run %d／6 → 不成立" % (arm, len(v)))
            continue
        print("\n-- %s（有効 6／6）" % arm)
        print("step_us_median: %s" % mmm([x["step"] for x in v]))
        print("1 個目の cb（区間の長さ）: %s" % mmm([x["cb1"] for x in v]))
        print("cb2 の和集合 U: %s" % mmm([x["u"] for x in v]))
        names = NAMES.get(arm)
        for i in range(len(v[0]["excl"])):
            nm = names[i + 1] if names else "cb2"
            print("%s: 排他 %s／区間の長さ %s" % (nm, mmm([x["excl"][i] for x in v]), mmm([x["raw"][i] for x in v])))
        if arm == "bsplit":
            u = med([x["u"] for x in v])
            print("割合（排他の中央値 ÷ U の中央値）: " + "・".join(
                "%s %.1f%%" % (names[i + 1], 100 * med([x["excl"][i] for x in v]) / u) for i in range(len(v[0]["excl"]))))
    if len(vals["bsplit"]) == 6 and len(vals["bbase"]) == 6:
        us, ub = med([x["u"] for x in vals["bsplit"]]), med([x["u"] for x in vals["bbase"]])
        ss, sb = med([x["step"] for x in vals["bsplit"]]), med([x["step"] for x in vals["bbase"]])
        c1 = abs(us - ub) <= 0.05 * ub
        c2 = abs(ss - sb) <= 0.05 * sb
        print("\n分割の有効条件: U bsplit %.3f vs bbase %.3f（差 %+.2f%%）→ %s、step bsplit %.3f vs bbase %.3f（差 %+.2f%%）→ %s → %s" % (
            us, ub, 100 * (us - ub) / ub, c1, ss, sb, 100 * (ss - sb) / sb, c2,
            "有効" if (c1 and c2 and loss_ok) else "不成立（bsplit の値は参考）"))
    else:
        print("\n分割の有効条件: 判定不能（有効 run が 6 に満たない）")

    print("\n== 3. 試作 v12（PROTO_CI_SPLIT=1。ms。3 run の中央値（min–max）。参考）")
    if proto_dir and os.path.isdir(proto_dir):
        recs = []
        for name in sorted(os.listdir(proto_dir)):
            if name.endswith(".jsonl"):
                o = read_proto(os.path.join(proto_dir, name))
                if o is not None:
                    recs.append(o)
        print("run 数 %d" % len(recs))
        if recs:
            keys = list(recs[0]["groups_ms"].keys())
            for k in keys:
                print("%s: %s" % (k, mmm([r["groups_ms"][k] for r in recs])))
            print("groups_sum_ms: %s" % mmm([r["groups_sum_ms"] for r in recs]))
            print("period_ms（分割下）: %s" % mmm([r["period_ms"]["median"] for r in recs]))
            print("losses_finite: %s" % [r["losses_finite"] for r in recs])
    else:
        print("なし")


def read_proto(path):
    rec = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                o = json.loads(line)
                if o.get("proto") == "c3_ideal" and o.get("var") == "v12" and o.get("split") is True:
                    rec = o
    return rec


def self_test():
    g = [(1, [(0, 10)], "f"), (3, [(12, 20)], "x"), (5, [(13, 30)], "y"), (7, [(31, 35)], "z")]
    excl, raw, c1 = exclusive(g)
    assert excl == [8, 10, 4] and raw == [8, 17, 4] and c1 == 10, (excl, raw)
    g2 = [(1, [(0, 10)], "f"), (3, [(5, 8), (12, 15)], "x")]
    assert exclusive(g2)[0] == [3]
    # 後の番号の cb が先に始まる: 隙間 (20, 25) を重なり扱いにしない。
    g3 = [(1, [(0, 10)], "f"), (3, [(25, 30)], "x"), (5, [(12, 28)], "y")]
    assert exclusive(g3)[0] == [5, 13], exclusive(g3)
    cbs = [(i, [(i, i + 1)], lab) for i, lab in enumerate(["e", "F", "G", "F", "G", "F", "G", "t"])]
    gs, why = groups(cbs, ["F", "G"], 3)
    assert gs is not None and [c[0] for c in gs[0]] == [1, 2], why
    gs, why = groups(cbs, ["F", "G"], 4)
    assert gs is None
    gs, why = groups(cbs, [None, "G"], 3)
    assert gs is not None
    print("self-test ok")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "self-test":
        self_test()
    elif len(sys.argv) == 3 and sys.argv[1] == "extract":
        extract(sys.argv[2])
    elif len(sys.argv) in (3, 4) and sys.argv[1] == "aggregate":
        aggregate(sys.argv[2], sys.argv[3] if len(sys.argv) == 4 else None)
    else:
        sys.exit(__doc__)
