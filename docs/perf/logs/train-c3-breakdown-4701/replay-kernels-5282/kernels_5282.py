#!/usr/bin/env python3
"""イシュー #5282: 全部入り再生（Metal・B・spin）の cb1・cb2 をカーネル別に集計する（PROCEDURE.txt）。python3 標準ライブラリのみ。

使い方:
  kernels_5282.py extract <run_dir>    xctrace export の XML（metal-gpu-intervals・metal-application-encoders-list）から
                                       c3_train_breakdown の cb の GPU 区間とラベルを cbk.tsv.gz に書く
  kernels_5282.py aggregate <out_dir>  k/・trace/ を集計して標準出力へ
  kernels_5282.py self-test            排他時間と step の切り出しの固定ケース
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

# 1 step の cb のラベルの並び（先頭一致。動作確認の trace で固定した並びを PROCEDURE.txt に書いた）。
FWD = "embed_conv_pool_multi_forward"
GEMM = "gemm_weight_and_bias_grad"
BWD = "conv_pool_multi_backward"
PATTERNS = {
    "base": [FWD, GEMM],
    "split": None,   # 下で埋める
    "xdiag": None,
}
# split・xdiag の 1 step の cb の並び: cb1 の 5 部品 + cb2 の 9 部品。ラベルは各 cb の先頭 dispatch の名前。
SPLIT_PATTERN = [
    FWD, "replay_concat_dropout", "replay_pad_copy", "replay_transpose", "replay_nonfinite",
    GEMM, GEMM, "replay_split_dropout_bwd", BWD, "replay_embedding_bwd_csr",
    "replay_transpose", "adam_step_f32", "replay_fill_rows", "replay_nonfinite",
]
PATTERNS["split"] = SPLIT_PATTERN
PATTERNS["xdiag"] = SPLIT_PATTERN
PART_NAMES = [
    "cb1: 融合順伝播 embed_conv_pool_multi_forward", "cb1: concat_dropout", "cb1: logits の GEMM（pad_copy + gemm_nn_auto）",
    "cb1: bias の写し（transpose）", "cb1: 非有限検査 1",
    "cb2: linear dX の GEMM", "cb2: linear dW の GEMM", "cb2: split_dropout_bwd ×3", "cb2: 融合逆伝播 conv_pool_multi_backward",
    "cb2: embedding_bwd_csr", "cb2: 予備のコピー（snapshot_reserve）", "cb2: AdamW（adam_step）",
    "cb2: fill_rows", "cb2: 非有限検査 2",
]
N_CB1 = 5
IX_FWD, IX_BWD = 0, 8
ARMS = ["base", "split", "xdiag"]
BATCHES = {"base": 2, "split": 2, "xdiag": 2}  # replay_batches_per_step は再生の論理上の cb 数（分割しても 2）
EXTRA_R = 4
FWD_MODES = ["+b0x4", "+b1x4", "+b2x4"]
BWD_MODES = ["+dw4", "+dx4", "+null4"]
STRETCH_LIMIT = 0.05
GATE_LIMIT = 0.05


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


def base_label(lab):
    """診断のラベルの接尾（`+b0x4` など）を除く。"""
    return lab.split("+", 1)[0]


def groups(cbs, pattern, n):
    """末尾から K 個ずつ n 組（時間順）。ラベルは接尾を除いて先頭一致。合わなければ (None, 理由)。"""
    k = len(pattern)
    end = len(cbs)
    while end > 0 and base_label(cbs[end - 1][2]) != pattern[-1]:
        end -= 1
    if end < k * n:
        return None, "cb が足りない（%d）" % end
    gs = [cbs[end - k * (i + 1): end - k * i] for i in range(n)][::-1]
    for g in gs:
        for want, c in zip(pattern, g):
            if base_label(c[2]) != want:
                return None, "ラベル不一致（%s ≠ %s）" % (c[2], want)
    return gs, ""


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


def jsonl_ok(arm, p):
    why = []
    chk = [
        ("all_finite", p.get("all_finite") is True), ("pad_row_zero", p.get("pad_row_zero") is True),
        ("steps", p.get("steps") == STEPS), ("replay", p.get("replay") == "on"),
        ("applied", p.get("replay_applied_steps") == STEPS), ("eager", p.get("replay_eager_steps") == 0),
        ("waits", p.get("replay_waits_per_step_min") == 2 and p.get("replay_waits_per_step_max") == 2),
        ("batches", p.get("replay_batches_per_step_min") == BATCHES[arm] and p.get("replay_batches_per_step_max") == BATCHES[arm]),
        ("diverged", p.get("replay_steps_diverged") == 0), ("shadow", p.get("replay_shadows_mismatched") == 0),
        ("fallbacks", p.get("replay_fallbacks") == FALLBACK_OK), ("lowering", p.get("replay_lowering") == "b"),
        ("nonfinite", p.get("replay_nonfinite") == "gpu"), ("prefetch", p.get("replay_prefetch") == "l2"),
        ("prefetch_hits", p.get("replay_prefetch_hits") == p.get("replay_prefetch_staged")
         and p.get("replay_prefetch_discarded") == {}),
        ("wait", p.get("replay_wait") == "spin"), ("spin_fallbacks", p.get("replay_spin_fallbacks") == 0),
        ("spin_waits", isinstance(p.get("replay_spin_waits"), int) and p.get("replay_spin_waits") > 0),
    ]
    for name, ok in chk:
        if not ok:
            why.append(name)
    return why


def analyze_run(run, arm):
    p = read_last_json(os.path.join(run, "example.jsonl"), "step")
    if p is None:
        return None, "jsonl なし"
    bad = jsonl_ok(arm, p)
    if bad:
        return None, "jsonl の条件不成立: " + ",".join(bad)
    gs, why = groups(load_cbk(run), PATTERNS[arm], STEPS)
    if gs is None:
        return None, why
    starts = [g[0][1][0][0] for g in gs]
    period = med([b - a for a, b in zip(starts, starts[1:])]) / 1000.0
    if abs(period - p["step_us_median"]) > GATE_LIMIT * p["step_us_median"]:
        return None, "周期 %.1f µs と jsonl %.1f µs の差が 5%% 超" % (period, p["step_us_median"])
    res = {"period": period, "step": p["step_us_median"], "loss_first": p["loss_first"]}
    if arm == "base":
        g1 = [sum(x - s for s, x in g[0][1]) for g in gs]
        g2 = [sum(x - s for s, x in g[1][1]) for g in gs]
        gap1 = [g[1][1][0][0] - g[0][1][-1][1] for g in gs]
        gap0 = [b[0][1][0][0] - a[1][1][-1][1] for a, b in zip(gs, gs[1:])]
        res.update({"g1": med(g1) / 1000.0, "g2": med(g2) / 1000.0, "gap1": med(gap1) / 1000.0,
                    "gap0": med(gap0) / 1000.0})
        res["g"] = res["g1"] + res["g2"]
        return res, ""
    per = [exclusive_all(g) for g in gs]
    k = len(PATTERNS[arm])
    res["excl"] = [med([x[0][i] for x in per]) / 1000.0 for i in range(k)]
    res["raw"] = [med([x[1][i] for x in per]) / 1000.0 for i in range(k)]
    res["u1"] = med([sum(x[0][:N_CB1]) for x in per]) / 1000.0
    res["u2"] = med([sum(x[0][N_CB1:]) for x in per]) / 1000.0
    if arm == "xdiag":
        # 制御の U1・U2: 追加 dispatch のない組だけ（cb1 は順伝播の cb、cb2 は逆伝播の cb に接尾がない組）。
        c1 = [x for g, x in zip(gs, per) if "+" not in g[IX_FWD][2]]
        c2 = [x for g, x in zip(gs, per) if "+" not in g[IX_BWD][2]]
        res["u1c"] = med([sum(x[0][:N_CB1]) for x in c1]) / 1000.0
        res["u2c"] = med([sum(x[0][N_CB1:]) for x in c2]) / 1000.0
        sel = {}
        for ix, modes in ((IX_FWD, FWD_MODES), (IX_BWD, BWD_MODES)):
            for m in [""] + modes:
                v = [x[0][ix] for g, x in zip(gs, per) if g[ix][2].endswith(m) and (m != "" or "+" not in g[ix][2])]
                sel[(ix, m)] = v
        res["modes"] = {}
        for (ix, m), v in sel.items():
            if len(v) < 3:
                return None, "モード %s の step が少ない（%d）" % (m or "なし", len(v))
            res["modes"][(ix, m)] = (med(v) / 1000.0, len(v))
    return res, ""


def run_dirs(out, arm):
    return [("%s-r%d" % (arm, r), os.path.join(out, "trace", "%s-r%d" % (arm, r))) for r in range(1, ROUNDS + 1)]


def aggregate(out):
    print("== 0. 正しさ（--verify-replay 60・metal・全部入り spin）")
    for a in ARMS:
        path = os.path.join(out, "k", "verify-replay-%s.jsonl" % a)
        o = read_last_json(path, "verify_replay")
        ok = o is not None and o.get("pass") is True and o.get("replay_lowering") == "b"
        print("%s pass=%s mismatch_elems=%s replayed_steps=%s spin_fallbacks=%s" % (
            a, ok, o and o.get("mismatch_elems"), o and o.get("replayed_steps"), o and o.get("replay_spin_fallbacks")))
    path = os.path.join(out, "k", "verify-replay-xdiag-cycle.jsonl")
    o = read_last_json(path, "verify_replay")
    print("xdiag（C3_5282_EXTRA=cycle・追加 dispatch あり） pass=%s mismatch_elems=%s replayed_steps=%s" % (
        o is not None and o.get("pass") is True, o and o.get("mismatch_elems"), o and o.get("replayed_steps")))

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

    print("\n== 2. 分割なし（base）の cb の GPU 時間（µs。%d run の中央値（min–max））" % ROUNDS)
    if need["base"]:
        v = vals["base"]
        for key, nm in (("g1", "G1（cb1）"), ("g2", "G2（cb2）"), ("g", "G = G1 + G2"), ("gap1", "gap1"), ("gap0", "gap0"),
                        ("period", "周期 P"), ("step", "step_us_median（trace 下）")):
            print("%s: %s" % (nm, cell([x[key] for x in v])))
    else:
        print("不成立（有効 run が足りない）")

    print("\n== 3. 分割あり（split）の部品別（µs。排他時間。%d run の中央値（min–max））" % ROUNDS)
    if need["split"]:
        v = vals["split"]
        us = med([x["u1"] + x["u2"] for x in v])
        for i, nm in enumerate(PART_NAMES):
            e = [x["excl"][i] for x in v]
            r = [x["raw"][i] for x in v]
            print("%s: 排他 %s／区間の長さ %s／U 比 %.1f%%" % (nm, cell(e), cell(r), 100 * med(e) / us))
        print("U1（cb1 の和）: %s" % cell([x["u1"] for x in v]))
        print("U2（cb2 の和）: %s" % cell([x["u2"] for x in v]))
        print("U = U1 + U2: %s" % cell([x["u1"] + x["u2"] for x in v]))
        print("step_us_median（trace 下）: %s" % cell([x["step"] for x in v]))
    else:
        print("不成立（有効 run が足りない）")

    print("\n== 4. 分割による伸び（分割あり ÷ 分割なし。PROCEDURE.txt の規則 5%）")
    stretch_ok = None
    if need["split"] and need["base"]:
        b, s = vals["base"], vals["split"]
        g1, g2, g = med([x["g1"] for x in b]), med([x["g2"] for x in b]), med([x["g"] for x in b])
        u1, u2 = med([x["u1"] for x in s]), med([x["u2"] for x in s])
        ss, sb = med([x["step"] for x in s]), med([x["step"] for x in b])
        r1, r2, rr = u1 / g1 - 1, u2 / g2 - 1, (u1 + u2) / g - 1
        stretch_ok = abs(r1) <= STRETCH_LIMIT and abs(r2) <= STRETCH_LIMIT
        print("cb1: U1 %.1f ÷ G1 %.1f = %.4f（%+.2f%%）" % (u1, g1, u1 / g1, 100 * r1))
        print("cb2: U2 %.1f ÷ G2 %.1f = %.4f（%+.2f%%）" % (u2, g2, u2 / g2, 100 * r2))
        print("合計: U %.1f ÷ G %.1f = %.4f（%+.2f%%）" % (u1 + u2, g, (u1 + u2) / g, 100 * rr))
        print("step（trace 下）: split %.1f ÷ base %.1f = %.4f（%+.2f%%）" % (ss, sb, ss / sb, 100 * (ss / sb - 1)))
        print("分割の有効条件（|cb1 の伸び| ≤ 5%% かつ |cb2 の伸び| ≤ 5%%）: %s" % (
            "成立（部品別の値を非分割の内訳として使う）" if stretch_ok else "不成立（部品別の値は分割下の参考。割合だけを使う）"))
        print("部品の差の和（U − G）: cb1 %+.1f µs、cb2 %+.1f µs" % (u1 - g1, u2 - g2))
    else:
        print("判定不能")

    print("\n== 5. 融合カーネルの中（xdiag。追加 dispatch %d 回。µs）" % EXTRA_R)
    if need["xdiag"]:
        v = vals["xdiag"]
        ux1, ux2 = med([x["u1c"] for x in v]), med([x["u2c"] for x in v])
        diffs = None
        if need["split"]:
            s = vals["split"]
            us1, us2 = med([x["u1"] for x in s]), med([x["u2"] for x in s])
            print("制御（追加 dispatch のない組だけ）の U1: xdiag %.1f vs split %.1f（%+.2f%%）、U2: xdiag %.1f vs split %.1f（%+.2f%%）" % (
                ux1, us1, 100 * (ux1 / us1 - 1), ux2, us2, 100 * (ux2 / us2 - 1)))
            diffs = (ux1 / us1 - 1, ux2 / us2 - 1)
        note = control_note(diffs)
        print("制御の有効条件（U1・U2 とも差 5%% 以内）: %s" % (note or "成立"))
        per_run = {}
        for ix, modes, whole in ((IX_FWD, FWD_MODES, "融合順伝播"), (IX_BWD, BWD_MODES, "融合逆伝播")):
            ctl = [x["modes"][(ix, "")][0] for x in v]
            print("%s 全体（追加なしの step の排他時間）: %s" % (whole, cell(ctl)))
            for m in modes:
                t = [(x["modes"][(ix, m)][0] - x["modes"][(ix, "")][0]) / EXTRA_R for x in v]
                nn = [x["modes"][(ix, m)][1] for x in v]
                per_run[(ix, m)] = t
                print("  %s: 1 回あたり %s（追加あり %s の cb／step 数 min %d）" % (
                    m, alone_cell([t], note), cell([x["modes"][(ix, m)][0] for x in v]), min(nn)))
        f = [per_run[(IX_FWD, m)] for m in FWD_MODES]
        fw = [x["modes"][(IX_FWD, "")][0] for x in v]
        print_sum("枝 3 本の単独の和", f, fw, note)
        dw, dx = per_run[(IX_BWD, "+dw4")], per_run[(IX_BWD, "+dx4")]
        bw = [x["modes"][(IX_BWD, "")][0] for x in v]
        print_sum("dW・db 役 + dX 役の単独の和", [dw, dx], bw, note)
        print("空の dispatch 1 回（直列の固定費）: %s" % alone_cell([per_run[(IX_BWD, "+null4")]], note))
    else:
        print("不成立（有効 run が足りない）")


def print_sum(name, ts, whole, note):
    c = alone_cell(ts, note)
    ratio = "判定不能" if c == "判定不能" else "%.3f" % (med([sum(a) for a in zip(*ts)]) / med(whole))
    print("%s %s ÷ 全体 %s = %s" % (name, c, cell(whole), ratio))


def control_note(diffs):
    """制御と split の差（比 − 1）の判定。不成立・判定不能なら、単独の時間に付ける注記を返す（PROCEDURE.txt 4.）。"""
    if diffs is None:
        return "参考（制御を確認できない）"
    return "" if all(abs(d) <= GATE_LIMIT for d in diffs) else "参考（制御の不一致）"


def alone_cell(ts, note):
    """単独の時間の表示。中央値が 0 以下のものを含めば「判定不能」。ts は系列（run ごとの値）のリストで、和を表示する。"""
    if any(med(t) <= 0 for t in ts):
        return "判定不能"
    return cell([sum(a) for a in zip(*ts)]) + note


def self_test():
    # 排他時間: 2 個目が 1 個目と部分的に重なる。
    g = [(1, [(0, 100)], "a"), (2, [(50, 150)], "b"), (3, [(300, 340)], "c")]
    e, r = exclusive_all(g)
    assert e == [100, 50, 40], e
    assert r == [100, 100, 40], r
    cbs = [(i, [(i * 10, i * 10 + 5)], l) for i, l in enumerate(["x", "a", "b", "a", "b"])]
    gs, why = groups(cbs, ["a", "b"], 2)
    assert gs is not None and [c[0] for c in gs[0]] == [1, 2], why
    gs, why = groups(cbs, ["a", "b"], 3)
    assert gs is None
    cbs2 = [(0, [(0, 5)], "a+dw4"), (1, [(10, 15)], "b")]
    gs, _ = groups(cbs2, ["a", "b"], 1)
    assert gs is not None
    assert base_label("conv_pool_multi_backward+null4") == "conv_pool_multi_backward"
    assert control_note((0.05, -0.05)) == "" and control_note((0.051, 0.0)) == "参考（制御の不一致）"
    assert control_note(None) == "参考（制御を確認できない）"
    assert alone_cell([[1.0, 2.0, 3.0]], "") == cell([1.0, 2.0, 3.0])
    assert alone_cell([[1.0, 2.0, 3.0]], "参考（制御の不一致）").endswith("参考（制御の不一致）")
    assert alone_cell([[0.0, 0.0, 1.0]], "") == "判定不能"
    assert alone_cell([[5.0, 5.0, 5.0], [-1.0, -1.0, 2.0]], "") == "判定不能"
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
