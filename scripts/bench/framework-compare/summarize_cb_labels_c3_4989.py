#!/usr/bin/env python3
"""イシュー #4989: ラベル付き Metal System Trace から C3 学習 1 step の cb ラベルを読み、対応表の照合と A/B 判定を行う。

- extract <run_dir>... : metal-application-encoders-list.xml.gz から cb_labels.tsv.gz を書く。
  cb.tsv.gz（#4972 の extract の出力）と同じ行順・同じ行数でなければ失敗する。
- labels <warmup> name=dir,dir... : 位置ごとのラベルの最頻値・一致率を期待列と照合する（name に add／fill を含める）。
- checks <warmup> <run_dir>... : run ごとの finite・pad0・loss_first・step 数・周期の jsonl との差を出す。
- ab <warmup> <run_dir>... : run 名 <mode>-<A|B>-r<round>-<a|b> から ABBA の判定を出す。
- 標準ライブラリのみ。XML の安全策と step 区切りは summarize_gpu_trace_c3_4972 を使う。
"""
import collections
import gzip
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_gpu_trace_c3_4972 as B  # noqa: E402
from checksum_contract import CHECKSUM_ABS_TOL, CHECKSUM_REL_TOL  # noqa: E402

LABEL_TABLE = "metal-application-encoders-list"
CB_LABEL_COL = "cmdbuffer-label"
ENC_LABEL_COL = "encoder-label"
IM, DS, GS = "im2col_resident", "dispatch_sync", "gemm_bias_act_strided"
# EXPECTED_LABELS.txt の期待列（位置 0 から）。
EXPECTED = {
    "add": [IM, IM, IM, DS, DS, IM, DS, IM, DS, IM, DS, DS, DS, DS, GS, GS],
    "fill": [IM] * 3 + [DS, DS, IM] + [DS] * 3 + [IM] + [DS] * 3 + [IM] + [DS] * 3 + [DS] * 3 + [GS] * 2,
}
WALL_DIFF_MAX = 0.05
MIN_ROUNDS = 3
RUN_RE = re.compile(r"^(add|fill)-([AB])-r(\d+)-([ab])$")


def text(el):
    if el is None or el.tag == "sentinel":
        return ""
    return (el.text or "").strip()


def extract(run):
    """cb.tsv.gz と同じ順の cb_labels.tsv.gz を書き、行数を返す。"""
    sub = B.read_xml_table(os.path.join(run, "metal-application-command-buffer-submissions.xml.gz"))
    gpu = B.read_xml_table(os.path.join(run, "metal-gpu-intervals.xml.gz"))
    comp = B.read_xml_table(os.path.join(run, "metal-command-buffer-completed.xml.gz"))
    enc = B.read_xml_table(os.path.join(run, LABEL_TABLE + ".xml.gz"))
    g = {r["cmdbuffer-id"].text for r in gpu}
    c = {r["cmdbuffer-id"].text for r in comp}
    by_cb = collections.defaultdict(list)
    for r in enc:
        by_cb[r["cmdbuffer-id"].text].append((B.num(r["start"]) or 0, text(r[CB_LABEL_COL]), text(r[ENC_LABEL_COL])))
    rows = []
    for r in sub:
        cid = r["cmdbuffer-id"].text
        if cid in g and cid in c:
            rows.append((B.num(r["start"]), B.num(r["duration"]), cid))
    rows.sort()
    cbs = B.read_tsv(os.path.join(run, "cb.tsv.gz"), lambda p: tuple(int(x) for x in p))
    if len(cbs) != len(rows) or any(cb[0] != r[0] for cb, r in zip(cbs, rows)):
        raise ValueError("cb.tsv.gz and label rows differ: " + run)
    with gzip.open(os.path.join(run, "cb_labels.tsv.gz"), "wt") as f:
        f.write("sub_start_ns\tcb_label\tenc_label\tn_enc\n")
        for start, _, cid in rows:
            es = sorted(by_cb.get(cid, []))
            cl, el = (es[0][1], es[0][2]) if es else ("", "")
            f.write("%d\t%s\t%s\t%d\n" % (start, cl, el, len(es)))
    return len(rows)


def load_labels(run):
    return B.read_tsv(os.path.join(run, "cb_labels.tsv.gz"), lambda p: (int(p[0]), p[1], p[2], int(p[3])))


def step_label_columns(run, warmup, mode):
    """warmup を除く intact step（checks・ab と同じ step_metrics・intact）のうち、cb 数が期待列と一致するもののラベル列の一覧。"""
    cbs, main, _ = B.load_run(run)
    labs = load_labels(run)
    if len(labs) != len(cbs):
        raise ValueError("label rows differ from cb rows: " + run)
    steps, tail_start = B.segment_steps(cbs)
    nxt = cbs[tail_start][0] if tail_start < len(cbs) else None
    m_all = B.step_metrics(cbs, main, steps, nxt, warmup)
    n = len(EXPECTED[mode])
    out = []
    for x in (B.intact(m_all) if m_all else []):
        a, b = x["span"]
        if b - a == n:
            out.append([labs[i][1] for i in range(a, b)])
    return out


def position_verdict(exp, p):
    nb = [exp[i] for i in (p - 1, p + 1) if 0 <= i < len(exp)]
    return "判別不能" if exp[p] in nb else "確定"


def cmd_labels(groups, warmup):
    for g in groups:
        name, dirs = g.split("=", 1)
        mode = "fill" if "fill" in name else "add"
        exp = EXPECTED[mode]
        cols = []
        for d in dirs.split(","):
            cols += step_label_columns(d, warmup, mode)
        if not cols:
            raise SystemExit("no intact steps: " + name)
        print("### %s（intact step %d 個・期待列の長さ %d）" % (name, len(cols), len(exp)))
        print("| 位置 | 期待 | 最頻値 | 一致率 | 判定 |\n| --- | --- | --- | --- | --- |")
        ok_all = True
        for p in range(len(exp)):
            cnt = collections.Counter(c[p] for c in cols)
            top, k = cnt.most_common(1)[0]
            rate = 100.0 * k / len(cols)
            if top != exp[p]:
                v = "不一致"
                ok_all = False
            else:
                v = "一致・" + position_verdict(exp, p)
            print("| %d | %s | %s | %.1f%% | %s |" % (p, exp[p], top, rate, v))
        print("ラベル列全体が期待列と一致した step: %d／%d。位置ごとの最頻値の列は期待列と%s。\n" % (
            sum(1 for c in cols if c == exp), len(cols), "一致" if ok_all else "不一致"))


def run_meta(run, warmup):
    s = B.summarize_run(run, warmup)
    _, _, meta = B.load_run(run)
    return s, meta


def loss_close(a, b):
    d = abs(a - b)
    return d < CHECKSUM_ABS_TOL or d / max(abs(a), abs(b), 1e-30) < CHECKSUM_REL_TOL


def cmd_checks(runs, warmup):
    losses = []
    bad = False
    for r in runs:
        s, m = run_meta(r, warmup)
        j = m.get("step_us_median")
        diff = (s["wall"] / 1000.0 - j) / j
        ok = (m.get("all_finite") is True and m.get("pad_row_zero") is True
              and s["steps_found"] == s["steps_executed"] and abs(diff) <= WALL_DIFF_MAX)
        bad = bad or not ok
        losses.append(m["loss_first"])
        print("%s\tfinite=%s pad0=%s loss0=%s found=%d/%d intact=%d wall=%.2fms jsonl=%.2fms diff=%+.1f%% gpu=%.2f%s" % (
            os.path.basename(r), m.get("all_finite"), m.get("pad_row_zero"), m["loss_first"], s["steps_found"],
            s["steps_executed"], s["steps_measured"], s["wall"] / 1e6, j / 1e3, 100 * diff, s["busy"] / 1e6,
            "" if ok else "  NG"))
    same = all(loss_close(losses[0], x) for x in losses)
    exact = len(set(losses)) == 1
    print("loss_first: 複合判定で全 run 一致=%s・完全一致=%s・範囲 %s〜%s" % (same, exact, min(losses), max(losses)))
    return 1 if bad or not same else 0


def check_design(runs):
    """PROCEDURE.txt の構成（各 mode で ABBA・round ごとに A の a／b と B の a／b が 1 本ずつ・round 3 以上）を検証する。満たさなければ判定を中止する。"""
    seen = collections.defaultdict(set)
    for r in runs:
        name = os.path.basename(r.rstrip("/"))
        mt = RUN_RE.match(name)
        if not mt:
            raise SystemExit("bad run name: " + r)
        key = (mt.group(1), mt.group(2), int(mt.group(3)), mt.group(4))
        if key[1:] in {k[1:] for k in seen[key[0]]}:
            raise SystemExit("duplicate run: " + name)
        seen[key[0]].add(key)
    if not seen:
        raise SystemExit("no runs")
    for mode, keys in sorted(seen.items()):
        rounds = {k[2] for k in keys}
        if len(rounds) < MIN_ROUNDS:
            raise SystemExit("%s: round が %d 個（%d 以上が必要）" % (mode, len(rounds), MIN_ROUNDS))
        for rnd in rounds:
            have = {(k[1], k[3]) for k in keys if k[2] == rnd}
            if have != {(a, s) for a in "AB" for s in "ab"}:
                raise SystemExit("%s round %d: A/B の a/b が揃っていない: %s" % (mode, rnd, sorted(have)))


def judge(runs, warmup):
    """mode ごと・指標ごとの (D, S, 収まる, round 符号) の一覧。"""
    vals = collections.defaultdict(lambda: collections.defaultdict(list))
    check_design(runs)
    for r in runs:
        mt = RUN_RE.match(os.path.basename(r.rstrip("/")))
        mode, arm, rnd = mt.group(1), mt.group(2), int(mt.group(3))
        s = B.summarize_run(r, warmup)
        for k in ("wall", "busy"):
            vals[(mode, k)][(arm, rnd)].append(s[k])
    out = []
    for (mode, k), d in sorted(vals.items()):
        arm_vals = {a: [v for (aa, _), vs in d.items() if aa == a for v in vs] for a in "AB"}
        diff = statistics.median(arm_vals["B"]) - statistics.median(arm_vals["A"])
        rounds = sorted({r for (_, r) in d})
        rv = {a: [statistics.median(d[(a, r)]) for r in rounds] for a in "AB"}
        spread = max(max(rv[a]) - min(rv[a]) for a in "AB")
        signs = {(rv["B"][i] - rv["A"][i]) > 0 for i in range(len(rounds))}
        out.append((mode, k, diff, spread, abs(diff) <= spread, len(signs) == 1, len(arm_vals["A"]), len(arm_vals["B"]),
                    statistics.median(arm_vals["A"]), statistics.median(arm_vals["B"])))
    return out


def cmd_ab(runs, warmup):
    print("mode\t指標\tA 中央値 µs\tB 中央値 µs\tD=B-A µs\tS(round 間) µs\t判定\t符号一致(参考)\trun 数 A/B")
    moved = False
    for mode, k, d, s, fits, same, na, nb, ma, mb in judge(runs, warmup):
        moved = moved or not fits
        print("%s\t%s\t%.1f\t%.1f\t%+.1f\t%.1f\t%s\t%s\t%d/%d" % (
            mode, "周期" if k == "wall" else "GPU 稼働", ma / 1e3, mb / 1e3, d / 1e3, s / 1e3,
            "収まる" if fits else "収まらない", same, na, nb))
    if moved:
        print("収まらない指標あり: ラベルを計測用の切り替えの後ろへ移す必要がある。")
    return 0


def main(argv):
    if len(argv) >= 3 and argv[1] == "extract":
        for r in argv[2:]:
            print(r, extract(r))
        return 0
    if len(argv) >= 4 and argv[1] == "labels":
        cmd_labels(argv[3:], int(argv[2]))
        return 0
    if len(argv) >= 4 and argv[1] == "checks":
        return cmd_checks(argv[3:], int(argv[2]))
    if len(argv) >= 4 and argv[1] == "ab":
        return cmd_ab(argv[3:], int(argv[2]))
    print("usage: extract <run>... | labels <warmup> name=dir,... | checks <warmup> <run>... | ab <warmup> <run>...",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
