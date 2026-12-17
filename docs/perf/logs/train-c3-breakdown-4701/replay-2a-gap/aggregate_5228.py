#!/usr/bin/env python3
"""#5228: 段 2a 再生の 1 step の時間軸（下ろし方 A・B）を集計する。標準ライブラリのみ（python3 -I で動く）。

使い方:
  aggregate_5228.py extract <trace_run_dir>...   xctrace export の XML（4 表）から cbg.tsv.gz（cb ごとの 1 行）を書く
  aggregate_5228.py aggregate <replay-2a-gap ディレクトリ>   steps/・trace/ を集計して標準出力へ
  aggregate_5228.py self-test                      固定ケースの確認

規則は PROCEDURE.txt が正（時計の合わせ方・区間の定義・有効条件）。判定は丸め前の µs で行い、表示だけを丸める。
時計: ホストの区間の境界は stamps.tsv（`Instant`、run 内の同一時計）、GPU 側は trace の時刻。cb の encoder の終了時刻
（trace）を、その直後のホストの境界（s4・s10）へ合わせて run ごとに 1 つのずれ O を決める（80 個の推定の中央値）。
"""
import gzip
import json
import os
import statistics as st
import sys
import xml.etree.ElementTree as ET

MAX_XML_BYTES = 256 * 1024 * 1024
PROCS = ("stamp.bin", "base.bin", "c3_train_breakdown")
FALLBACK_OK = {"state_not_imported": 1}
GEMM = "gemm_weight_and_bias_grad"
FWD_B = "embed_conv_pool_multi_forward"
NSTAMP = 16
TOL_US = 2.0  # 別の時計をまたぐ区間の負値の許容（アンカーの揺れ）
ANCHOR_TOL_US = 5.0  # アンカー推定の中央値からの許容幅
MIN_STEPS_OK = 36  # trace の run で残す step の最少数（40 のうち）
PERIOD_TOL = 0.05
ROUNDS = [1, 2, 3, 4, 5]
LOW = ["a", "b"]
ALLOW_SPLIT = False  # 感度確認だけ True（GPU 行が 2 つに割れた cb を許す。sensitivity 節）

# 区間の名前（表の行）。gap1 は cb1 の GPU 終了 → cb2 の GPU 開始、gap0 は cb2 の GPU 終了 → 次 step の cb1 の GPU 開始。
GAP1 = [
    ("g1_notify", "cb1 の GPU 終了 → 完了通知"),
    ("g1_wake", "完了通知 → 待ち 1 の復帰"),
    ("g1_dl", "host_phase: 読み出し（download_many）"),
    ("g1_ce", "host_phase: ホストの CE・勾配"),
    ("g1_upl", "host_phase: 入力の書き込み（dlogits・bias 勾配）"),
    ("g1_encbw", "cb2 の encode: 逆伝播"),
    ("g1_encupd", "cb2 の encode: 予備・更新・後処理"),
    ("g1_start", "cb2 の encode 後 → GPU 開始（commit を含む）"),
]
GAP0 = [
    ("g0_notify", "cb2 の GPU 終了 → 完了通知"),
    ("g0_wake", "完了通知 → 待ち 2 の復帰"),
    ("g0_dl", "check_after_wait2: 読み出し"),
    ("g0_chk", "check_after_wait2: 非有限の検査"),
    ("g0_commit", "commit_adamw"),
    ("g0_between", "step の終わり → 次 step の入口（stamp 書き込み・バッチ準備を含む）"),
    ("g0_begin", "入力の検査（begin）"),
    ("g0_prep", "AdamW 準備・dropout マスク"),
    ("g0_upl", "入力のアップロード"),
    ("g0_enc1", "cb1 の encode"),
    ("g0_start", "cb1 の encode 後 → GPU 開始（commit を含む）"),
]
COARSE = [
    ("c1_notify", "gap1: GPU 終了 → 完了通知"),
    ("c1_host", "gap1: 完了通知 → cb2 の encoder 作成（ホスト処理）"),
    ("c1_enc", "gap1: cb2 の encoder 時間"),
    ("c1_start", "gap1: encoder 終了 → GPU 開始"),
    ("c0_notify", "gap0: GPU 終了 → 完了通知"),
    ("c0_host", "gap0: 完了通知 → 次 cb1 の encoder 作成（ホスト処理）"),
    ("c0_enc", "gap0: cb1 の encoder 時間"),
    ("c0_start", "gap0: encoder 終了 → GPU 開始"),
]
TOTALS = [("G1", "cb1 の GPU 時間"), ("G2", "cb2 の GPU 時間"), ("gap1", "gap1（cb1 と cb2 の間の GPU の空き）"),
          ("gap0", "gap0（cb2 の後〜次 step の cb1 の前の GPU の空き）"), ("gap", "空き合計 gap0 + gap1"),
          ("P", "周期（cb1 の GPU 開始の間隔）")]
HOST_ONLY = [
    ("h_begin", "入力の検査", 0, 1), ("h_prep", "AdamW 準備・dropout マスク", 1, 2), ("h_upl", "入力のアップロード", 2, 3),
    ("h_enc1", "cb1 の encode", 3, 4), ("h_wait1", "待ち 1（commit・GPU・完了待ち）", 4, 5),
    ("h_dl1", "読み出し（host_phase）", 5, 6), ("h_ce", "CE・勾配（host_phase）", 6, 7),
    ("h_upl2", "書き込み（host_phase）", 7, 8), ("h_encbw", "cb2 encode 逆伝播", 8, 9),
    ("h_encupd", "cb2 encode 更新", 9, 10), ("h_wait2", "待ち 2（commit・GPU・完了待ち）", 10, 11),
    ("h_dl2", "check 読み出し", 11, 12), ("h_chk", "check 検査", 12, 13), ("h_commit", "commit_adamw", 13, 14),
    ("h_tail", "run の戻り", 14, 15),
]


# ---------------------------------------------------------------- extract
def read_xml_table(path):
    with gzip.open(path, "rb") as f:
        data = f.read(MAX_XML_BYTES + 1)
    if len(data) > MAX_XML_BYTES:
        raise ValueError("xml too large: " + path)
    if b"<!doctype" in data[:65536].lower() or b"<!entity" in data.lower():
        raise ValueError("DOCTYPE/ENTITY is not allowed: " + path)
    root = ET.fromstring(data)
    ids = {e.attrib["id"]: e for e in root.iter() if "id" in e.attrib}
    schema = root.find(".//schema")
    if schema is None:
        raise ValueError("no schema: " + path)
    mn = [m.text for m in schema.iter("mnemonic")]
    rows = []
    for r in root.iter("row"):
        cells = [ids[c.attrib["ref"]] if "ref" in c.attrib else c for c in r]
        if len(cells) != len(mn):
            raise ValueError("column count mismatch: " + path)
        rows.append(dict(zip(mn, cells)))
    return rows


def num(el):
    return int(el.text) if el is not None and el.tag != "sentinel" and el.text else None


def fmt(el):
    if el is None or el.tag == "sentinel":
        return None
    return el.attrib.get("fmt") or el.text


def proc_ok(r):
    p = fmt(r.get("process")) or ""
    return any(p.startswith(x) for x in PROCS)


def extract(run):
    t = {}
    for name in ("metal-application-command-buffer-submissions", "metal-application-encoders-list",
                 "metal-gpu-intervals", "metal-command-buffer-completed"):
        t[name] = read_xml_table(os.path.join(run, name + ".xml.gz"))
    sub = {num(r["cmdbuffer-id"]): r for r in t["metal-application-command-buffer-submissions"] if proc_ok(r)}
    enc = {}
    for r in t["metal-application-encoders-list"]:
        if proc_ok(r):
            enc.setdefault(num(r["cmdbuffer-id"]), []).append(r)
    gpu = {}
    for r in t["metal-gpu-intervals"]:
        if proc_ok(r):
            gpu.setdefault(num(r["cmdbuffer-id"]), []).append(r)
    comp = {num(r["cmdbuffer-id"]): r for r in t["metal-command-buffer-completed"]}
    out = []
    for cid in sorted(sub):
        if cid not in enc or cid not in gpu or cid not in comp:
            continue
        s = sub[cid]
        es = sorted(enc[cid], key=lambda r: num(r["start"]))
        gs = sorted(gpu[cid], key=lambda r: num(r["start"]))
        lab = fmt(es[0].get("encoder-label")) or "-"
        if any(ch in lab for ch in "\t\n/ "):
            lab = "-"
        enc_s = num(es[0]["start"])
        enc_e = max(num(r["start"]) + num(r["duration"]) for r in es)
        g_s = num(gs[0]["start"])
        g_e = max(num(r["start"]) + num(r["duration"]) for r in gs)
        out.append((num(s["start"]), num(s["duration"]), enc_s, enc_e - enc_s, len(es), lab, g_s, g_e - g_s,
                    num(gs[0]["start-latency"]), num(comp[cid]["timestamp"]), len(gs)))
    out.sort()
    with gzip.open(os.path.join(run, "cbg.tsv.gz"), "wt") as f:
        f.write("sub_start_ns\tsub_dur_ns\tenc_start_ns\tenc_dur_ns\tn_enc\tlabel\tgpu_start_ns\tgpu_dur_ns\t"
                "start_latency_ns\tcompleted_ns\tn_gpu_rows\n")
        for row in out:
            f.write("\t".join(str(x) for x in row) + "\n")
    print("extract %s cbs=%d" % (os.path.basename(run), len(out)))


# ---------------------------------------------------------------- 読み込み
def read_cbg(path):
    cbs = []
    with gzip.open(path, "rt") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            cbs.append({"sub_s": int(p[0]), "sub_d": int(p[1]), "enc_s": int(p[2]), "enc_d": int(p[3]),
                        "n_enc": int(p[4]), "label": p[5], "g_s": int(p[6]), "g_d": int(p[7]),
                        "lat": int(p[8]), "comp": int(p[9]), "n_gpu": int(p[10])})
    return cbs


def read_stamps(path):
    rows = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) != NSTAMP + 1:
                raise ValueError("bad stamp row")
            rows.append([int(x) for x in p[1:]])
    return rows


def read_step(path):
    last = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                rec = json.loads(line)
                if rec.get("kind", "step") == "step":
                    last = rec
    return last


def loss_close(a, b):
    d = abs(a - b)
    return d < 1e-5 or d / max(abs(a), abs(b), 1e-30) < 1e-3


def jsonl_ok(p, arm_low, steps):
    """hard 条件（jsonl）。違反の文字列の一覧（空なら成立）。"""
    bad = []
    if p is None:
        return ["jsonl なし"]
    if p.get("all_finite") is not True:
        bad.append("all_finite")
    if p.get("pad_row_zero") is not True:
        bad.append("pad_row_zero")
    if p.get("steps") != steps:
        bad.append("steps")
    if p.get("replay") != "on" or p.get("replay_applied_steps") != steps or p.get("replay_eager_steps") != 0:
        bad.append("replay 適用")
    for k in ("replay_waits_per_step_min", "replay_waits_per_step_max", "replay_batches_per_step_min",
              "replay_batches_per_step_max"):
        if p.get(k) != 2:
            bad.append(k)
    if p.get("replay_steps_diverged") != 0 or p.get("replay_shadows_mismatched") != 0:
        bad.append("diverged/shadow")
    if p.get("replay_fallbacks") != FALLBACK_OK:
        bad.append("fallbacks")
    if arm_low == "b" and p.get("replay_lowering") != "b":
        bad.append("replay_lowering=b なし")
    if arm_low == "a" and "replay_lowering" in p:
        bad.append("A なのに replay_lowering あり")
    return bad


# ---------------------------------------------------------------- 1 run の step ごとの区間
def cut_pairs(cbs, low, n):
    """末尾の n 組（cb1・cb2）を切り出す。戻り値 (pairs, 理由)。"""
    end = len(cbs)
    while end > 0 and cbs[end - 1]["label"] != GEMM:
        end -= 1
    if end < 2 * n:
        return None, "cb が足りない（%d）" % end
    sel = cbs[end - 2 * n:end]
    pairs = [(sel[2 * i], sel[2 * i + 1]) for i in range(n)]
    first = set()
    for c1, c2 in pairs:
        if c2["label"] != GEMM:
            return None, "cb2 のラベル不一致（%s）" % c2["label"]
        if c1["label"] == GEMM and low == "b":
            return None, "cb1 のラベル不一致（%s）" % c1["label"]
        if low == "a" and c1["label"] == FWD_B:
            return None, "A の cb1 が B のラベル（%s）" % c1["label"]
        if low == "b" and c1["label"] != FWD_B:
            return None, "B の cb1 のラベル不一致（%s）" % c1["label"]
        first.add(c1["label"])
        if c1["n_enc"] != 1 or c2["n_enc"] != 1 or (not ALLOW_SPLIT and (c1["n_gpu"] != 1 or c2["n_gpu"] != 1)):
            return None, "cb あたりの encoder・GPU 行が 1 でない"
    if len(first) != 1:
        return None, "cb1 のラベルが複数（%s）" % sorted(first)
    return pairs, ""


def anchor(pairs, rows):
    """encoder の終了（trace）とホストの境界 s4（cb1）・s10（cb2）から、trace 時刻 = O + ホスト時刻 の O を推定する。"""
    est = []
    for (c1, c2), s in zip(pairs, rows):
        est.append((c1["enc_s"] + c1["enc_d"] - s[4], c2["enc_s"] + c2["enc_d"] - s[10]))
    flat = [x for e in est for x in e]
    o = st.median(flat)
    ok = [abs(e[0] - o) <= ANCHOR_TOL_US * 1000 and abs(e[1] - o) <= ANCHOR_TOL_US * 1000 for e in est]
    return o, est, ok


def step_values(c1, c2, c1n, s, sn, o, stamped):
    """step 1 つ分の区間（µs）。sn・c1n が None なら gap0 は出さない。順序の違反は第 2 戻り値の文字列の一覧。"""
    us = 1000.0
    g1e = c1["g_s"] + c1["g_d"]
    g2e = c2["g_s"] + c2["g_d"]
    v, bad = {}, []
    v["G1"], v["G2"] = c1["g_d"] / us, c2["g_d"] / us
    v["G12"] = v["G1"] + v["G2"]
    v["gap1"] = (c2["g_s"] - g1e) / us
    v["c1_notify"] = (c1["comp"] - g1e) / us
    v["c1_host"] = (c2["enc_s"] - c1["comp"]) / us
    v["c1_enc"] = c2["enc_d"] / us
    v["c1_start"] = (c2["g_s"] - c2["enc_s"] - c2["enc_d"]) / us
    if stamped:
        t = lambda x: (x + o)
        v["g1_notify"] = v["c1_notify"]
        v["g1_wake"] = (t(s[5]) - c1["comp"]) / us
        v["g1_dl"] = (s[6] - s[5]) / us
        v["g1_ce"] = (s[7] - s[6]) / us
        v["g1_upl"] = (s[8] - s[7]) / us
        v["g1_encbw"] = (s[9] - s[8]) / us
        v["g1_encupd"] = (s[10] - s[9]) / us
        v["g1_start"] = (c2["g_s"] - t(s[10])) / us
        for k in ("g1_wake", "g1_start"):
            if v[k] < -TOL_US:
                bad.append(k)
    for k in ("c1_notify", "c1_host", "c1_enc", "c1_start"):
        if v[k] < -TOL_US:
            bad.append(k)
    if c1n is not None:
        v["gap0"] = (c1n["g_s"] - g2e) / us
        v["P"] = (c1n["g_s"] - c1["g_s"]) / us
        v["gap"] = v["gap0"] + v["gap1"]
        v["c0_notify"] = (c2["comp"] - g2e) / us
        v["c0_host"] = (c1n["enc_s"] - c2["comp"]) / us
        v["c0_enc"] = c1n["enc_d"] / us
        v["c0_start"] = (c1n["g_s"] - c1n["enc_s"] - c1n["enc_d"]) / us
        for k in ("c0_notify", "c0_host", "c0_enc", "c0_start"):
            if v[k] < -TOL_US:
                bad.append(k)
        if stamped and sn is not None:
            t = lambda x: (x + o)
            v["g0_notify"] = v["c0_notify"]
            v["g0_wake"] = (t(s[11]) - c2["comp"]) / us
            v["g0_dl"] = (s[12] - s[11]) / us
            v["g0_chk"] = (s[13] - s[12]) / us
            v["g0_commit"] = (s[14] - s[13]) / us
            v["g0_between"] = (sn[0] - s[14]) / us
            v["g0_begin"] = (sn[1] - sn[0]) / us
            v["g0_prep"] = (sn[2] - sn[1]) / us
            v["g0_upl"] = (sn[3] - sn[2]) / us
            v["g0_enc1"] = (sn[4] - sn[3]) / us
            v["g0_start"] = (c1n["g_s"] - t(sn[4])) / us
            for k in ("g0_wake", "g0_start"):
                if v[k] < -TOL_US:
                    bad.append(k)
            v["r_post"] = sum(v[k] for k in ("g0_notify", "g0_wake", "g0_dl", "g0_chk", "g0_commit"))
            v["r_pre"] = v["gap0"] - v["r_post"]
            # cb の境界の固定的な遅れ（cb1・cb2 の 2 回ぶん）。和は step ごとに取ってから中央値にする
            v["notify2"] = v["g1_notify"] + v["g0_notify"]
            v["wake2"] = v["g1_wake"] + v["g0_wake"]
            v["start2"] = v["g1_start"] + v["g0_start"]
            v["fix"] = v["notify2"] + v["wake2"] + v["start2"]
            # 区間の和が空きに一致すること（全体の恒等式。時計のずれに依らず成立する）
            if abs(sum(v[k] for k, _ in GAP0) - v["gap0"]) > 0.5:
                bad.append("gap0 閉じない")
    if stamped:
        if abs(sum(v[k] for k, _ in GAP1) - v["gap1"]) > 0.5:
            bad.append("gap1 閉じない")
    return v, bad


def trace_run(run_dir, low, stamped, jsonl_steps=40):
    """trace の run 1 本。戻り値 dict（valid・reasons・med: 区間ごとの step 中央値・n_steps・anchor・period_vs_jsonl）。"""
    out = {"valid": False, "reasons": [], "med": {}, "n_steps": 0}
    jp = read_step(os.path.join(run_dir, "example.jsonl"))
    out["jsonl"] = jp
    bad = jsonl_ok(jp, low, jsonl_steps)
    if bad:
        out["reasons"] += bad
        return out
    cbs = read_cbg(os.path.join(run_dir, "cbg.tsv.gz"))
    pairs, why = cut_pairs(cbs, low, jsonl_steps)
    if pairs is None:
        out["reasons"].append(why)
        return out
    rows = None
    o = 0.0
    oks = [True] * jsonl_steps
    if stamped:
        rows = read_stamps(os.path.join(run_dir, "stamps.tsv"))
        if len(rows) != jsonl_steps + 9:
            out["reasons"].append("stamp 行数 %d（期待 %d）" % (len(rows), jsonl_steps + 9))
            return out
        rows = rows[-jsonl_steps:]
        o, est, oks = anchor(pairs, rows)
        e1 = st.median(e[0] for e in est)
        e2 = st.median(e[1] for e in est)
        out["anchor"] = {"O1_minus_O2_us": (e1 - e2) / 1000.0,
                         "max_dev_us": max(max(abs(e[0] - o), abs(e[1] - o)) for e in est) / 1000.0,
                         "n_outside": oks.count(False)}
        if abs(e1 - e2) > 2000:
            out["reasons"].append("アンカーの cb1・cb2 の差 %.1f µs" % ((e1 - e2) / 1000.0))
            return out
    vals = []
    nviol = 0
    for i in range(jsonl_steps):
        c1, c2 = pairs[i]
        c1n = pairs[i + 1][0] if i + 1 < jsonl_steps else None
        s = rows[i] if stamped else None
        sn = rows[i + 1] if stamped and i + 1 < jsonl_steps else None
        v, bad = step_values(c1, c2, c1n, s, sn, o, stamped)
        if bad or not oks[i]:
            nviol += 1
            continue
        vals.append(v)
    out["n_steps"] = len(vals)
    out["n_excluded"] = nviol
    if len(vals) < MIN_STEPS_OK:
        out["reasons"].append("有効な step が %d（%d 未満）" % (len(vals), MIN_STEPS_OK))
        return out
    keys = set()
    for v in vals:
        keys |= set(v)
    out["med"] = {k: st.median(v[k] for v in vals if k in v) for k in keys}
    per = out["med"].get("P")
    jm = jp["step_us_median"]
    out["period_vs_jsonl"] = per / jm - 1.0
    if abs(per / jm - 1.0) > PERIOD_TOL:
        out["reasons"].append("周期と step_us_median の差 %.1f%%" % (100 * (per / jm - 1.0)))
        return out
    out["valid"] = True
    return out


def sec9_step(prev, s):
    """section 9 の 1 step（前 step の S15 → この step の S15）の合計区間（µs）。和は境界時刻から直接取る。"""
    us = 1000.0
    v = {"pre": (s[4] - prev[15]) / us, "mid": (s[10] - s[5]) / us, "post": (s[15] - s[11]) / us,
         "w1": (s[5] - s[4]) / us, "w2": (s[11] - s[10]) / us, "wall": (s[15] - prev[15]) / us,
         "cand_mid": (s[8] - s[5]) / us, "cand_prep": (s[3] - prev[15]) / us,
         "cand_enc": ((s[4] - s[3]) + (s[10] - s[8])) / us}
    v["host"] = v["pre"] + v["mid"] + v["post"]
    v["w12"] = v["w1"] + v["w2"]
    return v


def host_only_run(path_stamps, path_jsonl, steps, low):
    """trace なしの stamp の run。host の区間の中央値（µs）と待ち・step 間。low は期待する下ろし方（hard 条件の検査に使う）。"""
    p = read_step(path_jsonl)
    bad = jsonl_ok(p, low, steps)
    out = {"valid": False, "reasons": list(bad), "med": {}, "jsonl": p}
    if bad:
        return out
    rows = read_stamps(path_stamps)
    if len(rows) != steps + 9:
        out["reasons"].append("stamp 行数 %d（期待 %d）" % (len(rows), steps + 9))
        return out
    rows = rows[-steps:]
    d = {k: [] for k, *_ in HOST_ONLY}
    d["h_between"] = []
    for i, s in enumerate(rows):
        for k, _, a, b in HOST_ONLY:
            d[k].append((s[b] - s[a]) / 1000.0)
        if i + 1 < steps:
            d["h_between"].append((rows[i + 1][0] - s[15]) / 1000.0)
    out["med"] = {k: st.median(v) for k, v in d.items()}
    s9 = [sec9_step(rows[i - 1], rows[i]) for i in range(1, steps)]
    out["sec9"] = {k: st.median(v[k] for v in s9) for k in s9[0]}
    out["valid"] = True
    return out


# ---------------------------------------------------------------- 全体
def rng(xs):
    return "%.1f〜%.1f" % (min(xs), max(xs))


MIN_RUNS = 3  # 有効な run がこれ未満の経路・区間は「不成立」（PROCEDURE 4.）


def med(xs):
    """有効な run の中央値。MIN_RUNS 未満なら None（不成立。差・派生値へも伝播させる）。"""
    return st.median(xs) if len(xs) >= MIN_RUNS else None


def cell(xs):
    m = med(xs)
    return "%.1f [%s]" % (m, rng(xs)) if m is not None else "不成立（n=%d）" % len(xs)


def diff(hi, lo):
    """中央値の差 hi − lo の表示。どちらかが不成立なら「不成立」。"""
    a, b = med(hi), med(lo)
    return "%+.1f" % (a - b) if a is not None and b is not None else "不成立"


def aggregate(root):
    steps_dir = os.path.join(root, "steps")
    trace_dir = os.path.join(root, "trace")
    print("# aggregate_5228 の出力（値は µs。中央値 [min〜max]。run 内は step の中央値、表は有効な run の中央値）")
    res = {}
    # 1. step 時間（trace なし 4 種）
    step_arms = ["plain-a", "plain-b", "stamp-a", "stamp-b"]
    stepv = {a: [] for a in step_arms}
    hard_fail = []
    loss_first = {}
    for r in ROUNDS:
        for arm in step_arms:
            p = os.path.join(steps_dir, "r%d-%s.jsonl" % (r, arm))
            if not os.path.exists(p):
                hard_fail.append("欠け %s r%d" % (arm, r))
                continue
            low = arm[-1]
            if arm.startswith("stamp"):
                h = host_only_run(os.path.join(steps_dir, "r%d-%s.stamps.tsv" % (r, arm)), p, 60, low)
                res[("h", arm, r)] = h
                bad = h["reasons"]
                jp = h["jsonl"]
            else:
                jp = read_step(p)
                bad = jsonl_ok(jp, low, 60)
            if bad:
                hard_fail.append("%s r%d: %s" % (arm, r, ",".join(bad)))
                continue
            stepv[arm].append(jp["step_us_median"])
            loss_first.setdefault(r, {})[arm] = jp["loss_first"]
    print("\n## 1. step 時間 step_us_median（trace なし。60 step・5 round）")
    for a in step_arms:
        print("%-8s n=%d  %s" % (a, len(stepv[a]), cell(stepv[a])))
    for low in LOW:
        pl, sp = med(stepv["plain-" + low]), med(stepv["stamp-" + low])
        if pl is not None and sp is not None:
            print("パッチの影響 %s: stamp/plain − 1 = %+.2f%%（5%% 超なら PROCEDURE の規則どおり記録）" %
                  (low.upper(), 100 * (sp / pl - 1)))
        else:
            print("パッチの影響 %s: 不成立（有効な run が %d 未満）" % (low.upper(), MIN_RUNS))
    for r in ROUNDS:
        d = loss_first.get(r, {})
        vals = list(d.values())
        if len(vals) == 4 and not all(loss_close(vals[0], x) for x in vals[1:]):
            hard_fail.append("loss_first 不一致 r%d: %s" % (r, d))
    # 2. trace の run
    print("\n## 2. trace の run（40 step。有効条件は PROCEDURE）")
    runs = {}
    for kind, stamped in (("tbase", False), ("tstamp", True)):
        for low in LOW:
            arm = "%s-%s" % (kind, low)
            runs[arm] = []
            for r in ROUNDS:
                d = os.path.join(trace_dir, "%s-r%d" % (arm, r))
                if not os.path.isdir(d):
                    print("欠け: %s r%d" % (arm, r))
                    continue
                t = trace_run(d, low, stamped)
                t["round"] = r
                runs[arm].append(t)
                an = t.get("anchor")
                print("%-9s r%d valid=%s steps=%d excl=%d period_vs_jsonl=%s step_us=%s anchor=%s %s" % (
                    arm, r, t["valid"], t["n_steps"], t.get("n_excluded", -1),
                    "%.2f%%" % (100 * t["period_vs_jsonl"]) if "period_vs_jsonl" in t else "-",
                    t["jsonl"]["step_us_median"] if t["jsonl"] else "-",
                    "dev=%.2fµs out=%d O1-O2=%.2fµs" % (an["max_dev_us"], an["n_outside"], an["O1_minus_O2_us"]) if an else "-",
                    ";".join(t["reasons"])))
                if t["jsonl"] and t["valid"]:
                    loss_first.setdefault(r, {})[arm] = t["jsonl"]["loss_first"]
    for r in ROUNDS:
        d = loss_first.get(r, {})
        for low in LOW:
            xs = [v for k, v in d.items() if k.endswith("-" + low)]
            if xs and not all(loss_close(xs[0], x) for x in xs[1:]):
                hard_fail.append("loss_first 不一致（経路 %s）r%d" % (low, r))
    for arm in runs:
        sus = [t["jsonl"]["step_us_median"] for t in runs[arm] if t["jsonl"] and t["valid"]]
        print("%-9s step_us_median（trace 下）n=%d  %s" % (arm, len(sus), cell(sus)))

    def table(title, defs, arms, diffs):
        """diffs: [(見出し, hi の列番号, lo の列番号)]。差は列の中央値の hi − lo。"""
        print("\n## %s" % title)
        head = "%-10s %-46s" % ("key", "区間") + "".join(" | %-24s" % a for a in arms)
        print(head + "".join(" | %s" % d[0] for d in diffs))
        for k, name in defs:
            xss = [[t["med"][k] for t in runs[a] if t["valid"] and k in t["med"]] for a in arms]
            ds = [diff(xss[hi], xss[lo]) for _, hi, lo in diffs]
            print("%-10s %-46s" % (k, name) + "".join(" | %-24s" % cell(xs) for xs in xss) +
                  "".join(" | " + d for d in ds))

    ba = [("B−A 中央値", 1, 0)]
    regions = [("G12", "G1 + G2（step ごとの和）"),
               ("r_pre", "cb1 の前（S14 以降の準備・encode・commit。gap0 の後半）"), ("gap1", "cb1 と cb2 の間（gap1）"),
               ("r_post", "cb2 の後（完了通知・待ちの復帰・検査。gap0 の前半）"),
               ("notify2", "完了通知の遅れ 2 回ぶん（g1_notify + g0_notify）"),
               ("wake2", "待ちの復帰 2 回ぶん（g1_wake + g0_wake）"),
               ("start2", "encode 後 → GPU 開始 2 回ぶん（g1_start + g0_start）"),
               ("fix", "cb の境界の固定的な遅れ（上の 3 行の和）")]
    print("\n（合計区間〔G12・gap・r_pre・r_post・notify2・wake2・start2・fix〕は step ごとに和を取ってから run 内中央値→run 間中央値）")
    table("3. 合計（tstamp。µs）", TOTALS + regions, ["tstamp-a", "tstamp-b"], ba)
    table("4. gap1 の内訳（tstamp。cb1 の GPU 終了 → cb2 の GPU 開始）", GAP1, ["tstamp-a", "tstamp-b"], ba)
    table("5. gap0 の内訳（tstamp。cb2 の GPU 終了 → 次 step の cb1 の GPU 開始）", GAP0, ["tstamp-a", "tstamp-b"], ba)
    table("6. trace だけで切る粗い内訳（stamp なしの tbase と tstamp を並べる。パッチの影響の確認）", COARSE + TOTALS,
          ["tbase-a", "tstamp-a", "tbase-b", "tstamp-b"],
          [("tstamp−tbase A 中央値", 1, 0), ("tstamp−tbase B 中央値", 3, 2)])
    # 7. host のみ
    print("\n## 7. ホスト区間（stamp、trace あり／なし。run 内は step の中央値）")
    ho = {}
    for low in LOW:
        for r in ROUNDS:
            h = res.get(("h", "stamp-" + low, r))
            if h and h["valid"]:
                ho.setdefault("stamp-" + low, []).append(h)
    names = [(k, n) for k, n, _, _ in HOST_ONLY] + [("h_between", "step の終わり（run の戻り後）→ 次 step の入口")]
    print("%-10s %-40s" % ("key", "区間") + "".join(" | %-22s" % x for x in ("stamp-a(trace なし)", "stamp-b(trace なし)")) + " | trace 下 A | trace 下 B")
    tr_key = {"h_begin": "g0_begin", "h_prep": "g0_prep", "h_upl": None, "h_enc1": "g0_enc1", "h_dl1": "g1_dl", "h_ce": "g1_ce",
              "h_upl2": "g1_upl", "h_encbw": "g1_encbw", "h_encupd": "g1_encupd", "h_dl2": "g0_dl", "h_chk": "g0_chk",
              "h_commit": "g0_commit", "h_between": "g0_between"}
    for k, n in names:
        cols = []
        for low in LOW:
            xs = [h["med"][k] for h in ho.get("stamp-" + low, []) if k in h["med"]]
            cols.append(cell(xs))
        tcols = []
        tk = tr_key.get(k)
        for low in LOW:
            xs = [t["med"][tk] for t in runs["tstamp-" + low] if t["valid"] and tk in t["med"]] if tk else []
            tcols.append(cell(xs) if tk else "-")
        print("%-10s %-40s" % (k, n) + "".join(" | %-22s" % c for c in cols) + " | " + " | ".join(tcols))
    # 9. trace なしの内訳（計測後に足した追加の集計。判定規則ではない。PROCEDURE の実施記録を参照）
    print("\n## 9. trace なしの run だけで切った空き（stamp-a・stamp-b。wall = 境界の和、G は tstamp の trace の中央値）")
    print("区分: cb1 の前のホスト = 前 step の S15→この step の S4（stamp の書き込み・バッチ準備〜cb1 の encode）、")
    print("cb1 と cb2 の間のホスト = S5→S10、cb2 の後のホスト = S11→S15（run の戻りを含む）。1 step = 前 step の S15→S15（60 step のうち 59 個）")
    print("待ちの上乗せ = （待ち − その cb の G）。待ち = S4→S5（cb1）・S10→S11（cb2）。空き = ホスト + 待ちの上乗せ = wall − (G1 + G2)")
    print("合計区間は step ごとに境界時刻から取り、run 内中央値→run 間中央値。G は tstamp の G1・G2・G12（step ごとの和）の run 間中央値で定数")
    nt = {}
    for low in LOW:
        hs = ho.get("stamp-" + low, [])
        tr = [t for t in runs["tstamp-" + low] if t["valid"]]
        G1 = med([t["med"]["G1"] for t in tr])
        G2 = med([t["med"]["G2"] for t in tr])
        G12 = med([t["med"]["G12"] for t in tr])
        rows = {}
        for h in hs:
            m = h["sec9"]
            d = {k: m[k] for k in ("pre", "mid", "post", "host", "wall", "cand_mid", "cand_prep", "cand_enc")}
            # G が不成立なら上乗せ・空きも不成立（行に値を入れない）
            if G1 is not None and G2 is not None and G12 is not None:
                d["ov1"] = m["w1"] - G1
                d["ov2"] = m["w2"] - G2
                d["ov"] = m["w12"] - G12
                d["gap"] = m["wall"] - G12
            for k, v in d.items():
                rows.setdefault(k, []).append(v)
        nt[low] = rows
    labels = [("pre", "cb1 の前のホスト"), ("mid", "cb1 と cb2 の間のホスト"), ("post", "cb2 の後のホスト"), ("host", "ホスト合計"),
              ("ov1", "待ち 1 の上乗せ（待ち 1 − G1）"), ("ov2", "待ち 2 の上乗せ（待ち 2 − G2）"),
              ("ov", "待ちの上乗せ合計（待ち 1 + 待ち 2 − G12）"), ("gap", "空き（wall − G12 = ホスト + 上乗せ）"),
              ("wall", "wall（前 step の S15→S15）"),
              ("cand_mid", "候補用: 読み出し・CE・書き込み（S5→S8）"),
              ("cand_prep", "候補用: step 間・検査・準備・アップロード（前 S15→S3）"),
              ("cand_enc", "候補用: encode の和（S3→S4 + S8→S10）")]
    print("%-9s %-40s | %-24s | %-24s | B−A 中央値" % ("key", "区間", "stamp-a", "stamp-b"))
    for k, n in labels:
        a = nt.get("a", {}).get(k, [])
        b = nt.get("b", {}).get(k, [])
        print("%-9s %-40s | %-24s | %-24s | %s" % (k, n, cell(a), cell(b), diff(b, a)))
    for low in LOW:
        pl = med(stepv.get("plain-" + low, []))
        g12 = med([t["med"]["G12"] for t in runs.get("tstamp-" + low, []) if t["valid"]])
        if pl is not None and g12 is not None:
            print("参考 %s: plain の step_us_median − G12（§38 流）= %.1f µs（G12 = %.1f）" % (low.upper(), pl - g12, g12))
        else:
            print("参考 %s: 不成立（有効な run が %d 未満）" % (low.upper(), MIN_RUNS))
    print("\n## 10. hard 条件の不成立")
    print("\n".join(hard_fail) if hard_fail else "なし")


# ---------------------------------------------------------------- self-test
def self_test():
    # 1 step ぶんの固定ケース。ホストの時刻（ns）は O=1000 だけずらした trace 時刻にある。
    O = 1000
    c1 = {"sub_s": 0, "sub_d": 40000, "enc_s": 2000, "enc_d": 30000, "n_enc": 1, "label": FWD_B, "g_s": 140000,
          "g_d": 2000000, "lat": 0, "comp": 2260000, "n_gpu": 1}
    c2 = {"sub_s": 0, "sub_d": 0, "enc_s": 2300000, "enc_d": 80000, "n_enc": 1, "label": GEMM, "g_s": 2480000,
          "g_d": 2600000, "lat": 0, "comp": 5200000, "n_gpu": 1}
    c1n = dict(c1, enc_s=c1["enc_s"] + 5400000, g_s=c1["g_s"] + 5400000, comp=c1["comp"] + 5400000)
    # ホスト時刻 s0..s15（ns）= trace 時刻 − O
    s = [-100000, -60000, -20000, -14000, 32000 - O + O, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    s[4] = c1["enc_s"] + c1["enc_d"] - O
    s[5] = 2265000 - O
    s[6] = s[5] + 3000
    s[7] = s[6] + 7000
    s[8] = c2["enc_s"] - O
    s[9] = s[8] + 40000
    s[10] = c2["enc_s"] + c2["enc_d"] - O
    s[11] = 5210000 - O
    s[12] = s[11] + 30000
    s[13] = s[12] + 20000
    s[14] = s[13] + 300
    s[15] = s[14] + 100
    sn = [x + 5400000 for x in s]
    v, bad = step_values(c1, c2, c1n, s, sn, O, True)
    assert not bad, bad
    assert abs(v["gap1"] - (2480000 - 2140000) / 1000.0) < 1e-9
    assert abs(sum(v[k] for k, _ in GAP1) - v["gap1"]) < 1e-6
    assert abs(sum(v[k] for k, _ in GAP0) - v["gap0"]) < 1e-6
    assert abs(v["g1_wake"] - 5.0) < 1e-9 and abs(v["g1_notify"] - 120.0) < 1e-9
    assert abs(v["c1_host"] - (2300000 - 2260000) / 1000.0) < 1e-9
    # 順序の違反（待ちの復帰が完了通知より前）を検出する
    s_bad = list(s)
    s_bad[5] = 2200000 - O
    _, bad = step_values(c1, c2, c1n, s_bad, sn, O, True)
    assert "g1_wake" in bad
    # アンカー: 1 step だけ 20 µs ずれたものは対象外になる
    pairs = [(c1, c2)] * 2
    rows = [s, list(s)]
    rows[1][4] += 20000
    o, est, ok = anchor(pairs, rows)
    assert ok.count(False) == 1 or ok == [True, False] or ok == [False, True], ok
    # 切り出し
    cbs = [dict(c1, label="x"), c1, c2, c1, c2, dict(c1, label="y")]
    pr, why = cut_pairs(cbs, "b", 2)
    assert pr is not None, why
    pr, why = cut_pairs([dict(c1, label="x"), c2, c1, c2], "b", 2)
    assert pr is None
    # 合計区間は step ごとの和: wall = ホスト + 待ち、和の中央値は中央値の和と一般に異なる
    prev = [x - 5400000 for x in s]
    q = sec9_step(prev, s)
    assert abs(q["host"] + q["w12"] - q["wall"]) < 1e-9 and abs(q["wall"] - 5400.0) < 1e-9
    xs, ys = [1.0, 2.0, 9.0], [9.0, 2.0, 1.0]
    assert st.median([x + y for x, y in zip(xs, ys)]) != st.median(xs) + st.median(ys)
    # 有効な run が 3 未満は不成立で、差にも伝播する
    assert med([1.0, 2.0]) is None and med([1.0, 2.0, 3.0]) == 2.0
    assert cell([1.0, 2.0]).startswith("不成立") and diff([1.0, 2.0], [1.0, 2.0, 3.0]) == "不成立"
    # 下ろし方の hard 条件
    ok = {"all_finite": True, "pad_row_zero": True, "steps": 60, "replay": "on", "replay_applied_steps": 60,
          "replay_eager_steps": 0, "replay_waits_per_step_min": 2, "replay_waits_per_step_max": 2,
          "replay_batches_per_step_min": 2, "replay_batches_per_step_max": 2, "replay_steps_diverged": 0,
          "replay_shadows_mismatched": 0, "replay_fallbacks": dict(FALLBACK_OK)}
    assert jsonl_ok(ok, "a", 60) == [] and jsonl_ok(ok, "b", 60) != []
    assert jsonl_ok(dict(ok, replay_lowering="b"), "b", 60) == [] and jsonl_ok(dict(ok, replay_lowering="b"), "a", 60) != []
    print("self-test ok")


def sensitivity(root):
    """取り直しで捨てた trace（trace-discarded/）を、GPU 行の割れを許して集計する（捨てた判断の影響の確認。判定規則ではない）。"""
    global ALLOW_SPLIT
    ALLOW_SPLIT = True
    base = os.path.join(root, "trace-discarded")
    for name in sorted(os.listdir(base)):
        d = os.path.join(base, name)
        arm = name.rsplit("-r", 1)[0]
        low = arm[-1]
        t = trace_run(d, low, arm.startswith("tstamp"))
        cbs = read_cbg(os.path.join(d, "cbg.tsv.gz"))
        split = [(i, c["label"], c["n_gpu"]) for i, c in enumerate(cbs) if c["n_gpu"] != 1]
        m = t["med"]
        print("%-26s valid=%s 割れた cb=%s G1=%.1f G2=%.1f gap1=%.1f gap0=%.1f gap=%.1f P=%.1f %s" % (
            name, t["valid"], split, m.get("G1", float("nan")), m.get("G2", float("nan")), m.get("gap1", float("nan")),
            m.get("gap0", float("nan")), m.get("gap", float("nan")), m.get("P", float("nan")), ";".join(t["reasons"])))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "sensitivity":
        sensitivity(sys.argv[2])
    elif len(sys.argv) >= 3 and sys.argv[1] == "extract":
        for d in sys.argv[2:]:
            extract(d)
    elif len(sys.argv) == 3 and sys.argv[1] == "aggregate":
        aggregate(sys.argv[2])
    elif sys.argv[1:] == ["self-test"]:
        self_test()
    else:
        print(__doc__)
        sys.exit(2)
