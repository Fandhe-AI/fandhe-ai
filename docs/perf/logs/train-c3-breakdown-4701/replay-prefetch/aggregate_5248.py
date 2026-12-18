#!/usr/bin/env python3
"""#5248: 再生（下ろし方 B）の次 step の準備の前倒し（--replay-prefetch off|l1|l2）の 3 腕を集計する。
標準ライブラリのみ（python3 -I で動く）。型は ../replay-encode-nonfinite/aggregate_5235.py（#5235・#5238）。

使い方:
  aggregate_5248.py extract <trace_run_dir>...   xctrace export の XML（4 表）から cbg.tsv.gz（cb ごとの 1 行）を書く
  aggregate_5248.py aggregate <このディレクトリ>   steps/・trace/ を集計して標準出力へ
  aggregate_5248.py self-test                      固定ケースの確認

規則は PROCEDURE.txt が正。判定は plain の step 時間だけで行い（Δ と S_pair）、trace・stamp の値は記述だけに使う。
判定は丸め前の µs で行い、表示だけを丸める。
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
NSTAMP = 17  # 境界 S0〜S16
NDUR = 4  # 積算の列: pf_total・pf_fp・fp_match・check_inputs（ns）
TOL_US = 2.0  # trace の区間の負値の許容
MIN_STEPS_OK = 36  # trace の run で残す step の最少数（40 のうち）
PERIOD_TOL = 0.05
ROUNDS = [1, 2, 3, 4, 5]
MIN_RUNS = 3  # 有効な run がこれ未満の腕・区間は「不成立」
STEPS_PLAIN = 60
STEPS_TRACE = 40
WARMUP = 10
WARMUP_ROWS = 9  # stamps.tsv は warmup 10 のうち step 0（記録＝eager）を除く 9 行が計測 step の前に付く

# 腕（--replay-prefetch の値）。
ARMS = ["off", "l1", "l2"]

# 判定の対（PROCEDURE.txt 3.）。Δ = med(hi) − med(lo)。正なら lo の腕が短い。
PAIRS = [
    ("主 off−l1", "off", "l1"),
    ("主 off−l2", "off", "l2"),
]
RECORD_PAIRS = [("記録 l1−l2", "l1", "l2")]

# trace の区間（step ごと。µs）
TRACE_KEYS = [
    ("G1", "cb1 の GPU 時間"), ("G2", "cb2 の GPU 時間"), ("G", "GPU 稼働 G = G1 + G2"),
    ("gap1", "gap1（cb1 と cb2 の間の空き）"), ("gap0", "gap0（cb2 の後〜次 cb1 の前の空き）"),
    ("gap", "空き合計 gap0 + gap1"), ("P", "周期（cb1 の GPU 開始の間隔）"),
    ("enc1", "cb1 の encoder 時間（encoders-list の duration）"), ("enc2", "cb2 の encoder 時間"),
    ("enc", "encoder 時間の和 enc1 + enc2"),
    ("c1_notify", "gap1: GPU 終了 → 完了通知"), ("c1_host", "gap1: 完了通知 → cb2 の encoder 作成（ホスト処理）"),
    ("c1_start", "gap1: encoder 終了 → GPU 開始"),
    ("c0_notify", "gap0: GPU 終了 → 完了通知"), ("c0_host", "gap0: 完了通知 → 次 cb1 の encoder 作成（ホスト処理）"),
    ("c0_start", "gap0: encoder 終了 → GPU 開始"),
]
# ホストの区間（stamps.tsv の境界の差。µs）。境界の番号は PROCEDURE.txt 2.
HOST = [
    ("h_begin", "S0→S1 入口の照合と入力の検査（先読みの突き合わせか check_inputs）", 0, 1),
    ("h_adamw", "S1→S2 AdamW 準備（prepare_adamw）", 1, 2),
    ("h_mask", "S2→S3 dropout マスク", 2, 3),
    ("h_upl", "S3→S4 入力のアップロード（フラグの 0 書きを含む）", 3, 4),
    ("h_enc1", "S4→S5 cb1 の encode（検査部品の encode を含む）", 4, 5),
    ("h_wait1", "S5→S6 待ち 1（commit・GPU・完了待ち）", 5, 6),
    ("h_dl1", "S6→S7 host_phase の読み出し", 6, 7), ("h_ce", "S7→S8 CE・勾配", 7, 8),
    ("h_upl2", "S8→S9 入力の書き込み", 8, 9), ("h_encbw", "S9→S10 cb2 の encode 逆伝播", 9, 10),
    ("h_encupd", "S10→S11 cb2 の encode 更新・後処理（検査部品を含む）", 10, 11),
    ("h_early", "S11→S12 cb2 の早期投入（submit_device_work。off は 0 付近）", 11, 12),
    ("h_overlap", "S12→S13 submit の戻り→finish の入口（GPU 実行中のホストの仕事。off は 0 付近）", 12, 13),
    ("h_wait2", "S13→S14 待ち 2（commit〔off〕・GPU・完了待ち）", 13, 14),
    ("h_chk2", "S14→S15 待ち 2 後の読み出し＋検査", 14, 15),
    ("h_commit", "S15→S16 commit_adamw", 15, 16),
]
# 合計（step ごとに和を取ってから中央値）
HOST_SUMS = [
    ("cand_enc", "encode の区間 S4→S5 + S9→S11（cb1・逆伝播・更新）", [(4, 5), (9, 11)]),
    ("to_w2", "cb2 の encode の終わり→待ち 2 の復帰 S11→S14（投入・重ねた仕事・残りの待ち）", [(11, 14)]),
    ("host_total", "ホスト処理の合計（wall − 待ち 1 − 待ち 2 S13→S14）", None),
    ("host_exposed", "GPU と重ならないホスト処理（wall − 待ち 1 − S11→S14）", None),
    ("caller", "呼び出し側（前 step の S16 → この step の S0。バッチ準備・seed・集計・set 層）", None),
    ("wall", "前 step の S16 → この step の S16", None),
]
# 積算の列（stamps.tsv の 18〜21 列目。µs）。pf_* は次の step のための先読みで、この step の窓の中で行う。
DURS = [
    ("pf_total", "先読み（stage_input）の合計（l1・l2 のみ。GPU 実行中）"),
    ("pf_fp", "うち指紋の作成（Fingerprint::of）"),
    ("fp_match", "入口の指紋の突き合わせ（fp.matches。先読みが使われたときだけ）"),
    ("ci", "入口の check_inputs（先読みが使われなかったとき）"),
]


# ---------------------------------------------------------------- extract（aggregate_5228.py と同じ）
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
    """stamps.tsv.gz（gzip -n）を読む。1 行 = 通し番号 + 境界 NSTAMP 個 + 積算 NDUR 個（ns）。"""
    rows = []
    with gzip.open(path, "rt") as f:
        for line in f:
            p = line.split()
            if len(p) != 1 + NSTAMP + NDUR:
                raise ValueError("bad stamp row")
            rows.append([int(x) for x in p[1:]])
    return rows


def read_step(path):
    last = None
    if not os.path.exists(path):
        return None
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


def prefetch_expect(steps):
    """l1・l2 の置き場の使用回数（warmup 込みの累積。PROCEDURE.txt 4.）。
    総 step = warmup + steps。先頭 1 step は記録（eager）で、置き場を載せるのは再生 step のうち最後を除く。"""
    n = WARMUP + steps
    return n - 2


VERIFY_STEPS = 60


def verify_ok(p, arm):
    """先行確認（--verify-replay 60）の最終行。違反の一覧（空なら成立）。
    置き場の期待値: 毎 step の export・import が置き場を捨てるので、staged は 2(n−2)・hits は n−2・
    discarded は {"export": n−2}（n = 60）。off は replay_prefetch のキーなし。"""
    if p is None:
        return ["jsonl なし"]
    n = VERIFY_STEPS
    bad = []
    if p.get("kind") != "verify_replay" or p.get("pass") is not True:
        bad.append("pass")
    if p.get("mismatch_elems") != 0 or p.get("replayed_steps") != n - 1 or p.get("all_finite") is not True:
        bad.append("mismatch/replayed")
    if p.get("replay_lowering") != "b" or p.get("replay_nonfinite") != "gpu" or "replay_encode" in p:
        bad.append("lowering・既定の表示")
    if arm == "off":
        if any(k.startswith("replay_prefetch") for k in p):
            bad.append("off に replay_prefetch のキー")
    elif (p.get("replay_prefetch") != arm or p.get("replay_prefetch_staged") != 2 * (n - 2)
          or p.get("replay_prefetch_hits") != n - 2 or p.get("replay_prefetch_discarded") != {"export": n - 2}):
        bad.append("置き場の使用回数")
    return bad


def read_last(path):
    last = None
    if not os.path.exists(path):
        return None
    with open(path) as f:
        for line in f:
            if line.strip().startswith("{"):
                last = json.loads(line)
    return last


def jsonl_ok(p, arm, steps):
    """hard 条件（jsonl）。違反の文字列の一覧（空なら成立）。arm は off・l1・l2。"""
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
    if p.get("replay_lowering") != "b":
        bad.append("replay_lowering=b なし")
    # 既定の確認: encode は lean（replay_encode のキーなし）・非有限検査は GPU（replay_nonfinite=gpu）。
    if "replay_encode" in p:
        bad.append("replay_encode のキーがある（既定は lean）")
    if p.get("replay_nonfinite") != "gpu":
        bad.append("replay_nonfinite=gpu なし（既定は GPU）")
    pk = [k for k in p if k.startswith("replay_prefetch")]
    if arm == "off":
        if pk:
            bad.append("off なのに replay_prefetch のキーがある")
    else:
        e = prefetch_expect(steps)
        if p.get("replay_prefetch") != arm:
            bad.append("replay_prefetch が腕と不一致")
        if p.get("replay_prefetch_staged") != e or p.get("replay_prefetch_hits") != e:
            bad.append("置き場の使用回数 staged・hits が %d でない" % e)
        if p.get("replay_prefetch_discarded") != {}:
            bad.append("置き場の破棄が 0 でない")
    return bad


# ---------------------------------------------------------------- trace の run
def cut_pairs(cbs, n):
    """末尾の n 組（cb1・cb2）を切り出す。最後の GEMM ラベルの cb を終わりとする。戻り値 (pairs, 理由)。"""
    end = len(cbs)
    while end > 0 and cbs[end - 1]["label"] != GEMM:
        end -= 1
    if end < 2 * n:
        return None, "cb が足りない（%d）" % end
    sel = cbs[end - 2 * n:end]
    pairs = [(sel[2 * i], sel[2 * i + 1]) for i in range(n)]
    for c1, c2 in pairs:
        if c2["label"] != GEMM:
            return None, "cb2 のラベル不一致（%s）" % c2["label"]
        if c1["label"] != FWD_B:
            return None, "cb1 のラベル不一致（%s）" % c1["label"]
        if c1["n_enc"] != 1 or c2["n_enc"] != 1 or c1["n_gpu"] != 1 or c2["n_gpu"] != 1:
            return None, "cb あたりの encoder・GPU 行が 1 でない"
    return pairs, ""


def step_values(c1, c2, c1n):
    """trace の 1 step（µs）。c1n（次 step の cb1）が None なら gap0 系は出さない。負値の違反は第 2 戻り値。"""
    us = 1000.0
    g1e = c1["g_s"] + c1["g_d"]
    g2e = c2["g_s"] + c2["g_d"]
    v, bad = {}, []
    v["G1"], v["G2"] = c1["g_d"] / us, c2["g_d"] / us
    v["G"] = v["G1"] + v["G2"]
    v["enc1"], v["enc2"] = c1["enc_d"] / us, c2["enc_d"] / us
    v["enc"] = v["enc1"] + v["enc2"]
    v["gap1"] = (c2["g_s"] - g1e) / us
    v["c1_notify"] = (c1["comp"] - g1e) / us
    v["c1_host"] = (c2["enc_s"] - c1["comp"]) / us
    v["c1_start"] = (c2["g_s"] - c2["enc_s"] - c2["enc_d"]) / us
    keys = ["gap1", "c1_notify", "c1_host", "c1_start"]
    if c1n is not None:
        v["gap0"] = (c1n["g_s"] - g2e) / us
        v["P"] = (c1n["g_s"] - c1["g_s"]) / us
        v["gap"] = v["gap0"] + v["gap1"]
        v["c0_notify"] = (c2["comp"] - g2e) / us
        v["c0_host"] = (c1n["enc_s"] - c2["comp"]) / us
        v["c0_start"] = (c1n["g_s"] - c1n["enc_s"] - c1n["enc_d"]) / us
        keys += ["gap0", "c0_notify", "c0_host", "c0_start"]
    for k in keys:
        if v[k] < -TOL_US:
            bad.append(k)
    return v, bad


def trace_run(run_dir, arm, steps=STEPS_TRACE):
    """trace の run 1 本（tstamp）。戻り値 dict（valid・reasons・med・host_med・jsonl）。"""
    out = {"valid": False, "reasons": [], "med": {}, "host_med": {}}
    jp = read_step(os.path.join(run_dir, "example.jsonl"))
    out["jsonl"] = jp
    bad = jsonl_ok(jp, arm, steps)
    if bad:
        out["reasons"] += bad
        return out
    p = os.path.join(run_dir, "cbg.tsv.gz")
    if not os.path.exists(p):
        out["reasons"].append("cbg.tsv.gz なし")
        return out
    pairs, why = cut_pairs(read_cbg(p), steps)
    if pairs is None:
        out["reasons"].append(why)
        return out
    vals, nviol = [], 0
    for i in range(steps):
        c1, c2 = pairs[i]
        c1n = pairs[i + 1][0] if i + 1 < steps else None
        v, b = step_values(c1, c2, c1n)
        if b:
            nviol += 1
            continue
        vals.append(v)
    out["n_steps"], out["n_excluded"] = len(vals), nviol
    if len(vals) < MIN_STEPS_OK:
        out["reasons"].append("有効な step が %d（%d 未満）" % (len(vals), MIN_STEPS_OK))
        return out
    out["med"] = {k: st.median(v[k] for v in vals if k in v) for k, _ in TRACE_KEYS}
    per, jm = out["med"]["P"], jp["step_us_median"]
    out["period_vs_jsonl"] = per / jm - 1.0
    if abs(per / jm - 1.0) > PERIOD_TOL:
        out["reasons"].append("周期と step_us_median の差 %.1f%%" % (100 * (per / jm - 1.0)))
        return out
    h = host_values(os.path.join(run_dir, "stamps.tsv.gz"), steps)
    if h["reasons"]:
        out["reasons"] += h["reasons"]
        return out
    out["host_med"] = h["med"]
    out["valid"] = True
    return out


# ---------------------------------------------------------------- stamp（ホストの区間）
ORDER = list(range(NSTAMP))


def host_step(prev, s):
    us = 1000.0
    v = {k: (s[b] - s[a]) / us for k, _, a, b in HOST}
    for k, _, spans in HOST_SUMS:
        if spans is not None:
            v[k] = sum(s[b] - s[a] for a, b in spans) / us
    for i, (k, _) in enumerate(DURS):
        v[k] = s[NSTAMP + i] / us
    if prev is not None:
        v["wall"] = (s[16] - prev[16]) / us
        v["host_total"] = v["wall"] - v["h_wait1"] - v["h_wait2"]
        v["host_exposed"] = v["wall"] - v["h_wait1"] - v["to_w2"]
        v["caller"] = (s[0] - prev[16]) / us
    return v


def host_values(path, steps):
    """stamps.tsv の末尾 steps 行の区間（wall・caller の prev は直前の行）。行数（steps + 9）・境界の順序（ORDER で単調非減少）を確かめる。"""
    out = {"reasons": [], "med": {}}
    if not os.path.exists(path):
        out["reasons"].append("stamps.tsv.gz なし")
        return out
    rows = read_stamps(path)
    if len(rows) != steps + WARMUP_ROWS:
        out["reasons"].append("stamp 行数 %d（期待 %d）" % (len(rows), steps + WARMUP_ROWS))
        return out
    rows = rows[-steps - 1:]  # 先頭は直前（warmup 最後）の行。wall・caller の差の prev にだけ使う
    for s in rows:
        if any(s[ORDER[i]] > s[ORDER[i + 1]] for i in range(len(ORDER) - 1)) or any(x < 0 for x in s):
            out["reasons"].append("stamp の境界の順序が逆")
            return out
    vs = [host_step(rows[i], rows[i + 1]) for i in range(steps)]
    keys = [k for k, *_ in HOST] + [k for k, *_ in HOST_SUMS] + [k for k, _ in DURS]
    out["med"] = {k: st.median(v[k] for v in vs if k in v) for k in keys}
    return out


# ---------------------------------------------------------------- 全体
def rng(xs):
    return "%.1f〜%.1f" % (min(xs), max(xs))


def med(xs):
    """有効な run の中央値。MIN_RUNS 未満なら None（不成立。差へも伝播させる）。"""
    return st.median(xs) if len(xs) >= MIN_RUNS else None


def cell(xs):
    m = med(xs)
    return "%.1f [%s]" % (m, rng(xs)) if m is not None else "不成立（n=%d）" % len(xs)


def judge(hi, lo, blocked=None):
    """Δ = med(hi) − med(lo)、S_pair = max(hi の範囲, lo の範囲)。戻り値 (Δ, S_pair, 判定)。
    blocked（hard 条件の不成立の文字列の一覧）があれば判定不能（PROCEDURE.txt 3.）。"""
    if blocked:
        return None, None, "判定不能（hard 条件の不成立: %s）" % "; ".join(blocked)
    if med(hi) is None or med(lo) is None:
        return None, None, "判定不能（有効な round が %d 未満）" % MIN_RUNS
    d = med(hi) - med(lo)
    s = max(max(hi) - min(hi), max(lo) - min(lo))
    if d > s:
        j = "短縮"
    elif d < -s:
        j = "悪化"
    else:
        j = "差なし"
    return d, s, j


def aggregate(root):
    steps_dir = os.path.join(root, "steps")
    trace_dir = os.path.join(root, "trace")
    print("# aggregate_5248 の出力（値は µs。中央値 [min〜max]。run 内は step の中央値、表は有効な run の中央値）")
    hard_fail = []
    # 判定を止める hard 条件の不成立。腕ごと（jsonl・stamps.tsv の不成立）と round 全体（loss_first 不一致）。
    # trace の質（cb の行数・周期など）の不成立は有効条件で、trace・ホストの記述だけから外す。
    hard_arm = {a: [] for a in ARMS}
    hard_round = {}
    # 先行確認（base・stamp × 3 腕）。不成立の腕は全 round で判定不能にする。
    for kind in ("base", "stamp"):
        for a in ARMS:
            vb = verify_ok(read_last(os.path.join(root, "k", "verify-replay-%s-%s.jsonl" % (kind, a))), a)
            if vb:
                hard_fail.append("verify-replay %s %s: %s" % (kind, a, ",".join(vb)))
                hard_arm[a].append("verify %s r0" % kind)
    plain_r = {a: {} for a in ARMS}
    stamp_r = {a: {} for a in ARMS}
    shost_r = {a: {} for a in ARMS}
    tr_r = {a: {} for a in ARMS}
    loss_first = {}
    for r in ROUNDS:
        for a in ARMS:
            p = os.path.join(steps_dir, "r%d-plain-%s.jsonl" % (r, a))
            jp = read_step(p)
            bad = jsonl_ok(jp, a, STEPS_PLAIN)
            if bad:
                hard_fail.append("plain-%s r%d: %s" % (a, r, ",".join(bad)))
                hard_arm[a].append("plain r%d" % r)
            else:
                plain_r[a][r] = jp["step_us_median"]
                loss_first.setdefault(r, []).append(("plain-" + a, jp["loss_first"]))
            p = os.path.join(steps_dir, "r%d-stamp-%s.jsonl" % (r, a))
            jp = read_step(p)
            bad = jsonl_ok(jp, a, STEPS_PLAIN)
            if not bad:
                h = host_values(os.path.join(steps_dir, "r%d-stamp-%s.stamps.tsv.gz" % (r, a)), STEPS_PLAIN)
                bad = h["reasons"]
            if bad:
                hard_fail.append("stamp-%s r%d: %s" % (a, r, ",".join(bad)))
                hard_arm[a].append("stamp r%d" % r)
            else:
                stamp_r[a][r] = jp["step_us_median"]
                shost_r[a][r] = h["med"]
                loss_first.setdefault(r, []).append(("stamp-" + a, jp["loss_first"]))
            d = os.path.join(trace_dir, "tstamp-%s-r%d" % (a, r))
            if not os.path.isdir(d):
                hard_fail.append("tstamp-%s r%d: 欠け" % (a, r))
                hard_arm[a].append("tstamp r%d 欠け" % r)
                continue
            tj = read_step(os.path.join(d, "example.jsonl"))
            hbad = jsonl_ok(tj, a, STEPS_TRACE) or host_values(os.path.join(d, "stamps.tsv.gz"), STEPS_TRACE)["reasons"]
            if hbad:
                hard_arm[a].append("tstamp r%d" % r)
            else:
                loss_first.setdefault(r, []).append(("tstamp-" + a, tj["loss_first"]))
            t = trace_run(d, a)
            if not t["valid"]:
                hard_fail.append("tstamp-%s r%d: %s" % (a, r, ";".join(t["reasons"])))
                continue
            tr_r[a][r] = t
    for r in ROUNDS:
        vals = loss_first.get(r, [])
        if vals and not all(loss_close(vals[0][1], x) for _, x in vals[1:]):
            hard_fail.append("loss_first 不一致 r%d: %s" % (r, vals))
            hard_round[r] = "loss_first 不一致 r%d" % r
    # hard 条件が不成立の round・腕は有効性から外す（round 全体の不成立は全腕）。
    def valid(a, r):
        return r not in hard_round and not any(x.split()[1] == "r%d" % r for x in hard_arm[a])
    plain = {a: [plain_r[a][r] for r in sorted(plain_r[a]) if valid(a, r)] for a in ARMS}
    plain_r = {a: {r: v for r, v in plain_r[a].items() if valid(a, r)} for a in ARMS}
    stamp = {a: [stamp_r[a][r] for r in sorted(stamp_r[a]) if valid(a, r)] for a in ARMS}
    shost = {a: [shost_r[a][r] for r in sorted(shost_r[a]) if valid(a, r)] for a in ARMS}
    tr = {a: [tr_r[a][r] for r in sorted(tr_r[a]) if valid(a, r)] for a in ARMS}

    def blocked_for(*arms):
        """比較に使う腕の hard 条件の不成立（腕ごと＋round 全体）。"""
        out = ["%s: %s" % (a, ",".join(hard_arm[a])) for a in arms if hard_arm[a]]
        return out + sorted(hard_round.values())

    print("\n## 1. hard 条件・有効条件の不成立")
    print("\n".join(hard_fail) if hard_fail else "なし")

    print("\n## 2. step 時間 step_us_median（plain。trace なし・パッチなし・60 step・5 round）")
    for a in ARMS:
        print("%-12s n=%d  %s   round: %s" % (a, len(plain[a]), cell(plain[a]),
                                             " ".join("r%d=%.1f" % (r, plain_r[a][r]) for r in sorted(plain_r[a]))))

    print("\n## 3. 判定（Δ = med(左) − med(右)。正なら右の腕が短い。S_pair = 2 腕の round の範囲の大きい方）")
    for name, hi, lo in PAIRS:
        d, s, j = judge(plain[hi], plain[lo], blocked_for(hi, lo))
        if d is None:
            print("%s: %s − %s  %s" % (name, hi, lo, j))
        else:
            print("%s: %s − %s  Δ=%+.1f（%s 比 %+.2f%%）S_pair=%.1f  |Δ|/S_pair=%.2f  → %s" % (
                name, hi, lo, d, hi, 100 * d / med(plain[hi]), s, abs(d) / s if s > 0 else float("inf"), j))
    for name, hi, lo in RECORD_PAIRS:
        d, s, j = judge(plain[hi], plain[lo], blocked_for(hi, lo))
        if d is not None:
            print("%s: %s − %s  Δ=%+.1f（%s 比 %+.2f%%）S_pair=%.1f  |Δ|/S_pair=%.2f  → 規則の結果 %s（判定ではなく記録）" % (
                name, hi, lo, d, hi, 100 * d / med(plain[hi]), s, abs(d) / s if s > 0 else float("inf"), j))
        elif blocked_for(hi, lo):
            print("%s: %s − %s  %s" % (name, hi, lo, j))

    print("\n## 4. パッチ・trace の影響（記録。step_us_median の中央値の比）")
    for a in ARMS:
        pl, sp = med(plain[a]), med(stamp[a])
        tt = med([t["jsonl"]["step_us_median"] for t in tr[a]])
        s1 = "%+.2f%%" % (100 * (sp / pl - 1)) if pl and sp else "不成立"
        s2 = "%+.2f%%" % (100 * (tt / pl - 1)) if pl and tt else "不成立"
        print("%-12s stamp/plain − 1 = %s   tstamp/plain − 1 = %s   stamp: %s" % (a, s1, s2, cell(stamp[a])))

    print("\n## 5. trace（tstamp。warmup 10・計測 40 step。run 内は step の中央値）")
    print("%-58s" % "区間" + "".join("%-30s" % a for a in ARMS))
    for k, lab in TRACE_KEYS:
        print("%-58s" % (k + " " + lab)[:58] + "".join("%-30s" % cell([t["med"][k] for t in tr[a]]) for a in ARMS))
    print("\n### 5.1 trace の差（中央値の差。記述だけ）")
    for name, hi, lo in PAIRS + RECORD_PAIRS:
        parts = []
        for k in ("G1", "G2", "G", "gap1", "gap0", "gap", "P", "enc1", "enc2", "enc", "c1_notify", "c1_host",
                  "c0_notify", "c0_host", "c0_start"):
            a, b = med([t["med"][k] for t in tr[hi]]), med([t["med"][k] for t in tr[lo]])
            parts.append("%s %s" % (k, "%+.1f" % (a - b) if a is not None and b is not None else "不成立"))
        print("%s（%s − %s）: %s" % (name, hi, lo, "  ".join(parts)))

    for title, src in (("6. ホストの区間（stamp。trace なし・60 step）", shost),
                       ("7. ホストの区間（tstamp。trace 下・40 step）", {a: [t["host_med"] for t in tr[a]] for a in ARMS})):
        print("\n## " + title)
        print("%-58s" % "区間" + "".join("%-30s" % a for a in ARMS))
        for k, lab, *_ in HOST + HOST_SUMS + [(k, lab) for k, lab in DURS]:
            print("%-58s" % (k + " " + lab)[:58] + "".join("%-30s" % cell([h[k] for h in src[a]]) for a in ARMS))
        print("差（中央値の差。記述だけ）:")
        for name, hi, lo in PAIRS + RECORD_PAIRS:
            parts = []
            for k in ("h_begin", "cand_enc", "h_early", "h_overlap", "h_wait2", "to_w2", "h_chk2", "host_total",
                      "host_exposed", "caller", "h_wait1", "wall"):
                a, b = med([h[k] for h in src[hi]]), med([h[k] for h in src[lo]])
                parts.append("%s %s" % (k, "%+.1f" % (a - b) if a is not None and b is not None else "不成立"))
            print("  %s（%s − %s）: %s" % (name, hi, lo, "  ".join(parts)))


# ---------------------------------------------------------------- self-test
def self_test():
    c1 = {"sub_s": 0, "sub_d": 40000, "enc_s": 2000, "enc_d": 30000, "n_enc": 1, "label": FWD_B, "g_s": 140000,
          "g_d": 2000000, "lat": 0, "comp": 2260000, "n_gpu": 1}
    c2 = {"sub_s": 0, "sub_d": 0, "enc_s": 2300000, "enc_d": 80000, "n_enc": 1, "label": GEMM, "g_s": 2480000,
          "g_d": 2600000, "lat": 0, "comp": 5200000, "n_gpu": 1}
    c1n = dict(c1, enc_s=c1["enc_s"] + 5400000, g_s=c1["g_s"] + 5400000, comp=c1["comp"] + 5400000)
    v, bad = step_values(c1, c2, c1n)
    assert not bad, bad
    assert abs(v["gap1"] - 340.0) < 1e-9 and abs(v["G"] - 4600.0) < 1e-9
    assert abs(v["P"] - (v["G"] + v["gap"])) < 1e-9
    assert abs(v["c1_notify"] + v["c1_host"] + v["enc2"] + v["c1_start"] - v["gap1"]) < 1e-9
    assert abs(v["c0_notify"] + v["c0_host"] + v["enc1"] + v["c0_start"] - v["gap0"]) < 1e-9
    _, bad = step_values(c1, dict(c2, enc_s=2200000), c1n)
    assert "c1_host" in bad
    cbs = [dict(c1, label="x"), c1, c2, c1, c2, dict(c1, label="y")]
    pr, why = cut_pairs(cbs, 2)
    assert pr is not None, why
    assert cut_pairs([dict(c1, label="x"), c2, c1, c2], 2)[0] is None
    assert cut_pairs([c1, dict(c2, n_gpu=2), c1, c2], 2)[0] is None
    # ホストの区間（境界 S0〜S16 と積算 4 列。単位 µs で書いて ns にする）
    s = [0, 10, 20, 30, 40, 50, 100, 110, 120, 130, 140, 150, 160, 170, 220, 230, 235, 3, 2, 4, 0]
    s = [x * 1000 for x in s]
    prev = [x - 300000 for x in s]
    h = host_step(prev, s)
    assert abs(h["cand_enc"] - (10 + 20)) < 1e-9 and abs(h["to_w2"] - 70) < 1e-9
    assert abs(h["h_early"] - 10) < 1e-9 and abs(h["h_overlap"] - 10) < 1e-9 and abs(h["h_wait2"] - 50) < 1e-9
    assert abs(h["wall"] - 300) < 1e-9 and abs(h["host_total"] - (300 - 50 - 50)) < 1e-9
    assert abs(h["host_exposed"] - (300 - 50 - 70)) < 1e-9 and abs(h["caller"] - 65) < 1e-9
    assert abs(h["pf_total"] - 3) < 1e-9 and abs(h["fp_match"] - 4) < 1e-9 and abs(h["ci"]) < 1e-9
    assert not any(s[ORDER[i]] > s[ORDER[i + 1]] for i in range(len(ORDER) - 1))
    # stamps.tsv.gz の読み込み・行数・順序
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        pth = os.path.join(td, "stamps.tsv.gz")
        def write(rows):
            with gzip.open(pth, "wt") as f:
                for n, r in enumerate(rows):
                    f.write("\t".join(str(x) for x in [n] + r) + "\n")
        base = [x * 1000 for x in [0, 10, 20, 30, 40, 50, 100, 110, 120, 130, 140, 150, 160, 170, 220, 230, 235]] + [0, 0, 0, 0]
        rows = [[v + 300000 * i if k < NSTAMP else v for k, v in enumerate(base)] for i in range(12)]
        write(rows)
        r = host_values(pth, 3)
        assert r["reasons"] == [] and abs(r["med"]["wall"] - 300) < 1e-9, r
        assert host_values(pth, 4)["reasons"] != []  # 行数 12 ≠ 4 + 9
        bad = [list(x) for x in rows]
        bad[11][3], bad[11][4] = bad[11][4], bad[11][3] + 1  # S3 > S4
        write(bad)
        assert host_values(pth, 3)["reasons"] != []
        assert host_values(os.path.join(td, "none.gz"), 3)["reasons"] != []
    # 判定
    assert judge([10.0, 11.0, 12.0, 13.0, 14.0], [1.0, 2.0, 3.0, 4.0, 5.0])[2] == "短縮"
    assert judge([1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 11.0, 12.0, 13.0, 14.0])[2] == "悪化"
    assert judge([1.0, 2.0, 3.0, 4.0, 9.0], [0.0, 1.0, 2.0, 3.0, 4.0])[2] == "差なし"
    assert judge([1.0, 2.0], [1.0, 2.0, 3.0])[2].startswith("判定不能")
    assert judge([10.0, 11.0, 12.0, 13.0, 14.0], [1.0, 2.0, 3.0, 4.0, 5.0], ["x"])[2].startswith("判定不能")
    assert med([1.0, 2.0]) is None and cell([1.0, 2.0]).startswith("不成立")
    # 腕の表示と置き場の使用回数の hard 条件
    ok = {"all_finite": True, "pad_row_zero": True, "steps": 60, "replay": "on", "replay_applied_steps": 60,
          "replay_eager_steps": 0, "replay_waits_per_step_min": 2, "replay_waits_per_step_max": 2,
          "replay_batches_per_step_min": 2, "replay_batches_per_step_max": 2, "replay_steps_diverged": 0,
          "replay_shadows_mismatched": 0, "replay_fallbacks": dict(FALLBACK_OK), "replay_lowering": "b",
          "replay_nonfinite": "gpu"}
    assert jsonl_ok(ok, "off", 60) == []
    assert jsonl_ok(dict(ok, replay_prefetch="l1"), "off", 60) != []
    pf = dict(ok, replay_prefetch="l1", replay_prefetch_staged=68, replay_prefetch_hits=68,
              replay_prefetch_discarded={})
    assert jsonl_ok(pf, "l1", 60) == [] and jsonl_ok(pf, "l2", 60) != [] and jsonl_ok(pf, "off", 60) != []
    assert jsonl_ok(dict(pf, replay_prefetch_hits=67), "l1", 60) != []
    assert jsonl_ok(dict(pf, replay_prefetch_discarded={"stale": 1}), "l1", 60) != []
    assert jsonl_ok(dict(pf, steps=40), "l1", 40) != [] and prefetch_expect(40) == 48
    assert jsonl_ok(dict(ok, replay_encode="legacy"), "off", 60) != []
    assert jsonl_ok({k: v for k, v in ok.items() if k != "replay_nonfinite"}, "off", 60) != []
    del ok["replay_lowering"]
    assert jsonl_ok(ok, "off", 60) != []
    # 先行確認
    v0 = {"kind": "verify_replay", "pass": True, "mismatch_elems": 0, "replayed_steps": 59, "all_finite": True,
          "replay_lowering": "b", "replay_nonfinite": "gpu"}
    v1 = dict(v0, replay_prefetch="l1", replay_prefetch_staged=116, replay_prefetch_hits=58,
              replay_prefetch_discarded={"export": 58})
    assert verify_ok(v0, "off") == [] and verify_ok(v1, "l1") == [] and verify_ok(v1, "l2") != []
    assert verify_ok(dict(v1, replay_prefetch_hits=57), "l1") != [] and verify_ok(v1, "off") != []
    assert verify_ok(dict(v0, pass_=1, mismatch_elems=1), "off") != [] and verify_ok(None, "off") != []
    print("self-test ok")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "extract":
        for d in sys.argv[2:]:
            extract(d)
    elif len(sys.argv) == 3 and sys.argv[1] == "aggregate":
        aggregate(sys.argv[2])
    elif sys.argv[1:] == ["self-test"]:
        self_test()
    else:
        print(__doc__)
        sys.exit(2)
