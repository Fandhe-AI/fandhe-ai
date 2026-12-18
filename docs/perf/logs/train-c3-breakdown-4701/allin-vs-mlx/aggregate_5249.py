#!/usr/bin/env python3
"""#5249: 全部入りの再生（allin）を、default・b38・eager・MLX（step・step_compile）と同じ回で集計する。
標準ライブラリのみ（python3 -I で動く）。型は ../replay-prefetch/aggregate_5248.py（#5248）。

使い方:
  aggregate_5249.py extract <trace_run_dir>...   xctrace export の XML（4 表）から cbg.tsv.gz（cb ごとの 1 行）を書く
  aggregate_5249.py aggregate <このディレクトリ>   steps/・trace/ を集計して標準出力へ
  aggregate_5249.py self-test                      固定ケースの確認

規則は PROCEDURE.txt が正。判定は plain の step 時間だけで行い（Δ と S_pair）、trace の値は記述だけに使う。
判定は丸め前の µs で行い、表示だけを丸める。
"""
import contextlib
import gzip
import io
import json
import os
import statistics as st
import sys
import tempfile
import xml.etree.ElementTree as ET

MAX_XML_BYTES = 256 * 1024 * 1024
PROCS = ("base.bin", "c3_train_breakdown")
FALLBACK_OK = {"state_not_imported": 1}
GEMM = "gemm_weight_and_bias_grad"
FWD_B = "embed_conv_pool_multi_forward"
TOL_US = 2.0  # trace の区間の負値の許容
MIN_STEPS_OK = 36  # trace の run で残す step の最少数（40 のうち）
PERIOD_TOL = 0.05
ROUNDS = [1, 2, 3, 4, 5]
MIN_RUNS = 3  # 有効な run がこれ未満の腕・区間は「不成立」
STEPS_PLAIN = 60
STEPS_TRACE = 40
WARMUP = 10
VERIFY_STEPS = 60

FARMS = ["allin", "default", "b38", "eager"]  # fandhe-ai の腕
MARMS = ["mlx_step", "mlx_compile"]  # MLX（device gpu）の腕
MLX_MODE = {"mlx_step": "step", "mlx_compile": "step_compile"}  # c3_bench.py の --mode
ARMS = FARMS + MARMS
TARMS = ["allin", "b38"]  # trace を取る腕

# 判定の対。Δ = med(左) − med(右)。左は常に allin。負なら allin が短い。
MAIN = ("主 allin−mlx_compile", "allin", "mlx_compile")
RECORD_PAIRS = [
    ("記録 allin−default", "allin", "default"),
    ("記録 allin−b38", "allin", "b38"),
    ("記録 allin−eager", "allin", "eager"),
    ("記録 allin−mlx_step", "allin", "mlx_step"),
]
# 比（med ÷ med）の表
RATIO_NUM = ["allin", "default", "b38", "eager"]
RATIO_DEN = ["mlx_step", "mlx_compile"]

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


# ---------------------------------------------------------------- extract（aggregate_5248.py と同じ）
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


def read_last(path):
    """jsonl の最後の JSON 行（kind が step か verify_replay の最終行。MLX は 1 行だけ）。"""
    last = None
    if not os.path.exists(path):
        return None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                last = json.loads(line)
    return last


def read_step(path):
    """fandhe-ai の step 行（kind が step）の最後。MLX の行は kind を持たないので step 扱い。"""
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


def prefetch_keys(p):
    return [k for k in p if k.startswith("replay_prefetch")]


def keys_ok(p, arm, staged):
    """腕ごとの表示キー（PROCEDURE.txt 4.）。違反の一覧。staged は l2 の腕の置き場の使用回数（staged = hits）。"""
    bad = []
    if arm in ("allin", "default"):
        if p.get("replay_lowering") != "b":
            bad.append("replay_lowering=b なし")
        if "replay_encode" in p:
            bad.append("replay_encode のキーがある（既定は lean）")
        if p.get("replay_nonfinite") != "gpu":
            bad.append("replay_nonfinite=gpu なし（既定は GPU）")
    elif arm == "b38":
        if p.get("replay_lowering") != "b":
            bad.append("replay_lowering=b なし")
        if p.get("replay_encode") != "legacy":
            bad.append("replay_encode=legacy なし")
        if "replay_nonfinite" in p:
            bad.append("replay_nonfinite のキーがある（host の計画は出力に出ない）")
    if arm == "allin":
        if p.get("replay_prefetch") != "l2":
            bad.append("replay_prefetch=l2 なし")
        if staged is not None and (p.get("replay_prefetch_staged") != staged[0] or p.get("replay_prefetch_hits") != staged[1]):
            bad.append("置き場の使用回数 staged・hits が %s でない" % (staged,))
        if staged is not None and p.get("replay_prefetch_discarded") != staged[2]:
            bad.append("置き場の破棄が %s でない" % (staged[2],))
    elif arm in ("default", "b38"):
        if prefetch_keys(p):
            bad.append("%s なのに replay_prefetch のキーがある" % arm)
    return bad


def verify_ok(p, arm):
    """先行確認（--verify-replay 60）の最終行。違反の一覧（空なら成立）。
    置き場の期待値（allin）: 毎 step の export・import が置き場を捨てるので、staged は 2(n−2)・hits は n−2・
    discarded は {"export": n−2}（n = 60）。default・b38 は replay_prefetch のキーなし。"""
    if p is None:
        return ["jsonl なし"]
    n = VERIFY_STEPS
    bad = []
    if p.get("kind") != "verify_replay" or p.get("pass") is not True:
        bad.append("pass")
    if p.get("mismatch_elems") != 0 or p.get("replayed_steps") != n - 1 or p.get("all_finite") is not True:
        bad.append("mismatch/replayed")
    bad += keys_ok(p, arm, (2 * (n - 2), n - 2, {"export": n - 2}))
    return bad


def jsonl_ok(p, arm, steps):
    """hard 条件（jsonl）。違反の文字列の一覧（空なら成立）。arm は ARMS のどれか。"""
    bad = []
    if p is None:
        return ["jsonl なし"]
    if p.get("all_finite") is not True:
        bad.append("all_finite")
    if arm in MARMS:
        if p.get("n") != steps:
            bad.append("n")
        if p.get("device") != "gpu" or p.get("mode") != MLX_MODE[arm]:
            bad.append("device・mode")
        return bad
    if p.get("pad_row_zero") is not True:
        bad.append("pad_row_zero")
    if p.get("steps") != steps:
        bad.append("steps")
    if arm == "eager":
        if any(k.startswith("replay") for k in p):
            bad.append("eager なのに replay のキーがある")
        return bad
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
    e = WARMUP + steps - 2  # 先頭 1 step は記録（eager）、最後の 1 step は次が無い
    bad += keys_ok(p, arm, (e, e, {}))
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
    """trace の 1 step（µs）。c1n（次 step の cb1）が None なら gap0 系は出さない（最後の step だけ）。
    gap1 系は 40 step すべて、gap0・P・c0_* は 39 step（最後の step の次の cb1 が trace に無い）。負値の違反は第 2 戻り値。"""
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
    """trace の run 1 本。戻り値 dict（valid・reasons・med・jsonl）。"""
    out = {"valid": False, "reasons": [], "med": {}}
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
    out["valid"] = True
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


WORDS = ("allin が長い", "差なし", "allin が短い")


def judge(a, b, blocked=None):
    """Δ = med(a) − med(b)（a は allin。負なら allin が短い）、S_pair = max(a の範囲, b の範囲)（round は除かない）。
    戻り値 (Δ, S_pair, 判定語)。Δ > S_pair → 「allin が長い」、Δ < −S_pair → 「allin が短い」、それ以外は「差なし」。
    blocked（hard 条件の不成立の文字列の一覧）があれば判定不能（PROCEDURE.txt 3.）。"""
    if blocked:
        return None, None, "判定不能（hard 条件の不成立: %s）" % "; ".join(blocked)
    if med(a) is None or med(b) is None:
        return None, None, "判定不能（有効な round が %d 未満）" % MIN_RUNS
    d = med(a) - med(b)
    s = max(max(a) - min(a), max(b) - min(b))
    if d > s:
        j = WORDS[0]
    elif d < -s:
        j = WORDS[2]
    else:
        j = WORDS[1]
    return d, s, j


def aggregate(root):
    steps_dir = os.path.join(root, "steps")
    trace_dir = os.path.join(root, "trace")
    print("# aggregate_5249 の出力（値は µs。中央値 [min〜max]。run 内は step の中央値、表は有効な run の中央値）")
    hard_fail = []
    # 判定を止める hard 条件の不成立。腕ごと（jsonl・先行確認の不成立）と round 全体（fandhe-ai 4 腕の loss_first 不一致）。
    # trace の質（cb の行数・周期など）の不成立は有効条件で、trace の記述だけから外す。
    hard_arm = {a: [] for a in ARMS}
    hard_round = {}
    for a in ("allin", "default", "b38"):
        vb = verify_ok(read_last(os.path.join(root, "k", "verify-replay-%s.jsonl" % a)), a)
        if vb:
            hard_fail.append("verify-replay %s: %s" % (a, ",".join(vb)))
            hard_arm[a].append("verify r0")
    plain_r = {a: {} for a in ARMS}
    tr_r = {a: {} for a in TARMS}
    loss_first = {}
    for r in ROUNDS:
        for a in ARMS:
            jp = read_step(os.path.join(steps_dir, "r%d-%s.jsonl" % (r, a)))
            bad = jsonl_ok(jp, a, STEPS_PLAIN)
            if bad:
                hard_fail.append("%s r%d: %s" % (a, r, ",".join(bad)))
                hard_arm[a].append("plain r%d" % r)
                continue
            plain_r[a][r] = jp["step_us_median"]
            if a in FARMS:
                loss_first.setdefault(r, []).append((a, jp["loss_first"]))
        for a in TARMS:
            d = os.path.join(trace_dir, "trace-%s-r%d" % (a, r))
            if not os.path.isdir(d):
                hard_fail.append("trace-%s r%d: 欠け" % (a, r))
                hard_arm[a].append("trace r%d 欠け" % r)
                continue
            t = trace_run(d, a)
            jbad = jsonl_ok(t["jsonl"], a, STEPS_TRACE)
            if jbad:
                hard_arm[a].append("trace r%d" % r)  # jsonl 由来の hard 条件（all_finite・再生条件など）。比較を判定不能にする
            else:
                loss_first.setdefault(r, []).append(("trace-" + a, t["jsonl"]["loss_first"]))
            if not t["valid"]:
                hard_fail.append("trace-%s r%d: %s" % (a, r, ";".join(t["reasons"])))
                continue
            tr_r[a][r] = t
    for r in ROUNDS:
        vals = loss_first.get(r, [])
        if vals and not all(loss_close(vals[0][1], x) for _, x in vals[1:]):
            hard_fail.append("loss_first 不一致 r%d: %s" % (r, vals))
            hard_round[r] = "loss_first 不一致 r%d" % r

    def valid(a, r):
        if a in FARMS and r in hard_round:
            return False
        return not any(x.split()[1] == "r%d" % r for x in hard_arm[a])
    plain = {a: [plain_r[a][r] for r in sorted(plain_r[a]) if valid(a, r)] for a in ARMS}
    plain_r = {a: {r: v for r, v in plain_r[a].items() if valid(a, r)} for a in ARMS}
    tr = {a: [tr_r[a][r] for r in sorted(tr_r[a]) if valid(a, r)] for a in TARMS}

    def blocked_for(*arms):
        """比較に使う腕の hard 条件の不成立（腕ごと＋fandhe-ai の腕が含まれるときは round 全体）。"""
        out = ["%s: %s" % (a, ",".join(hard_arm[a])) for a in arms if hard_arm[a]]
        if any(a in FARMS for a in arms):
            out += sorted(hard_round.values())
        return out

    print("\n## 1. hard 条件・有効条件の不成立")
    print("\n".join(hard_fail) if hard_fail else "なし")

    print("\n## 2. step 時間 step_us_median（plain。trace なし・60 step・5 round）")
    for a in ARMS:
        print("%-12s n=%d  %s   round: %s" % (a, len(plain[a]), cell(plain[a]),
                                             " ".join("r%d=%.1f" % (r, plain_r[a][r]) for r in sorted(plain_r[a]))))

    print("\n## 3. 判定（Δ = med(allin) − med(右)。負なら allin が短い。S_pair = 2 腕の round の範囲の大きい方）")
    for k, (name, a, b) in enumerate([MAIN] + RECORD_PAIRS):
        d, s, j = judge(plain[a], plain[b], blocked_for(a, b))
        tag = "" if k == 0 else "規則の結果 "
        suf = "" if k == 0 else "（判定ではなく記録）"
        if d is None:
            print("%s: %s − %s  %s" % (name, a, b, j))
        else:
            print("%s: %s − %s  Δ=%+.1f（%s 比 %+.2f%%）S_pair=%.1f  |Δ|/S_pair=%.2f  → %s%s%s" % (
                name, a, b, d, b, 100 * d / med(plain[b]), s, abs(d) / s if s > 0 else float("inf"), tag, j, suf))

    print("\n## 4. 比（同じ回・同じ機体。med ÷ med）")
    print("%-12s" % "" + "".join("%-14s" % ("÷ " + b) for b in RATIO_DEN))
    for a in RATIO_NUM:
        row = []
        for b in RATIO_DEN:
            ma, mb = med(plain[a]), med(plain[b])
            row.append("%-14s" % ("%.3f" % (ma / mb) if ma is not None and mb is not None else "不成立"))
        print("%-12s" % a + "".join(row))

    print("\n## 5. trace（warmup 10・計測 40 step。run 内は step の中央値、表は有効な run の中央値）")
    print("%-58s" % "区間" + "".join("%-30s" % a for a in TARMS))
    for k, lab in TRACE_KEYS:
        print("%-58s" % (k + " " + lab)[:58] + "".join("%-30s" % cell([t["med"][k] for t in tr[a]]) for a in TARMS))
    print("trace 下の step_us_median（jsonl）: " + "  ".join("%s %s" % (a, cell([t["jsonl"]["step_us_median"] for t in tr[a]])) for a in TARMS))
    print("trace/plain − 1（step_us_median の中央値の比）: " + "  ".join(
        "%s %s" % (a, ("%+.2f%%" % (100 * (med([t["jsonl"]["step_us_median"] for t in tr[a]]) / med(plain[a]) - 1))
                       if med(plain[a]) is not None and med([t["jsonl"]["step_us_median"] for t in tr[a]]) is not None else "不成立"))
        for a in TARMS))
    print("\n### 5.1 trace の差（allin − b38 の中央値の差。記述だけ）")
    parts = []
    for k in ("G1", "G2", "G", "gap1", "gap0", "gap", "P", "enc1", "enc2", "enc", "c1_notify", "c1_host", "c1_start",
              "c0_notify", "c0_host", "c0_start"):
        a_, b_ = med([t["med"][k] for t in tr["allin"]]), med([t["med"][k] for t in tr["b38"]])
        parts.append("%s %s" % (k, "%+.1f" % (a_ - b_) if a_ is not None and b_ is not None else "不成立"))
    print("  ".join(parts))
    print("\n### 5.2 allin の空きの内訳（trace の中央値の和。記述だけ。P − G = gap0 + gap1）")
    for a in TARMS:
        g = {k: med([t["med"][k] for t in tr[a]]) for k, _ in TRACE_KEYS}
        if any(v is None for v in g.values()):
            print("%s: 不成立" % a)
            continue
        print("%s: G=%.1f gap1=%.1f（notify %.1f + host %.1f + enc2 %.1f + start %.1f） gap0=%.1f（notify %.1f + host %.1f + enc1 %.1f + start %.1f） "
              "gap=%.1f  P=%.1f  gap/P=%.1f%%" % (
                  a, g["G"], g["gap1"], g["c1_notify"], g["c1_host"], g["enc2"], g["c1_start"], g["gap0"],
                  g["c0_notify"], g["c0_host"], g["enc1"], g["c0_start"], g["gap"], g["P"], 100 * g["gap"] / g["P"]))
    print("\n### 5.3 GPU 稼働 G と step の比（記述だけ）")
    for a in TARMS:
        ga, pa = med([t["med"][k] for t in tr[a] for k in ("G",)]), med(plain[a])
        for b in RATIO_DEN:
            mb = med(plain[b])
            if ga is not None and mb is not None:
                print("%s: G ÷ %s の step = %.3f" % (a, b, ga / mb))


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
    v_last, _ = step_values(c1, c2, None)
    assert "gap0" not in v_last and "gap1" in v_last  # 最後の step は gap1 系だけ（gap0・P・c0_* は 39 件）
    _, bad = step_values(c1, dict(c2, enc_s=2200000), c1n)
    assert "c1_host" in bad
    cbs = [dict(c1, label="x"), c1, c2, c1, c2, dict(c1, label="y")]
    pr, why = cut_pairs(cbs, 2)
    assert pr is not None, why
    assert cut_pairs([dict(c1, label="x"), c2, c1, c2], 2)[0] is None
    assert cut_pairs([c1, dict(c2, n_gpu=2), c1, c2], 2)[0] is None
    # 判定（Δ = med(a) − med(b)。a は allin）
    longer = ([10.0, 11.0, 12.0, 13.0, 14.0], [1.0, 2.0, 3.0, 4.0, 5.0])
    assert judge(*longer)[2] == "allin が長い" and judge(*longer[::-1])[2] == "allin が短い"
    assert judge([1.0, 2.0, 3.0, 4.0, 9.0], [0.0, 1.0, 2.0, 3.0, 4.0])[2] == "差なし"
    assert judge([1.0, 2.0], [1.0, 2.0, 3.0])[2].startswith("判定不能")
    assert judge(*longer, ["x"])[2].startswith("判定不能")
    d, s, _ = judge([5.0, 5.2, 5.1, 5.3, 5.0], [4.0, 4.1, 4.0, 4.4, 4.0])
    assert abs(d - 1.1) < 1e-9 and abs(s - 0.4) < 1e-9  # S_pair は 2 腕の範囲の大きい方
    assert med([1.0, 2.0]) is None and cell([1.0, 2.0]).startswith("不成立")
    # hard 条件（腕ごとの ok と not-ok）
    common = {"all_finite": True, "pad_row_zero": True, "steps": 60, "replay": "on", "replay_applied_steps": 60,
              "replay_eager_steps": 0, "replay_waits_per_step_min": 2, "replay_waits_per_step_max": 2,
              "replay_batches_per_step_min": 2, "replay_batches_per_step_max": 2, "replay_steps_diverged": 0,
              "replay_shadows_mismatched": 0, "replay_fallbacks": dict(FALLBACK_OK), "replay_lowering": "b"}
    pf = dict(replay_prefetch="l2", replay_prefetch_staged=68, replay_prefetch_hits=68, replay_prefetch_discarded={})
    allin = dict(common, replay_nonfinite="gpu", **pf)
    default = dict(common, replay_nonfinite="gpu")
    b38 = dict(common, replay_encode="legacy")
    eager = {"all_finite": True, "pad_row_zero": True, "steps": 60}
    mlx = {"device": "gpu", "mode": "step", "n": 60, "all_finite": True}
    assert jsonl_ok(allin, "allin", 60) == [] and jsonl_ok(default, "default", 60) == []
    assert jsonl_ok(b38, "b38", 60) == [] and jsonl_ok(eager, "eager", 60) == []
    assert jsonl_ok(mlx, "mlx_step", 60) == [] and jsonl_ok(dict(mlx, mode="step_compile"), "mlx_compile", 60) == []
    # allin の not-ok
    assert jsonl_ok(dict(allin, replay_prefetch="l1"), "allin", 60) != []
    assert jsonl_ok({k: v for k, v in allin.items() if not k.startswith("replay_prefetch")}, "allin", 60) != []
    assert jsonl_ok(dict(allin, replay_prefetch_hits=67), "allin", 60) != []
    assert jsonl_ok(dict(allin, replay_prefetch_discarded={"stale": 1}), "allin", 60) != []
    assert jsonl_ok(dict(allin, replay_encode="legacy"), "allin", 60) != []
    assert jsonl_ok({k: v for k, v in allin.items() if k != "replay_nonfinite"}, "allin", 60) != []
    assert jsonl_ok(dict(allin, steps=40), "allin", 40) != [] and jsonl_ok(
        dict(allin, steps=40, replay_applied_steps=40, replay_prefetch_staged=48, replay_prefetch_hits=48), "allin", 40) == []
    # default の not-ok
    assert jsonl_ok(dict(default, **pf), "default", 60) != []
    assert jsonl_ok({k: v for k, v in default.items() if k != "replay_nonfinite"}, "default", 60) != []
    assert jsonl_ok(dict(default, replay_encode="legacy"), "default", 60) != []
    assert jsonl_ok({k: v for k, v in default.items() if k != "replay_lowering"}, "default", 60) != []
    # b38 の not-ok
    assert jsonl_ok(dict(b38, replay_nonfinite="gpu"), "b38", 60) != []
    assert jsonl_ok({k: v for k, v in b38.items() if k != "replay_encode"}, "b38", 60) != []
    assert jsonl_ok(dict(b38, **pf), "b38", 60) != []
    assert jsonl_ok(dict(b38, replay_waits_per_step_max=3), "b38", 60) != []
    # eager の not-ok
    assert jsonl_ok(dict(eager, replay="on"), "eager", 60) != [] and jsonl_ok(dict(eager, replay_lowering="b"), "eager", 60) != []
    assert jsonl_ok(dict(eager, all_finite=False), "eager", 60) != [] and jsonl_ok(dict(eager, pad_row_zero=False), "eager", 60) != []
    # MLX の not-ok
    assert jsonl_ok(dict(mlx, n=59), "mlx_step", 60) != [] and jsonl_ok(dict(mlx, all_finite=False), "mlx_step", 60) != []
    assert jsonl_ok(mlx, "mlx_compile", 60) != [] and jsonl_ok(dict(mlx, device="cpu"), "mlx_step", 60) != []
    assert jsonl_ok(None, "allin", 60) != []
    # 先行確認（腕ごと）
    v0 = {"kind": "verify_replay", "pass": True, "mismatch_elems": 0, "replayed_steps": 59, "all_finite": True,
          "replay_lowering": "b"}
    vp = dict(replay_prefetch="l2", replay_prefetch_staged=116, replay_prefetch_hits=58, replay_prefetch_discarded={"export": 58})
    va, vd, vb = dict(v0, replay_nonfinite="gpu", **vp), dict(v0, replay_nonfinite="gpu"), dict(v0, replay_encode="legacy")
    assert verify_ok(va, "allin") == [] and verify_ok(vd, "default") == [] and verify_ok(vb, "b38") == []
    assert verify_ok(dict(va, replay_prefetch_hits=57), "allin") != [] and verify_ok(vd, "allin") != []
    assert verify_ok(dict(va, replay_prefetch="l1"), "allin") != [] and verify_ok(dict(va, pass_=1, mismatch_elems=1), "allin") != []
    assert verify_ok(dict(vd, **vp), "default") != [] and verify_ok(vb, "default") != []
    assert verify_ok(dict(vb, replay_nonfinite="gpu"), "b38") != [] and verify_ok(vd, "b38") != []
    assert verify_ok(dict(vd, pass_=1, replayed_steps=58), "default") != [] and verify_ok(None, "b38") != []
    assert verify_ok(dict(v0, pass_=1, mismatch_elems=1, replay_nonfinite="gpu"), "default") != []
    assert verify_ok(dict(vd, **{"pass": False}), "default") != []
    # aggregate の hard 条件の伝播（trace の jsonl の違反も hard_arm へ届き、その腕を含む比較を判定不能にする）
    pf40 = dict(replay_prefetch="l2", replay_prefetch_staged=48, replay_prefetch_hits=48, replay_prefetch_discarded={})
    plain = {"allin": allin, "default": default, "b38": b38, "eager": eager, "mlx_step": mlx,
             "mlx_compile": dict(mlx, mode="step_compile")}
    trace = {"allin": dict(allin, steps=40, replay_applied_steps=40, **pf40), "b38": dict(b38, steps=40, replay_applied_steps=40)}
    base = {"allin": 5000.0, "default": 5100.0, "b38": 5200.0, "eager": 9000.0, "mlx_step": 6000.0, "mlx_compile": 6500.0}

    def put(path, rec):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(json.dumps(dict(rec, kind="step") if "device" not in rec else rec) + "\n")

    def run_agg(trace_mut=None, missing=None):
        """全 run が成立する固定入力から、trace の run（(腕, round)）だけを変えて aggregate を流し、標準出力を返す。"""
        with tempfile.TemporaryDirectory() as root:
            for a, rec in (("allin", va), ("default", vd), ("b38", vb)):
                os.makedirs(os.path.join(root, "k"), exist_ok=True)
                with open(os.path.join(root, "k", "verify-replay-%s.jsonl" % a), "w") as f:
                    f.write(json.dumps(rec) + "\n")
            for r in ROUNDS:
                for a in ARMS:
                    put(os.path.join(root, "steps", "r%d-%s.jsonl" % (r, a)),
                        dict(plain[a], step_us_median=base[a] + r, loss_first=2.0))
                for a in TARMS:
                    if missing == (a, r):
                        continue
                    rec = dict(trace[a], step_us_median=base[a] + r, loss_first=2.0)
                    if trace_mut and trace_mut[0] == (a, r):
                        rec = trace_mut[1](rec)
                    put(os.path.join(root, "trace", "trace-%s-r%d" % (a, r), "example.jsonl"), rec)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                aggregate(root)
            return buf.getvalue()

    def pair_line(out, name):
        return [ln for ln in out.splitlines() if ln.startswith(name)][0]
    ok = run_agg()  # trace に cbg.tsv.gz が無い（trace の質の不成立）だけ。判定は止めない
    assert "allin が短い" in pair_line(ok, "主 allin−mlx_compile") and "判定不能" not in ok.split("## 4.")[0].split("## 3.")[1]
    assert "trace-allin r1: cbg.tsv.gz なし" in ok
    for mut, why in ((lambda x: dict(x, all_finite=False), "all_finite"),
                     (lambda x: dict(x, replay_applied_steps=39), "replay 適用"),
                     (lambda x: dict(x, replay_shadows_mismatched=1), "diverged/shadow")):
        out = run_agg((("allin", 2), mut))
        assert "判定不能" in pair_line(out, "主 allin−mlx_compile") and "allin: trace r2" in pair_line(out, "主 allin−mlx_compile"), why
        assert all("判定不能" in pair_line(out, n) for n in ("記録 allin−default", "記録 allin−b38", "記録 allin−eager", "記録 allin−mlx_step"))
    out = run_agg((("b38", 3), lambda x: dict(x, all_finite=False)))  # b38 の trace だけ。allin−b38 は止め、b38 を含まない主判定は止めない
    assert "判定不能" in pair_line(out, "記録 allin−b38") and "b38: trace r3" in pair_line(out, "記録 allin−b38")
    assert "allin が短い" in pair_line(out, "主 allin−mlx_compile") and "判定不能" not in pair_line(out, "記録 allin−default")
    out = run_agg(missing=("allin", 4))  # trace の run の欠けも hard 条件
    assert "allin: trace r4 欠け" in pair_line(out, "主 allin−mlx_compile")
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
