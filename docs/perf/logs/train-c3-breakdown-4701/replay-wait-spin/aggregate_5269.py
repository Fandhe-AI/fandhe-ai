#!/usr/bin/env python3
"""#5269: 全部入りの再生（前倒し l2）の待ち方 wait と spin を、MLX（step・step_compile）と同じ回で集計する。
標準ライブラリのみ（python3 -I で動く）。型は ../allin-vs-mlx/aggregate_5249.py（#5249。計測後の修正を含む形）。

使い方:
  aggregate_5269.py extract <trace_run_dir>...   xctrace export の XML（4 表）から cbg.tsv.gz（cb ごとの 1 行）を書く
  aggregate_5269.py aggregate <このディレクトリ>   steps/・trace/・k/・driver.log を集計して標準出力へ
  aggregate_5269.py self-test                      固定ケースの確認

規則は PROCEDURE.txt が正。判定は plain の step 時間だけで行い（Δ と S_pair）、trace・CPU 時間の値は記述だけに使う。
判定は丸め前の µs で行い、表示だけを丸める。
"""
import contextlib
import gzip
import io
import json
import os
import re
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
CPU_DIV = WARMUP + STEPS_PLAIN  # プロセスの CPU 時間を割る step 数（起動・準備を含む。PROCEDURE.txt 1.）

FARMS = ["allin_wait", "allin_spin"]  # fandhe-ai の腕
MARMS = ["mlx_step", "mlx_compile"]  # MLX（device gpu）の腕
MLX_MODE = {"mlx_step": "step", "mlx_compile": "step_compile"}  # c3_bench.py の --mode
ARMS = FARMS + MARMS
TARMS = FARMS  # trace を取る腕
SHORT = {"allin_wait": "wait", "allin_spin": "spin", "mlx_step": "mlx_step", "mlx_compile": "mlx_compile"}

# 判定の対。Δ = med(左) − med(右)。負なら左が短い。
JUDGED = [
    ("判定 1 spin−wait", "allin_spin", "allin_wait"),
    ("判定 2 spin−mlx_compile", "allin_spin", "mlx_compile"),
]
RECORD_PAIRS = [
    ("記録 wait−mlx_compile", "allin_wait", "mlx_compile"),
    ("記録 spin−mlx_step", "allin_spin", "mlx_step"),
    ("記録 wait−mlx_step", "allin_wait", "mlx_step"),
]
RATIO_NUM = FARMS
RATIO_DEN = MARMS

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
    ("c1_nh", "gap1: GPU 終了 → cb2 の encoder 作成（notify + host）"),
    ("c0_nh", "gap0: GPU 終了 → 次 cb1 の encoder 作成（notify + host）"),
    ("fixed", "固定的な遅れ c1_notify + c1_start + c0_notify + c0_start"),
]


# ---------------------------------------------------------------- extract（aggregate_5249.py と同じ）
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


def read_time(path):
    """driver.sh が書く <run>.time（`real=.. user=.. sys=..`。秒）。無い・壊れていれば None。"""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        m = re.fullmatch(r"real=([0-9.]+) user=([0-9.]+) sys=([0-9.]+)", f.read().strip())
    if not m:
        return None
    return {"real": float(m.group(1)), "user": float(m.group(2)), "sys": float(m.group(3))}


def read_done(path):
    """driver.log の `done r<round> <run>` の集合（前後の ps ゲートを通った run。retake を含む）。"""
    done = set()
    if not os.path.exists(path):
        return done
    with open(path) as f:
        for line in f:
            m = re.search(r" done r([0-9]+) (\S+)$", line.rstrip("\n"))
            if m:
                done.add((int(m.group(1)), m.group(2)))
    return done


def loss_close(a, b):
    d = abs(a - b)
    return d < 1e-5 or d / max(abs(a), abs(b), 1e-30) < 1e-3


def is_count(x):
    return isinstance(x, int) and not isinstance(x, bool)


def keys_ok(p, arm, staged):
    """腕ごとの表示キー（PROCEDURE.txt 4.）。違反の一覧。staged は置き場の使用回数 (staged, hits, discarded)。"""
    bad = []
    if p.get("replay_lowering") != "b":
        bad.append("replay_lowering=b なし")
    if "replay_encode" in p:
        bad.append("replay_encode のキーがある（既定は lean）")
    if p.get("replay_nonfinite") != "gpu":
        bad.append("replay_nonfinite=gpu なし（既定は GPU）")
    if p.get("replay_prefetch") != "l2":
        bad.append("replay_prefetch=l2 なし")
    if p.get("replay_prefetch_staged") != staged[0] or p.get("replay_prefetch_hits") != staged[1]:
        bad.append("置き場の使用回数 staged・hits が %s でない" % (staged[:2],))
    if p.get("replay_prefetch_discarded") != staged[2]:
        bad.append("置き場の破棄が %s でない" % (staged[2],))
    if arm == "allin_wait":
        if any(k == "replay_wait" or k.startswith("replay_spin") for k in p):
            bad.append("wait なのに replay_wait・replay_spin* のキーがある（wait は出力不変）")
    elif arm == "allin_spin":
        if p.get("replay_wait") != "spin":
            bad.append("replay_wait=spin なし")
        if not is_count(p.get("replay_spin_waits")) or p["replay_spin_waits"] <= 0:
            bad.append("replay_spin_waits が 0 より大きい整数でない")
        if not is_count(p.get("replay_spin_fallbacks")) or p["replay_spin_fallbacks"] < 0:
            bad.append("replay_spin_fallbacks の記録なし")
    return bad


def verify_ok(p, arm):
    """先行確認（--verify-replay 60）の最終行。違反の一覧（空なら成立）。
    置き場の期待値: 毎 step の export・import が置き場を捨てるので staged 2(n−2)・hits n−2・discarded {"export": n−2}。"""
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
    gap1 系は 40 step すべて、gap0・P・c0_*・fixed は 39 step。負値の違反は第 2 戻り値。"""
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
    v["c1_nh"] = (c2["enc_s"] - g1e) / us
    keys = ["gap1", "c1_notify", "c1_host", "c1_start"]
    if c1n is not None:
        v["gap0"] = (c1n["g_s"] - g2e) / us
        v["P"] = (c1n["g_s"] - c1["g_s"]) / us
        v["gap"] = v["gap0"] + v["gap1"]
        v["c0_notify"] = (c2["comp"] - g2e) / us
        v["c0_host"] = (c1n["enc_s"] - c2["comp"]) / us
        v["c0_start"] = (c1n["g_s"] - c1n["enc_s"] - c1n["enc_d"]) / us
        v["c0_nh"] = (c1n["enc_s"] - g2e) / us
        v["fixed"] = v["c1_notify"] + v["c1_start"] + v["c0_notify"] + v["c0_start"]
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
def rng(xs, f="%.1f"):
    return (f + "〜" + f) % (min(xs), max(xs))


def med(xs):
    """有効な run の中央値。MIN_RUNS 未満なら None（不成立。差へも伝播させる）。"""
    return st.median(xs) if len(xs) >= MIN_RUNS else None


def cell(xs, f="%.1f"):
    m = med(xs)
    return (f + " [%s]") % (m, rng(xs, f)) if m is not None else "不成立（n=%d）" % len(xs)


def judge(a, b, blocked=None, names=("左", "右")):
    """Δ = med(a) − med(b)（負なら a が短い）、S_pair = max(a の範囲, b の範囲)（round は除かない）。
    戻り値 (Δ, S_pair, 判定語)。Δ > S_pair → 「a が長い」、Δ < −S_pair → 「a が短い」、それ以外は「差なし」。
    blocked（hard 条件の不成立の文字列の一覧）があれば判定不能（PROCEDURE.txt 3.）。"""
    if blocked:
        return None, None, "判定不能（hard 条件の不成立: %s）" % "; ".join(blocked)
    if med(a) is None or med(b) is None:
        return None, None, "判定不能（有効な round が %d 未満）" % MIN_RUNS
    d = med(a) - med(b)
    s = max(max(a) - min(a), max(b) - min(b))
    if d > s:
        j = "%s が長い" % names[0]
    elif d < -s:
        j = "%s が短い" % names[0]
    else:
        j = "差なし"
    return d, s, j


def aggregate(root):
    steps_dir = os.path.join(root, "steps")
    trace_dir = os.path.join(root, "trace")
    print("# aggregate_5269 の出力（値は µs。中央値 [min〜max]。run 内は step の中央値、表は有効な run の中央値）")
    hard_fail = []
    # 判定を止める hard 条件の不成立。腕ごと（jsonl・先行確認・ゲート通過の記録）と round 全体（fandhe-ai の loss_first 不一致）。
    # trace の質（cb の行数・周期など）の不成立は有効条件で、trace の記述だけから外す。
    hard_arm = {a: [] for a in ARMS}
    hard_round = {}
    done = read_done(os.path.join(root, "driver.log"))
    for a in FARMS:
        vb = verify_ok(read_last(os.path.join(root, "k", "verify-replay-%s.jsonl" % a)), a)
        if vb:
            hard_fail.append("verify-replay %s: %s" % (a, ",".join(vb)))
            hard_arm[a].append("verify r0")
    plain_r = {a: {} for a in ARMS}
    cpu_r = {a: {} for a in ARMS}
    tr_r = {a: {} for a in TARMS}
    spin_cnt = {}
    loss_first = {}
    for r in ROUNDS:
        for a in ARMS:
            jp = read_step(os.path.join(steps_dir, "r%d-%s.jsonl" % (r, a)))
            bad = jsonl_ok(jp, a, STEPS_PLAIN)
            if (r, a) not in done:
                bad.append("driver.log に done（前後のゲートの通過）なし")
            if bad:
                hard_fail.append("%s r%d: %s" % (a, r, ",".join(bad)))
                hard_arm[a].append("plain r%d" % r)
                continue
            plain_r[a][r] = jp["step_us_median"]
            if a == "allin_spin":
                spin_cnt[("plain", r)] = (jp["replay_spin_waits"], jp["replay_spin_fallbacks"])
            if a in FARMS:
                loss_first.setdefault(r, []).append((a, jp["loss_first"]))
            t = read_time(os.path.join(steps_dir, "r%d-%s.time" % (r, a)))
            if t is None:
                hard_fail.append("%s r%d: CPU 時間の記録なし（CPU の節だけから外す）" % (a, r))
            else:
                cpu_r[a][r] = t
        for a in TARMS:
            d = os.path.join(trace_dir, "trace-%s-r%d" % (a, r))
            if not os.path.isdir(d):
                hard_fail.append("trace-%s r%d: 欠け" % (a, r))
                hard_arm[a].append("trace r%d 欠け" % r)
                continue
            t = trace_run(d, a)
            jbad = jsonl_ok(t["jsonl"], a, STEPS_TRACE)
            if (r, "trace-" + a) not in done:
                jbad.append("driver.log に done なし")
                hard_fail.append("trace-%s r%d: driver.log に done（前後のゲートの通過）なし" % (a, r))
            if jbad:
                hard_arm[a].append("trace r%d" % r)  # jsonl 由来の hard 条件・ゲート。比較を判定不能にする
            else:
                loss_first.setdefault(r, []).append(("trace-" + a, t["jsonl"]["loss_first"]))
                if a == "allin_spin":
                    spin_cnt[("trace", r)] = (t["jsonl"]["replay_spin_waits"], t["jsonl"]["replay_spin_fallbacks"])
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
    cpu_r = {a: {r: v for r, v in cpu_r[a].items() if r in plain_r[a]} for a in ARMS}
    tr = {a: [tr_r[a][r] for r in sorted(tr_r[a]) if valid(a, r)] for a in TARMS}

    def blocked_for(*arms):
        """比較に使う腕の hard 条件の不成立（腕ごと＋fandhe-ai の腕が含まれるときは round 全体）。"""
        out = ["%s: %s" % (a, ",".join(hard_arm[a])) for a in arms if hard_arm[a]]
        if any(a in FARMS for a in arms):
            out += sorted(hard_round.values())
        return out

    print("\n## 1. hard 条件・有効条件の不成立")
    print("\n".join(hard_fail) if hard_fail else "なし")
    print("spin の待ち（replay_spin_waits・replay_spin_fallbacks。run ごと）: " + "  ".join(
        "%s r%d=%d/%d" % (k[0], k[1], v[0], v[1]) for k, v in sorted(spin_cnt.items())))
    print("spin のフォールバックの合計: %d（run %d 本）" % (sum(v[1] for v in spin_cnt.values()), len(spin_cnt)))

    print("\n## 2. step 時間 step_us_median（plain。trace なし・60 step・5 round）")
    for a in ARMS:
        print("%-12s n=%d  %s   round: %s" % (a, len(plain[a]), cell(plain[a]),
                                             " ".join("r%d=%.1f" % (r, plain_r[a][r]) for r in sorted(plain_r[a]))))

    print("\n## 3. 判定（Δ = med(左) − med(右)。負なら左が短い。S_pair = 2 腕の round の範囲の大きい方）")
    for k, (name, a, b) in enumerate(JUDGED + RECORD_PAIRS):
        rec = k >= len(JUDGED)
        d, s, j = judge(plain[a], plain[b], blocked_for(a, b), (SHORT[a], SHORT[b]))
        tag = "規則の結果 " if rec else ""
        suf = "（判定ではなく記録）" if rec else ""
        if d is None:
            print("%s: %s − %s  %s" % (name, a, b, j))
        else:
            print("%s: %s − %s  Δ=%+.1f（%s 比 %+.2f%%）S_pair=%.1f  |Δ|/S_pair=%.2f  → %s%s%s" % (
                name, a, b, d, b, 100 * d / med(plain[b]), s, abs(d) / s if s > 0 else float("inf"), tag, j, suf))
        common = sorted(set(plain_r[a]) & set(plain_r[b]))
        print("    round ごとの差（記述）: " + " ".join("r%d=%+.1f" % (r, plain_r[a][r] - plain_r[b][r]) for r in common))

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
    print("除いた step 数（run ごと。区間が −%.0f µs 未満）: " % TOL_US + "  ".join(
        "%s r%d=%d" % (a, r, tr_r[a][r]["n_excluded"]) for a in TARMS for r in sorted(tr_r[a])))
    print("周期と jsonl の差（run ごと）: " + "  ".join(
        "%s r%d=%+.2f%%" % (a, r, 100 * tr_r[a][r]["period_vs_jsonl"]) for a in TARMS for r in sorted(tr_r[a])))
    print("\n### 5.1 trace の差（spin − wait の中央値の差。記述だけ）")
    parts = []
    for k, _ in TRACE_KEYS:
        a_, b_ = med([t["med"][k] for t in tr["allin_spin"]]), med([t["med"][k] for t in tr["allin_wait"]])
        parts.append("%s %s" % (k, "%+.1f" % (a_ - b_) if a_ is not None and b_ is not None else "不成立"))
    print("  ".join(parts))
    print("\n### 5.2 空きの内訳（trace の中央値。記述だけ。P − G = gap0 + gap1）")
    for a in TARMS:
        g = {k: med([t["med"][k] for t in tr[a]]) for k, _ in TRACE_KEYS}
        if any(v is None for v in g.values()):
            print("%s: 不成立" % a)
            continue
        print("%s: G=%.1f gap1=%.1f（notify %.1f + host %.1f + enc2 %.1f + start %.1f） gap0=%.1f（notify %.1f + host %.1f + enc1 %.1f + start %.1f） "
              "gap=%.1f  P=%.1f  gap/P=%.1f%%  fixed=%.1f" % (
                  a, g["G"], g["gap1"], g["c1_notify"], g["c1_host"], g["enc2"], g["c1_start"], g["gap0"],
                  g["c0_notify"], g["c0_host"], g["enc1"], g["c0_start"], g["gap"], g["P"], 100 * g["gap"] / g["P"],
                  g["fixed"]))
    print("\n### 5.3 GPU 稼働 G と step の比（記述だけ）")
    for a in TARMS:
        ga = med([t["med"]["G"] for t in tr[a]])
        for b in RATIO_DEN:
            mb = med(plain[b])
            if ga is not None and mb is not None:
                print("%s: G ÷ %s の step = %.3f" % (a, b, ga / mb))

    print("\n## 6. CPU 時間（plain の run。/usr/bin/time -l の user + sys。プロセス全体〔起動・準備・warmup を含む〕。記述だけ）")
    print("分解能 10 ms（%d step で割ると約 %.0f µs/step）。per-step = (user + sys) ÷ %d" % (CPU_DIV, 10000.0 / CPU_DIV, CPU_DIV))
    for a in ARMS:
        rs = sorted(cpu_r[a])
        cpu = [cpu_r[a][r]["user"] + cpu_r[a][r]["sys"] for r in rs]
        real = [cpu_r[a][r]["real"] for r in rs]
        util = [c / w for c, w in zip(cpu, real) if w > 0]
        print("%-12s n=%d  user+sys(s) %s  real(s) %s  (user+sys)/real %s  per-step(µs) %s" % (
            a, len(cpu), cell(cpu, "%.2f"), cell(real, "%.2f"), cell(util, "%.3f"), cell([c / CPU_DIV * 1e6 for c in cpu])))
        print("    round（user+sys/real 秒）: " + " ".join("r%d=%.2f/%.2f" % (r, c, w) for r, c, w in zip(rs, cpu, real)))
    rs = sorted(set(cpu_r["allin_spin"]) & set(cpu_r["allin_wait"]))
    dd = [((cpu_r["allin_spin"][r]["user"] + cpu_r["allin_spin"][r]["sys"])
           - (cpu_r["allin_wait"][r]["user"] + cpu_r["allin_wait"][r]["sys"])) / CPU_DIV * 1e6 for r in rs]
    print("spin − wait の per-step（同じ round の対。µs/step）: %s   round: %s" % (
        cell(dd), " ".join("r%d=%+.1f" % (r, x) for r, x in zip(rs, dd))))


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
    assert abs(v["c1_nh"] - (v["c1_notify"] + v["c1_host"])) < 1e-9 and abs(v["c0_nh"] - (v["c0_notify"] + v["c0_host"])) < 1e-9
    assert abs(v["fixed"] - (v["c1_notify"] + v["c1_start"] + v["c0_notify"] + v["c0_start"])) < 1e-9
    v_last, _ = step_values(c1, c2, None)
    assert "gap0" not in v_last and "fixed" not in v_last and "gap1" in v_last and "c1_nh" in v_last
    _, bad = step_values(c1, dict(c2, enc_s=2200000), c1n)
    assert "c1_host" in bad
    cbs = [dict(c1, label="x"), c1, c2, c1, c2, dict(c1, label="y")]
    pr, why = cut_pairs(cbs, 2)
    assert pr is not None, why
    assert cut_pairs([dict(c1, label="x"), c2, c1, c2], 2)[0] is None
    assert cut_pairs([c1, dict(c2, n_gpu=2), c1, c2], 2)[0] is None
    # 判定（Δ = med(a) − med(b)。負なら a が短い）
    longer = ([10.0, 11.0, 12.0, 13.0, 14.0], [1.0, 2.0, 3.0, 4.0, 5.0])
    assert judge(*longer, names=("spin", "wait"))[2] == "spin が長い"
    assert judge(*longer[::-1], names=("spin", "wait"))[2] == "spin が短い"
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
              "replay_shadows_mismatched": 0, "replay_fallbacks": dict(FALLBACK_OK), "replay_lowering": "b",
              "replay_nonfinite": "gpu", "replay_prefetch": "l2", "replay_prefetch_staged": 68,
              "replay_prefetch_hits": 68, "replay_prefetch_discarded": {}}
    wait = dict(common)
    spin = dict(common, replay_wait="spin", replay_spin_waits=138, replay_spin_fallbacks=0)
    mlx = {"device": "gpu", "mode": "step", "n": 60, "all_finite": True}
    assert jsonl_ok(wait, "allin_wait", 60) == [] and jsonl_ok(spin, "allin_spin", 60) == []
    assert jsonl_ok(dict(spin, replay_spin_fallbacks=3), "allin_spin", 60) == []  # フォールバックは記録（hard ではない）
    assert jsonl_ok(mlx, "mlx_step", 60) == [] and jsonl_ok(dict(mlx, mode="step_compile"), "mlx_compile", 60) == []
    # wait の not-ok
    assert jsonl_ok(spin, "allin_wait", 60) != [] and jsonl_ok(dict(wait, replay_wait="wait"), "allin_wait", 60) != []
    assert jsonl_ok(dict(wait, replay_spin_waits=0), "allin_wait", 60) != []
    assert jsonl_ok(dict(wait, replay_prefetch="l1"), "allin_wait", 60) != []
    assert jsonl_ok({k: v for k, v in wait.items() if not k.startswith("replay_prefetch")}, "allin_wait", 60) != []
    assert jsonl_ok(dict(wait, replay_prefetch_hits=67), "allin_wait", 60) != []
    assert jsonl_ok(dict(wait, replay_prefetch_discarded={"stale": 1}), "allin_wait", 60) != []
    assert jsonl_ok(dict(wait, replay_encode="legacy"), "allin_wait", 60) != []
    assert jsonl_ok({k: v for k, v in wait.items() if k != "replay_nonfinite"}, "allin_wait", 60) != []
    assert jsonl_ok(dict(wait, replay_waits_per_step_max=3), "allin_wait", 60) != []
    assert jsonl_ok(dict(wait, replay_fallbacks={}), "allin_wait", 60) != []
    # spin の not-ok
    assert jsonl_ok(wait, "allin_spin", 60) != []
    assert jsonl_ok(dict(spin, replay_spin_waits=0), "allin_spin", 60) != []
    assert jsonl_ok({k: v for k, v in spin.items() if k != "replay_spin_waits"}, "allin_spin", 60) != []
    assert jsonl_ok({k: v for k, v in spin.items() if k != "replay_spin_fallbacks"}, "allin_spin", 60) != []
    assert jsonl_ok(dict(spin, replay_spin_fallbacks=True), "allin_spin", 60) != []
    assert jsonl_ok(dict(spin, replay_wait="wait"), "allin_spin", 60) != []
    assert jsonl_ok(dict(spin, replay_shadows_mismatched=1), "allin_spin", 60) != []
    assert jsonl_ok(dict(spin, steps=40), "allin_spin", 40) != [] and jsonl_ok(
        dict(spin, steps=40, replay_applied_steps=40, replay_prefetch_staged=48, replay_prefetch_hits=48), "allin_spin", 40) == []
    # MLX の not-ok
    assert jsonl_ok(dict(mlx, n=59), "mlx_step", 60) != [] and jsonl_ok(dict(mlx, all_finite=False), "mlx_step", 60) != []
    assert jsonl_ok(mlx, "mlx_compile", 60) != [] and jsonl_ok(dict(mlx, device="cpu"), "mlx_step", 60) != []
    assert jsonl_ok(None, "allin_wait", 60) != []
    # 先行確認（腕ごと）
    v0 = {"kind": "verify_replay", "pass": True, "mismatch_elems": 0, "replayed_steps": 59, "all_finite": True,
          "replay_lowering": "b", "replay_nonfinite": "gpu", "replay_prefetch": "l2", "replay_prefetch_staged": 116,
          "replay_prefetch_hits": 58, "replay_prefetch_discarded": {"export": 58}}
    vw, vs = dict(v0), dict(v0, replay_wait="spin", replay_spin_waits=120, replay_spin_fallbacks=0)
    assert verify_ok(vw, "allin_wait") == [] and verify_ok(vs, "allin_spin") == []
    assert verify_ok(vs, "allin_wait") != [] and verify_ok(vw, "allin_spin") != []
    assert verify_ok(dict(vs, replay_spin_waits=0), "allin_spin") != [] and verify_ok(dict(vw, replay_prefetch_hits=57), "allin_wait") != []
    assert verify_ok(dict(vw, **{"pass": False}), "allin_wait") != [] and verify_ok(dict(vs, mismatch_elems=1), "allin_spin") != []
    assert verify_ok(None, "allin_spin") != []
    # read_time・read_done
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.time")
        with open(p, "w") as f:
            f.write("real=3.21 user=2.50 sys=0.40\n")
        assert read_time(p) == {"real": 3.21, "user": 2.5, "sys": 0.4}
        with open(p, "w") as f:
            f.write("garbage\n")
        assert read_time(p) is None and read_time(os.path.join(d, "none")) is None
        p = os.path.join(d, "driver.log")
        with open(p, "w") as f:
            f.write("2026-12-18T00:00:00Z done r1 allin_wait\n2026-12-18T00:00:00Z done r2 trace-allin_spin\n"
                    "2026-12-18T00:00:00Z discard r3 mlx_step try=0\n")
        assert read_done(p) == {(1, "allin_wait"), (2, "trace-allin_spin")}
    # aggregate の hard 条件の伝播（plain・trace の jsonl の違反・欠け・ゲートの記録なしが hard_arm へ届く）
    plain = {"allin_wait": wait, "allin_spin": spin, "mlx_step": mlx, "mlx_compile": dict(mlx, mode="step_compile")}
    trace = {a: dict(plain[a], steps=40, replay_applied_steps=40, replay_prefetch_staged=48, replay_prefetch_hits=48)
             for a in FARMS}
    base = {"allin_wait": 5500.0, "allin_spin": 5400.0, "mlx_step": 6500.0, "mlx_compile": 5200.0}

    def put(path, rec):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(json.dumps(dict(rec, kind="step") if "device" not in rec else rec) + "\n")

    def run_agg(trace_mut=None, missing=None, plain_mut=None, drop_done=None, drop_time=None):
        """全 run が成立する固定入力から 1 点だけ変えて aggregate を流し、標準出力を返す。"""
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "k"))
            for a, rec in (("allin_wait", vw), ("allin_spin", vs)):
                with open(os.path.join(root, "k", "verify-replay-%s.jsonl" % a), "w") as f:
                    f.write(json.dumps(rec) + "\n")
            log = []
            for r in ROUNDS:
                for a in ARMS:
                    rec = dict(plain[a], step_us_median=base[a] + r, loss_first=2.0)
                    if plain_mut and plain_mut[0] == (a, r):
                        rec = plain_mut[1](rec)
                    put(os.path.join(root, "steps", "r%d-%s.jsonl" % (r, a)), rec)
                    if drop_time != (a, r):
                        with open(os.path.join(root, "steps", "r%d-%s.time" % (r, a)), "w") as f:
                            f.write("real=3.00 user=%.2f sys=0.30\n" % (2.9 if a == "allin_spin" else 1.0))
                    if drop_done != (a, r):
                        log.append("2026-12-18T00:00:00Z done r%d %s" % (r, a))
                for a in TARMS:
                    if missing == (a, r):
                        continue
                    rec = dict(trace[a], step_us_median=base[a] + r, loss_first=2.0)
                    if trace_mut and trace_mut[0] == (a, r):
                        rec = trace_mut[1](rec)
                    put(os.path.join(root, "trace", "trace-%s-r%d" % (a, r), "example.jsonl"), rec)
                    if drop_done != ("trace-" + a, r):
                        log.append("2026-12-18T00:00:00Z done r%d trace-%s" % (r, a))
            with open(os.path.join(root, "driver.log"), "w") as f:
                f.write("\n".join(log) + "\n")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                aggregate(root)
            return buf.getvalue()

    def pair_line(out, name):
        return [ln for ln in out.splitlines() if ln.startswith(name)][0]
    names = [n for n, _, _ in JUDGED + RECORD_PAIRS]
    ok = run_agg()  # trace に cbg.tsv.gz が無い（trace の質の不成立）だけ。判定は止めない
    sec3 = ok.split("## 4.")[0].split("## 3.")[1]
    assert "spin が短い" in pair_line(ok, "判定 1 spin−wait") and "spin が長い" in pair_line(ok, "判定 2 spin−mlx_compile")
    assert "判定不能" not in sec3 and "trace-allin_wait r1: cbg.tsv.gz なし" in ok
    assert "spin − wait の per-step（同じ round の対。µs/step）: 27142.9" in ok  # (3.2 − 1.3) ÷ 70
    for mut, why in ((lambda x: dict(x, all_finite=False), "all_finite"),
                     (lambda x: dict(x, replay_applied_steps=39), "replay 適用"),
                     (lambda x: dict(x, replay_spin_waits=0), "spin_waits")):
        out = run_agg((("allin_spin", 2), mut))
        for n in ("判定 1 spin−wait", "判定 2 spin−mlx_compile", "記録 spin−mlx_step"):
            assert "判定不能" in pair_line(out, n) and "allin_spin: trace r2" in pair_line(out, n), why
        assert "判定不能" not in pair_line(out, "記録 wait−mlx_compile"), why
    out = run_agg(plain_mut=(("allin_wait", 3), lambda x: dict(x, replay_wait="spin")))
    assert "判定不能" in pair_line(out, "判定 1 spin−wait") and "判定不能" not in pair_line(out, "判定 2 spin−mlx_compile")
    out = run_agg(missing=("allin_spin", 4))  # trace の run の欠けも hard 条件
    assert "allin_spin: trace r4 欠け" in pair_line(out, "判定 2 spin−mlx_compile")
    out = run_agg(drop_done=("mlx_compile", 5))  # ゲート通過の記録なしは hard 条件
    assert "mlx_compile: plain r5" in pair_line(out, "判定 2 spin−mlx_compile") and "判定不能" not in pair_line(out, "判定 1 spin−wait")
    out = run_agg(drop_done=("trace-allin_wait", 1))
    assert "allin_wait: trace r1" in pair_line(out, "判定 1 spin−wait")
    out = run_agg(drop_time=("allin_spin", 2))  # CPU 時間の欠けは CPU の節だけから外す（判定は止めない）
    assert all("判定不能" not in pair_line(out, n) for n in names) and "allin_spin r2: CPU 時間の記録なし" in out
    assert "allin_spin   n=4  user+sys(s) 3.20 [3.20〜3.20]" in out and "r1=3.20/3.00" in out
    out = run_agg(plain_mut=(("allin_wait", 2), lambda x: dict(x, loss_first=3.0)))  # loss_first 不一致は round 全体
    assert "判定不能" in pair_line(out, "判定 1 spin−wait") and "loss_first 不一致 r2" in pair_line(out, "判定 2 spin−mlx_compile")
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
