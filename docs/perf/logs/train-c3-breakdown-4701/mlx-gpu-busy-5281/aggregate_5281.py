#!/usr/bin/env python3
"""#5281: MLX step_compile と C3 再生 spin の GPU 稼働・空き・cb 数・周期を、同じ回・同じ trace で集計する。
標準ライブラリのみ（python3 -I で動く）。型は ../replay-wait-spin/aggregate_5269.py。
  aggregate_5281.py extract <trace_run_dir>...   xctrace export の XML から cbg.tsv.gz・gpurows.tsv.gz を書く
  aggregate_5281.py aggregate <このディレクトリ>   steps/・trace/・k/・driver.log を集計して標準出力へ
  aggregate_5281.py self-test                      固定ケースの確認
規則は PROCEDURE.txt が正。判定は plain の step 時間だけで行い（Δ と S_pair）、trace の値は記述だけに使う。
値は丸め前の µs で判定し、表示だけ丸める。
"""
import gzip
import json
import os
import re
import statistics as st
import sys
import xml.etree.ElementTree as ET

MAX_XML_BYTES = 256 * 1024 * 1024
PROCS = ("base.bin", "c3_train_breakdown", "python", "Python")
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
    with gzip.open(os.path.join(run, "gpurows.tsv.gz"), "wt") as f:
        f.write("cb_start_ns\tgpu_start_ns\tgpu_dur_ns\n")
        for cid in sorted(sub):
            if cid in gpu and cid in comp:
                for g in sorted(gpu[cid], key=lambda r: num(r["start"])):
                    f.write("%d\t%d\t%d\n" % (num(sub[cid]["start"]), num(g["start"]), num(g["duration"])))
    procs = {}
    for name in t:
        for r in t[name]:
            p = (fmt(r.get("process")) or "?").split(" (")[0]
            procs[(name, p)] = procs.get((name, p), 0) + 1
    with open(os.path.join(run, "procs.txt"), "w") as f:
        for (n, p), c in sorted(procs.items()):
            f.write("%s\t%s\t%d\n" % (n, p, c))
    with gzip.open(os.path.join(run, "cbg.tsv.gz"), "wt") as f:
        f.write("sub_start_ns\tsub_dur_ns\tenc_start_ns\tenc_dur_ns\tn_enc\tlabel\tgpu_start_ns\tgpu_dur_ns\t"
                "start_latency_ns\tcompleted_ns\tn_gpu_rows\n")
        for row in out:
            f.write("\t".join(str(x) for x in row) + "\n")
    print("extract %s cbs=%d" % (os.path.basename(run), len(out)))





# ---------------------------------------------------------------- 定義・定数（PROCEDURE.txt 1.）
FALLBACK_OK = {"state_not_imported": 1}
GEMM = "gemm_weight_and_bias_grad"
FWD_B = "embed_conv_pool_multi_forward"
ROUNDS = [1, 2, 3, 4, 5]
MIN_RUNS = 3  # 有効な run がこれ未満の腕・区間は「不成立」
STEPS_PLAIN = 60
STEPS_TRACE = 40
WARMUP = 10
VERIFY_STEPS = 60
PERIOD_TOL = 0.05  # 周期 P の中央値と jsonl の step_us_median の差の許容
WIN_TOL = 0.10  # 窓の P が中央値から外れてよい割合
POS_TOL = 0.20  # 位置ごとの cb の GPU 時間が中央値から外れてよい割合
MIN_WIN_OK = 33  # 39 窓のうち、上の 2 つを満たす窓の最少数（MLX は数 step だけ形が崩れる）
OVERLAP_TOL_NS = 2000  # GPU 区間の重なりの許容（2 µs）
ARMS = ["allin_spin", "mlx_compile"]
KCB = {"allin_spin": 2, "mlx_compile": 3}  # 1 step の cb 数（trace の run の末尾から数える。PROCEDURE.txt 1.）
FARMS = ["allin_spin"]
MLX_MODE = {"mlx_compile": "step_compile"}
SHORT = {"allin_spin": "spin", "mlx_compile": "mlx_compile"}
SHORT_GAP_US = 5.0  # 「ほぼ連続」とみなす空き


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


def read_step(path):
    """jsonl の step 行の最後（fandhe-ai は kind が step。MLX の行は kind を持たない）。"""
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


def read_last(path):
    last = None
    if not os.path.exists(path):
        return None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                last = json.loads(line)
    return last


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


def keys_ok(p, staged):
    """allin_spin の表示キー（PROCEDURE.txt 4.）。staged は置き場の使用回数 (staged, hits, discarded)。"""
    bad = []
    if p.get("replay_lowering") != "b":
        bad.append("replay_lowering=b なし")
    if "replay_encode" in p:
        bad.append("replay_encode のキーがある（既定は lean）")
    if p.get("replay_nonfinite") != "gpu":
        bad.append("replay_nonfinite=gpu なし")
    if p.get("replay_prefetch") != "l2":
        bad.append("replay_prefetch=l2 なし")
    if p.get("replay_prefetch_staged") != staged[0] or p.get("replay_prefetch_hits") != staged[1]:
        bad.append("置き場の使用回数 staged・hits が %s でない" % (staged[:2],))
    if p.get("replay_prefetch_discarded") != staged[2]:
        bad.append("置き場の破棄が %s でない" % (staged[2],))
    if p.get("replay_wait") != "spin":
        bad.append("replay_wait=spin なし")
    if not is_count(p.get("replay_spin_waits")) or p["replay_spin_waits"] <= 0:
        bad.append("replay_spin_waits が 0 より大きい整数でない")
    if not is_count(p.get("replay_spin_fallbacks")) or p["replay_spin_fallbacks"] < 0:
        bad.append("replay_spin_fallbacks の記録なし")
    return bad


def verify_ok(p):
    """先行確認（--verify-replay 60）の最終行。違反の一覧（空なら成立）。"""
    if p is None:
        return ["jsonl なし"]
    n = VERIFY_STEPS
    bad = []
    if p.get("kind") != "verify_replay" or p.get("pass") is not True:
        bad.append("pass")
    if p.get("mismatch_elems") != 0 or p.get("replayed_steps") != n - 1 or p.get("all_finite") is not True:
        bad.append("mismatch/replayed")
    bad += keys_ok(p, (2 * (n - 2), n - 2, {"export": n - 2}))
    return bad


def jsonl_ok(p, arm, steps):
    """hard 条件（jsonl）。違反の文字列の一覧（空なら成立）。"""
    bad = []
    if p is None:
        return ["jsonl なし"]
    if p.get("all_finite") is not True:
        bad.append("all_finite")
    if arm in MLX_MODE:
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
    bad += keys_ok(p, (e, e, {}))
    return bad


# ---------------------------------------------------------------- trace の run
def read_rows(path):
    """gpurows.tsv.gz: cb（sub_start_ns）ごとの GPU 行（開始・長さ。ns）の一覧。"""
    rows = {}
    with gzip.open(path, "rt") as f:
        next(f)
        for line in f:
            a, b, c = line.split("\t")
            rows.setdefault(int(a), []).append((int(b), int(c)))
    return rows


def windows(cbs, rows, k, n=STEPS_TRACE):
    """GPU 開始順に並べた cb の末尾 n*k 個を k 個ずつの窓（= 1 step）に区切り、窓ごとの値（µs）を返す。
    GPU 稼働 G は GPU 行の長さの和（行が割れた cb も同じ式。割れ目の空きは gap に入る）。
    戻り値 (窓の値の一覧〔n−1 窓〕, 割れた cb の数, 違反の一覧)。窓 i の P は窓 i+1 の先頭 cb の GPU 開始までなので最後の窓は出さない。"""
    cs = []
    for c in cbs:
        r = sorted(rows.get(c["sub_s"], []))
        if not r:
            continue
        d = dict(c)
        d["g_s"], d["g_e"], d["busy"], d["nrow"] = r[0][0], max(x + y for x, y in r), sum(y for _, y in r), len(r)
        cs.append(d)
    cs.sort(key=lambda c: c["g_s"])
    if len(cs) < n * k:
        return None, 0, ["cb が足りない（%d < %d）" % (len(cs), n * k)]
    cs = cs[len(cs) - n * k:]
    nsplit = sum(1 for c in cs if c["nrow"] > 1)
    for a, b in zip(cs, cs[1:]):
        if b["g_s"] < a["g_e"] - OVERLAP_TOL_NS:
            return None, nsplit, ["GPU 区間が重なる"]
    us = 1000.0
    out = []
    for i in range(n - 1):
        w = cs[i * k:(i + 1) * k]
        nxt = cs[(i + 1) * k]
        v = {"ncb": float(k), "G": sum(c["busy"] for c in w) / us, "P": (nxt["g_s"] - w[0]["g_s"]) / us,
             "enc": sum(c["enc_d"] for c in w) / us}
        v["gap"] = v["P"] - v["G"]
        for j, c in enumerate(w):
            after = w[j + 1] if j + 1 < k else nxt
            v["G%d" % j] = c["busy"] / us
            v["gap%d" % j] = (after["g_s"] - c["g_e"]) / us  # 位置 j の cb の後の空き。最後の位置は次 step の先頭 cb まで
            v["short%d" % j] = 1.0 if v["gap%d" % j] < SHORT_GAP_US else 0.0
        out.append(v)
    return out, nsplit, []


def trace_keys(k):
    ks = ["ncb", "G", "gap", "P", "enc"]
    for j in range(k):
        ks += ["G%d" % j, "gap%d" % j, "short%d" % j]
    return ks


def trace_run(run_dir, arm, steps=STEPS_TRACE):
    """trace の run 1 本。戻り値 dict（valid・reasons・med・jsonl）。"""
    out = {"valid": False, "reasons": [], "med": {}}
    k = KCB[arm]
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
    cbs = read_cbg(p)
    if arm in FARMS:  # 末尾 2k 個が cb1・cb2 の交互（最後は GEMM）であること
        tail = sorted(cbs, key=lambda c: c["g_s"])[-steps * k:]
        if [c["label"] for c in tail] != [FWD_B, GEMM] * steps:
            out["reasons"].append("末尾の cb のラベルが cb1・cb2 の交互でない")
            return out
    rp = os.path.join(run_dir, "gpurows.tsv.gz")
    if not os.path.exists(rp):
        out["reasons"].append("gpurows.tsv.gz なし")
        return out
    ws, out["n_split"], why = windows(cbs, read_rows(rp), k, steps)
    if ws is None:
        out["reasons"] += why
        return out
    keys = trace_keys(k)
    medv = {x: st.median(w[x] for w in ws) for x in keys}
    nwin_p = sum(1 for w in ws if abs(w["P"] / medv["P"] - 1.0) <= WIN_TOL)
    nwin_pos = sum(1 for w in ws if all(abs(w["G%d" % j] / medv["G%d" % j] - 1.0) <= POS_TOL for j in range(k)))
    out["n_win_p"], out["n_win_pos"], out["n_win"] = nwin_p, nwin_pos, len(ws)
    out["med"] = medv
    out["mean"] = {x: st.fmean(w[x] for w in ws) for x in ("G", "gap", "P")}
    per, jm = medv["P"], jp["step_us_median"]
    out["period_vs_jsonl"] = per / jm - 1.0
    if abs(per / jm - 1.0) > PERIOD_TOL:
        out["reasons"].append("周期と step_us_median の差 %.1f%%" % (100 * (per / jm - 1.0)))
    if nwin_p < MIN_WIN_OK:
        out["reasons"].append("P が中央値の ±%d%% に入る窓が %d（%d 未満）" % (100 * WIN_TOL, nwin_p, MIN_WIN_OK))
    if nwin_pos < MIN_WIN_OK:
        out["reasons"].append("位置ごとの cb の GPU 時間が中央値の ±%d%% に入る窓が %d（%d 未満）" % (100 * POS_TOL, nwin_pos, MIN_WIN_OK))
    out["valid"] = not out["reasons"]
    return out


# ---------------------------------------------------------------- 全体
def med(xs):
    """有効な run の中央値。MIN_RUNS 未満なら None（不成立。差へも伝播させる）。"""
    return st.median(xs) if len(xs) >= MIN_RUNS else None


def cell(xs, f="%.1f"):
    m = med(xs)
    return (f + " [" + f + "〜" + f + "]") % (m, min(xs), max(xs)) if m is not None else "不成立（n=%d）" % len(xs)


def judge(a, b, blocked=None, names=("spin", "mlx_compile")):
    """Δ = med(a) − med(b)（正なら a が大きい）、S = max(a の範囲, b の範囲)（round は除かない）。
    戻り値 (Δ, S, 判定語)。Δ > S → 「a が大きい」、Δ < −S → 「a が小さい」、それ以外は「差なし」。"""
    if blocked:
        return None, None, "判定不能（hard 条件の不成立: %s）" % "; ".join(blocked)
    if med(a) is None or med(b) is None:
        return None, None, "判定不能（有効な round が %d 未満）" % MIN_RUNS
    d = med(a) - med(b)
    s = max(max(a) - min(a), max(b) - min(b))
    word = "%s が大きい" % names[0] if d > s else ("%s が小さい" % names[0] if d < -s else "差なし")
    return d, s, word


def aggregate(root):
    steps_dir = os.path.join(root, "steps")
    trace_dir = os.path.join(root, "trace")
    print("# aggregate_5281 の出力（値は µs。中央値 [min〜max]。run 内は step（窓）の中央値、表は有効な run の中央値）")
    hard_fail, hard_arm, hard_round = [], {a: [] for a in ARMS}, {}
    done = read_done(os.path.join(root, "driver.log"))
    vb = verify_ok(read_last(os.path.join(root, "k", "verify-replay-allin_spin.jsonl")))
    if vb:
        hard_fail.append("verify-replay allin_spin: %s" % ",".join(vb))
        hard_arm["allin_spin"].append("verify r0")
    plain_r = {a: {} for a in ARMS}
    tr_r = {a: {} for a in ARMS}
    loss_first, spin_cnt = {}, {}
    for r in ROUNDS:
        for a in ARMS:
            jp = read_step(os.path.join(steps_dir, "r%d-%s.jsonl" % (r, a)))
            bad = jsonl_ok(jp, a, STEPS_PLAIN)
            if (r, a) not in done:
                bad.append("driver.log に done（前後のゲートの通過）なし")
            if bad:
                hard_fail.append("%s r%d: %s" % (a, r, ",".join(bad)))
                hard_arm[a].append("plain r%d" % r)
            else:
                plain_r[a][r] = jp["step_us_median"]
                if a in FARMS:
                    loss_first.setdefault(r, []).append((a, jp["loss_first"]))
                    spin_cnt[("plain", r)] = (jp["replay_spin_waits"], jp["replay_spin_fallbacks"])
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
                hard_arm[a].append("trace r%d" % r)
            elif a in FARMS:
                loss_first.setdefault(r, []).append(("trace-" + a, t["jsonl"]["loss_first"]))
                spin_cnt[("trace", r)] = (t["jsonl"]["replay_spin_waits"], t["jsonl"]["replay_spin_fallbacks"])
            if not t["valid"]:
                hard_fail.append("trace-%s r%d: %s" % (a, r, ";".join(t["reasons"] or jbad)))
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
        return not any(x.split()[1] == "r%d" % r for x in hard_arm[a] if len(x.split()) > 1)
    plain_r = {a: {r: v for r, v in plain_r[a].items() if valid(a, r)} for a in ARMS}
    tr_r = {a: {r: v for r, v in tr_r[a].items() if valid(a, r)} for a in ARMS}
    blocked = ["%s: %s" % (a, ",".join(hard_arm[a])) for a in ARMS if hard_arm[a]] + sorted(hard_round.values())

    print("\n## 1. hard 条件・有効条件の不成立")
    print("\n".join(hard_fail) if hard_fail else "なし")
    print("spin の待ち（replay_spin_waits・replay_spin_fallbacks。run ごと）: " + "  ".join(
        "%s r%d=%d/%d" % (k[0], k[1], v[0], v[1]) for k, v in sorted(spin_cnt.items())))

    print("\n## 2. step 時間 step_us_median（plain。trace なし・60 step）")
    pl = {a: [plain_r[a][r] for r in sorted(plain_r[a])] for a in ARMS}
    for a in ARMS:
        print("%-12s %s   round: %s" % (SHORT[a], cell(pl[a]), "・".join("r%d %.1f" % (r, plain_r[a][r]) for r in sorted(plain_r[a]))))
    common = sorted(set(plain_r["allin_spin"]) & set(plain_r["mlx_compile"]))
    pd, ps, pw = judge(pl["allin_spin"], pl["mlx_compile"], blocked, ("spin", "mlx_compile"))
    if pd is not None:
        print("Δ = med(spin) − med(mlx_compile) = %+.1f（mlx_compile 比 %+.2f%%）  S_pair = %.1f  |Δ|/S_pair = %.2f  → %s" % (
            pd, 100 * pd / med(pl["mlx_compile"]), ps, abs(pd) / ps if ps else float("inf"), pw))
        print("round ごとの差 spin − mlx_compile: " + "・".join("r%d %+.1f" % (r, plain_r["allin_spin"][r] - plain_r["mlx_compile"][r]) for r in common))
    else:
        print("判定: " + pw)
    print("比 spin ÷ mlx_compile = %s" % ("%.3f" % (med(pl["allin_spin"]) / med(pl["mlx_compile"])) if pd is not None else "なし"))

    print("\n## 3. trace の内訳（Metal System Trace。warmup 10・計測 40 step の末尾 40 step を 1 step = 腕の cb 数 k 個の窓に区切る。39 窓）")
    tm = {a: {x: [tr_r[a][r]["med"][x] for r in sorted(tr_r[a])] for x in trace_keys(KCB[a])} for a in ARMS}
    names = {"ncb": "cb 数 / step", "G": "GPU 稼働 G（GPU 行の長さの和）", "gap": "空き gap = P − G", "P": "周期 P（先頭 cb の GPU 開始の間隔）",
             "enc": "encoder 時間の和"}
    for x in ("ncb", "G", "gap", "P", "enc"):
        print("%-34s spin %-26s mlx_compile %s" % (names[x], cell(tm["allin_spin"][x]), cell(tm["mlx_compile"][x])))
    for a in ARMS:
        for j in range(KCB[a]):
            print("%s 位置 %d: cb の GPU 時間 %s / その後の空き %s / 空きが %.0f µs 未満の窓の割合 %s" % (
                SHORT[a], j, cell(tm[a]["G%d" % j]), cell(tm[a]["gap%d" % j]), SHORT_GAP_US, cell(tm[a]["short%d" % j], "%.2f")))
    print("（位置は run の末尾から数えた窓内の順で、MLX の step の先頭 cb がどれかは trace からは確定しない。最後の位置の後の空きは次 step の先頭 cb まで）")
    for a in ARMS:
        ratios = [tr_r[a][r]["jsonl"]["step_us_median"] / plain_r[a][r] - 1 for r in sorted(tr_r[a]) if r in plain_r[a]]
        pv = [tr_r[a][r]["period_vs_jsonl"] * 100 for r in sorted(tr_r[a])]
        sp = [tr_r[a][r]["n_split"] for r in sorted(tr_r[a])]
        wp = [tr_r[a][r]["n_win_p"] for r in sorted(tr_r[a])]
        print("%s: trace 下の step_us_median ÷ plain − 1 = %s%%  周期 P と trace の jsonl の差 %s%%  GPU 行が割れた cb（run ごと）%s  P が ±%d%% の窓（run ごと）%s" % (
            SHORT[a], cell([100 * x for x in ratios]), cell(pv, "%.2f"), sp, 100 * WIN_TOL, wp))
    print("run ごとの平均（外れ step の影響の確認）: " + "  ".join("%s %s" % (SHORT[a], "/".join("%s=%s" % (x, cell([tr_r[a][r]["mean"][x] for r in sorted(tr_r[a])])) for x in ("G", "gap", "P"))) for a in ARMS))

    print("\n## 4. 差の分解（Δ = spin − mlx_compile。trace 下。正なら spin が大きい。S = 2 腕の round の範囲の大きい方）")
    tc = sorted(set(tr_r["allin_spin"]) & set(tr_r["mlx_compile"]))
    res = {}
    for x in ("G", "gap", "P"):
        d, s_, w = judge(tm["allin_spin"][x], tm["mlx_compile"][x], blocked)
        res[x] = (d, s_, w)
        if d is None:
            print("Δ%s: %s" % (x, w))
        else:
            print("Δ%-3s = %+8.1f  S = %6.1f  |Δ|/S = %5.2f  → %s   round ごと: %s" % (
                x, d, s_, abs(d) / s_ if s_ else float("inf"), w,
                "・".join("r%d %+.1f" % (r, tr_r["allin_spin"][r]["med"][x] - tr_r["mlx_compile"][r]["med"][x]) for r in tc)))
    if all(res[x][0] is not None for x in res) and pd is not None:
        dg, dgap, dp = res["G"][0], res["gap"][0], res["P"][0]
        print("恒等式: ΔG + Δgap = %+.1f、ΔP = %+.1f（差 %+.1f は run の中央値の中央値を取ったことによる）" % (dg + dgap, dp, dp - dg - dgap))
        print("plain の Δ = %+.1f、trace 下の ΔP = %+.1f、残差（plain − trace。分けられない分）= %+.1f" % (pd, dp, pd - dp))
        if dp:
            print("ΔP に占める割合: 稼働 ΔG %+.1f%%・空き Δgap %+.1f%%（trace 下の ΔP を 100%% として。符号つき）" % (100 * dg / dp, 100 * dgap / dp))
        same = (pd > 0) == (dp > 0)
        small = abs(pd - dp) <= 0.5 * abs(pd)
        print("trace と plain の整合: 符号 %s・残差が |plain Δ| の半分以内 %s → %s" % (
            "同じ" if same else "異なる", "はい" if small else "いいえ",
            "trace の分解は plain の差を説明する範囲" if same and small else "trace の分解は plain の差を説明しきれない（分けられない）"))
        where = [n for n, x in (("GPU 稼働", "G"), ("空き", "gap")) if res[x][2] != "差なし"]
        print("分解の語（規則 PROCEDURE.txt 3.）: " + ("両方とも差なし（分けられない）" if not where else "・".join("%s に差あり（%s）" % (n, res["G" if n == "GPU 稼働" else "gap"][2]) for n in where)))

    print("\n## 5. 位置ごとの比較（参考。spin の cb1・cb2 は ラベルで確認済み。MLX の位置は上の注）")
    for a in ARMS:
        print("%s: " % SHORT[a] + " / ".join("G%d %.1f gap%d %.1f" % (j, med(tm[a]["G%d" % j]) or float("nan"), j, med(tm[a]["gap%d" % j]) or float("nan")) for j in range(KCB[a])))
    return 0


def self_test():
    """固定ケース: 窓の値の恒等式・重なりの検出・split cb・judge の語。"""
    def cb(i, gs, gd):
        return {"sub_s": i, "enc_s": 0, "enc_d": 1000, "n_enc": 1, "n_gpu": 1, "label": "-", "g_s": gs, "g_d": gd, "comp": 0, "sub_d": 0, "lat": 0}
    cbs, rows, t = [], {}, 0
    for i in range(10):  # k=2。cb ごとに 100 µs 稼働・50 µs 空き
        cbs.append(cb(i, t, 100000)); rows[i] = [(t, 100000)]; t += 150000
    ws, ns, bad = windows(cbs, rows, 2, n=5)
    assert not bad and ns == 0 and len(ws) == 4, (ws, bad)
    assert all(abs(w["G"] - 200.0) < 1e-9 and abs(w["P"] - 300.0) < 1e-9 and abs(w["gap"] - 100.0) < 1e-9 for w in ws)
    rows[4] = [(600000, 40000), (660000, 40000)]  # 割れた cb: 稼働 80 µs、割れ目 20 µs は空きに入る
    cbs[4]["g_d"] = 100000
    ws, ns, bad = windows(cbs, rows, 2, n=5)
    assert ns == 1 and not bad, (ns, bad)
    w = ws[2]  # cb 4・5 の窓
    assert abs(w["G"] - 180.0) < 1e-9 and abs(w["P"] - 300.0) < 1e-9 and abs(w["gap"] - 120.0) < 1e-9, w
    rows2 = {i: [(c["g_s"], 100000)] for i, c in enumerate(cbs)}
    cbs[3]["g_s"] = cbs[2]["g_s"] + 10000  # 重なり
    rows2[3] = [(cbs[3]["g_s"], 100000)]
    _, _, bad = windows(cbs, rows2, 2, n=5)
    assert bad == ["GPU 区間が重なる"], bad
    assert judge([1, 1, 1], [0, 0, 0])[2] == "spin が大きい"
    assert judge([0, 0, 0], [1, 1, 1])[2] == "spin が小さい"
    assert judge([0, 2, 1], [0, 1, 2])[2] == "差なし"
    assert judge([1, 1], [0, 0])[2].startswith("判定不能")
    print("self-test ok")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "extract":
        for d in sys.argv[2:]:
            extract(d)
    elif len(sys.argv) == 3 and sys.argv[1] == "aggregate":
        sys.exit(aggregate(sys.argv[2]))
    elif len(sys.argv) == 2 and sys.argv[1] == "self-test":
        self_test()
    else:
        sys.exit("usage: extract <dir>... | aggregate <dir> | self-test")
