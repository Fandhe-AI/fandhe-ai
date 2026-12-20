#!/usr/bin/env python3
"""#5290 の集計（PROCEDURE.txt の判定規則）。型は ../wait-variants-5270/aggregate_5270.py。
使い方: python3 -I aggregate_5290.py aggregate <dir>   （<dir> は driver.sh の out。steps/・k/・driver.log）
        python3 -I aggregate_5290.py verify-check <dir>   （先行確認 9 腕の hard 条件・loss ビット列。不成立なら終了コード 1。driver.sh が plain の前に呼ぶ）
        python3 -I aggregate_5290.py self-test
標準ライブラリだけを使う。値は丸め前の µs で判定し、表示だけ丸める。"""
import gzip
import hashlib
import json
import math
import os
import re
import statistics as st
import sys

FALLBACK_OK = {"state_not_imported": 1}
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()  # 空入力のハッシュ（0 件で書かれても受け付けない）
LOSSBITS_N = 60  # --verify-replay 60 の loss_replay_bits の件数
ROUNDS = [1, 2, 3, 4, 5]
MIN_RUNS = 3
STEPS_PLAIN = 60
WARMUP = 10
VERIFY_STEPS = 60
CPU_DIV = WARMUP + STEPS_PLAIN

# 腕: wait・spin は main のバイナリ（base.bin）、それ以外は統合のバイナリ（int.bin）。
FARMS = ["wait", "spin", "off", "pre", "mask", "p3", "all"]
VERIFY_EXTRA = ["p4", "p3p4"]  # 先行確認だけ（時間は測らない）
MARMS = ["mlx_compile"]
ARMS = FARMS + MARMS
# 腕 -> (先行 encode, マスク先読み, 融合逆伝播カーネルの変種)
SW = {"wait": (False, False, None), "spin": (False, False, None), "off": (False, False, None),
      "pre": (True, False, None), "mask": (False, True, None), "p3": (False, False, "p3"),
      "all": (True, True, "p3"), "p4": (False, False, "p4"), "p3p4": (False, False, "p3p4")}
JUDGED = [("pre", "off"), ("mask", "off"), ("p3", "off"), ("all", "off"), ("all", "spin"), ("all", "mlx_compile")]
RECORD_PAIRS = [("off", "spin"), ("spin", "wait"), ("spin", "mlx_compile"), ("wait", "mlx_compile"),
                ("off", "mlx_compile"), ("pre", "spin"), ("mask", "spin"), ("p3", "spin"), ("all", "wait")]
BWD = ["base", "p3", "p4", "p3p4"]


def read_last(path):
    last = None
    if not os.path.exists(path):
        return None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                try:
                    last = json.loads(line)
                except ValueError:
                    last = {"_malformed": True}
    return last


def read_time(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        m = re.fullmatch(r"real=([0-9.]+) user=([0-9.]+) sys=([0-9.]+)", f.read().strip())
    if not m:
        return None
    return {"real": float(m.group(1)), "user": float(m.group(2)), "sys": float(m.group(3))}


def read_text(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return f.read().strip()


def read_done(path):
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


def is_loss(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def is_count(x):
    return isinstance(x, int) and not isinstance(x, bool)


def switch_ok(p, arm, applied, staged_hits):
    """試作のスイッチごとの表示キーとカウンタ（PROCEDURE.txt 4.）。違反の一覧。
    off（スイッチ全部 off）・wait・spin は試作のキーが 1 つも無いこと。on は「効いていること」を要求する。"""
    pre, mask, bwd = SW[arm]
    bad = []
    pk = [k for k in p if k.startswith("replay_pre_encode") or k.startswith("replay_deferred")]
    mk = [k for k in p if k.startswith("replay_prefetch_mask")]
    bk = [k for k in p if k.startswith("replay_bwd_kernel")]
    g = lambda k: p.get(k)
    if pre:
        if g("replay_pre_encode") != "on":
            bad.append("replay_pre_encode=on なし")
        for k in ("replay_pre_encode_commits", "replay_pre_encode_discards", "replay_pre_encode_fallbacks",
                  "replay_deferred_commits", "replay_deferred_discards", "replay_pre_encode_probe_steps",
                  "replay_pre_encode_probe_max_waits"):
            if not is_count(g(k)):
                bad.append("%s が整数でない" % k)
        if not bad:
            if g("replay_pre_encode_commits") < applied:
                bad.append("先行 encode の commit が適用 step 数 %d 未満（効いていない）" % applied)
            if g("replay_pre_encode_discards") != 0 or g("replay_pre_encode_fallbacks") != 0:
                bad.append("先行 encode の discards・fallbacks ≠ 0")
            if g("replay_deferred_commits") < g("replay_pre_encode_commits") or g("replay_deferred_discards") != 0:
                bad.append("保留の cb の commit が先行 encode の commit に届かない・捨てた回数 ≠ 0")
            if g("replay_pre_encode_probe_steps") <= 0 or g("replay_pre_encode_probe_max_waits") != 0:
                bad.append("先行 encode の中に完了待ちが入った・探りが働いていない")
    elif pk:
        bad.append("先行 encode のキーがある（%s は off）" % arm)
    if mask:
        if g("replay_prefetch_mask") != "on":
            bad.append("replay_prefetch_mask=on なし")
        elif not (is_count(g("replay_prefetch_mask_staged")) and is_count(g("replay_prefetch_mask_used"))):
            bad.append("replay_prefetch_mask_* が整数でない")
        else:
            if g("replay_prefetch_mask_staged") != g("replay_prefetch_staged"):
                bad.append("マスクを載せた回数が置き場に載せた回数と違う")
            if g("replay_prefetch_mask_used") != staged_hits or staged_hits <= 0:
                bad.append("マスクを使った回数が置き場の使用回数 %d と違う（効いていない）" % staged_hits)
            if g("replay_prefetch_mask_discarded") != g("replay_prefetch_discarded"):
                bad.append("マスクの破棄が置き場の破棄と違う")
    elif mk:
        bad.append("マスク先読みのキーがある（%s は off）" % arm)
    if bwd:
        if g("replay_bwd_kernel") != bwd:
            bad.append("replay_bwd_kernel=%s なし" % bwd)
        d = g("replay_bwd_kernel_dispatches")
        if not isinstance(d, dict) or sorted(d) != sorted(BWD) or not all(is_count(v) for v in d.values()):
            bad.append("replay_bwd_kernel_dispatches が不正")
        else:
            if d[bwd] < applied:
                bad.append("%s の dispatch が適用 step 数 %d 未満（効いていない）" % (bwd, applied))
            if any(d[k] != 0 for k in BWD if k != bwd):
                bad.append("%s 以外の変種の dispatch ≠ 0" % bwd)
    elif bk:
        bad.append("逆伝播カーネルのキーがある（%s は off）" % arm)
    return bad


def keys_ok(p, arm, staged, applied):
    bad = []
    if p.get("replay_lowering") != "b":
        bad.append("replay_lowering=b なし")
    if "replay_encode" in p:
        bad.append("replay_encode のキーがある")
    if p.get("replay_nonfinite") != "gpu":
        bad.append("replay_nonfinite=gpu なし")
    if p.get("replay_prefetch") != "l2":
        bad.append("replay_prefetch=l2 なし")
    if p.get("replay_prefetch_staged") != staged[0] or p.get("replay_prefetch_hits") != staged[1]:
        bad.append("置き場の使用回数 staged・hits が %s でない" % (staged[:2],))
    if p.get("replay_prefetch_discarded") != staged[2]:
        bad.append("置き場の破棄が %s でない" % (staged[2],))
    if arm == "wait":
        if any(k == "replay_wait" or k.startswith("replay_spin") for k in p):
            bad.append("wait なのに replay_wait・replay_spin* のキーがある")
    else:
        if p.get("replay_wait") != "spin":
            bad.append("replay_wait=spin なし")
        if not is_count(p.get("replay_spin_waits")) or p["replay_spin_waits"] <= 0:
            bad.append("replay_spin_waits が 0 より大きい整数でない")
        if not is_count(p.get("replay_spin_fallbacks")) or p["replay_spin_fallbacks"] < 0:
            bad.append("replay_spin_fallbacks の記録なし")
    return bad + switch_ok(p, arm, applied, staged[1])


def verify_ok(p, arm):
    if p is None:
        return ["jsonl なし"]
    n = VERIFY_STEPS
    bad = []
    if p.get("_malformed"):
        return ["jsonl の行が壊れている"]
    if p.get("kind") != "verify_replay" or p.get("pass") is not True or p.get("steps") != n:
        bad.append("pass・steps")
    if p.get("mismatch_elems") != 0 or p.get("replayed_steps") != n - 1 or p.get("all_finite") is not True:
        bad.append("mismatch/replayed")
    bad += keys_ok(p, arm, (2 * (n - 2), n - 2, {"export": n - 2}), n - 1)
    return bad


def jsonl_ok(p, arm, steps):
    bad = []
    if p is None:
        return ["jsonl なし"]
    if p.get("all_finite") is not True:
        bad.append("all_finite")
    if p.get("_malformed"):
        return bad + ["jsonl の行が壊れている"]
    if not is_loss(p.get("step_us_median")) or p["step_us_median"] <= 0:
        bad.append("step_us_median が正の有限な数でない")
    if arm in MARMS:
        if p.get("n") != steps:
            bad.append("n")
        if p.get("device") != "gpu" or p.get("mode") != "step_compile":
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
    e = WARMUP + steps - 2
    bad += keys_ok(p, arm, (e, e, {}), steps)
    return bad


def rng(xs, f="%.1f"):
    return (f + "〜" + f) % (min(xs), max(xs))


def med(xs):
    return st.median(xs) if len(xs) >= MIN_RUNS else None


def cell(xs, f="%.1f"):
    m = med(xs)
    return (f + "〔%s〕") % (m, rng(xs, f)) if m is not None else "不成立（n=%d）" % len(xs)


def judge(a, b, blocked=None, names=("左", "右")):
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


def parse_lossbits(text):
    """lossbits.sha256 の内容「<sha256 の 64 桁> <件数>」。(ハッシュ, 件数, 理由)。"""
    parts = (text or "").split()
    if len(parts) != 2 or not re.fullmatch(r"[0-9a-f]{64}", parts[0]) or not parts[1].isdigit():
        return None, None, "形式が不正（<sha256> <件数> でない）"
    h, n = parts[0], int(parts[1])
    if h == EMPTY_SHA256:
        return None, None, "空入力の sha256（loss_replay_bits が 0 件）"
    if n != LOSSBITS_N:
        return None, None, "件数 %d（期待 %d）" % (n, LOSSBITS_N)
    return h, n, None


def recompute_lossbits(root, arm):
    """k/ に全文（.full.jsonl か .full.jsonl.gz）があれば、loss_replay_bits の列から (sha256, 件数) を作り直す。"""
    base = os.path.join(root, "k", "verify-replay-%s.full.jsonl" % arm)
    if os.path.exists(base):
        data = open(base, "rb").read().decode("utf-8", "replace")
    elif os.path.exists(base + ".gz"):
        data = gzip.open(base + ".gz", "rb").read().decode("utf-8", "replace")
    else:
        return None
    bits = re.findall(r'"loss_replay_bits":"[0-9a-f]*"', data)
    return hashlib.sha256(("\n".join(bits) + "\n").encode()).hexdigest(), len(bits)


def collect_verify(root):
    """先行確認 9 腕の hard 条件（カウンタを含む）と loss ビット列の一致。駆動は plain の前にも呼ぶ。"""
    verify, hashes, vhard = {}, {}, {}
    problems = []
    for a in FARMS + VERIFY_EXTRA:
        p = read_last(os.path.join(root, "k", "verify-replay-%s.jsonl" % a))
        bad = verify_ok(p, a)
        h, _n, why = parse_lossbits(read_text(os.path.join(root, "k", "verify-replay-%s.lossbits.sha256" % a)))
        if why:
            problems.append("%s: %s" % (a, why))
        rc = recompute_lossbits(root, a)
        if rc is not None and h is not None and rc != (h, _n):
            problems.append("%s: 全文から作り直したハッシュ・件数が lossbits の記録と違う" % a)
        hashes[a] = h
        verify[a] = (p, bad)
        if bad:
            vhard[a] = ["verify %s: %s" % (a, ", ".join(bad))]
    hv = {a: h for a, h in hashes.items() if h}
    if len(set(hv.values())) > 1:
        problems.append("loss ビット列のハッシュが腕で違う: %s" % json.dumps(hv, sort_keys=True))
    return verify, hashes, problems, vhard


def verify_check(root):
    """駆動が plain の前に呼ぶ。不成立の一覧（空なら成立）。"""
    _v, _h, problems, vhard = collect_verify(root)
    out = list(problems)
    for a in vhard:
        out.extend(vhard[a])
    return out


def collect(root):
    sd = os.path.join(root, "steps")
    done = read_done(os.path.join(root, "driver.log"))
    hard = {a: [] for a in ARMS}
    step = {a: {} for a in ARMS}
    cpu = {a: {} for a in ARMS}
    recs = {a: {} for a in ARMS}
    for r in ROUNDS:
        losses = {}
        for a in ARMS:
            p = read_last(os.path.join(sd, "r%d-%s.jsonl" % (r, a)))
            bad = jsonl_ok(p, a, STEPS_PLAIN)
            if (r, a) not in done:
                bad.append("driver.log に done なし（ゲート未通過）")
            if bad:
                hard[a].append("r%d %s: %s" % (r, a, ", ".join(bad)))
                continue
            step[a][r] = p["step_us_median"]
            recs[a][r] = p
            if a in FARMS:
                losses[a] = p.get("loss_first")
            t = read_time(os.path.join(sd, "r%d-%s.time" % (r, a)))
            if t is not None:
                cpu[a][r] = t
        for a in losses:
            if not is_loss(losses[a]):
                hard[a].append("r%d %s: loss_first が有限の数値でない（%r）" % (r, a, losses[a]))
        vals = [v for v in losses.values() if is_loss(v)]
        if vals and not all(loss_close(vals[0], v) for v in vals):
            for a in losses:
                hard[a].append("r%d loss_first 不一致 %s" % (r, losses))
    verify, hashes, hash_bad, vhard = collect_verify(root)
    for a, bad in vhard.items():
        hard.setdefault(a, []).extend(bad)
    for a in FARMS:
        if hash_bad:
            hard[a].append("verify loss ビット列: " + "; ".join(hash_bad))
    return hard, step, cpu, recs, verify, hashes, hash_bad


def aggregate(root):
    hard, step, cpu, recs, verify, hashes, hash_bad = collect(root)
    out = []
    w = out.append
    w("# #5290 集計（aggregate_5290.py。診断値・baseline にしない）")
    w("")
    w("## 1. hard 条件の不成立")
    any_bad = False
    for a in hard:
        for b in hard[a]:
            if a in VERIFY_EXTRA:
                w("- （時間を測らない腕）" + b)
            else:
                w("- " + b)
            any_bad = True
    if hash_bad:
        w("- 先行確認の loss ビット列: " + "; ".join(hash_bad))
        any_bad = True
    if not any_bad:
        w("- なし")
    w("")
    w("## 2. 先行確認（--verify-replay 60）")
    for a in FARMS + VERIFY_EXTRA:
        p, bad = verify[a]
        if p is None:
            w("- %s: jsonl なし" % a)
            continue
        w("- %s: pass=%s mismatch_elems=%s replayed_steps=%s loss ビット列 sha256=%s 違反=%s" % (
            a, p.get("pass"), p.get("mismatch_elems"), p.get("replayed_steps"),
            (hashes.get(a) or "なし")[:16], bad or "なし"))
        extra = {k: v for k, v in p.items() if k.startswith(("replay_pre_encode", "replay_deferred",
                                                              "replay_prefetch_mask", "replay_bwd_kernel"))}
        if extra:
            w("  " + json.dumps(extra, ensure_ascii=False, sort_keys=True))
    w("")
    w("## 3. step 時間（µs。plain の step_us_median。5 round の中央値〔min〜max〕）")
    w("| 腕 | step | r1〜r5 |")
    w("|---|---|---|")
    for a in ARMS:
        xs = [step[a][r] for r in ROUNDS if r in step[a]]
        per = "・".join("%.1f" % step[a][r] if r in step[a] else "—" for r in ROUNDS)
        w("| %s | %s | %s |" % (a, cell(xs) if xs else "不成立（n=0）", per))
    w("")

    def dd(a, b):
        xa = [step[a][r] for r in ROUNDS if r in step[a]]
        xb = [step[b][r] for r in ROUNDS if r in step[b]]
        return judge(xa, xb, hard[a] + hard[b], (a, b)), xa, xb

    def pair(a, b, label):
        (d, s, j), _xa, xb = dd(a, b)
        if d is None:
            w("| %s | %s − %s | — | — | — | %s | — |" % (label, a, b, j))
            return
        pct = 100.0 * d / med(xb)
        ds = [step[a][r] - step[b][r] for r in ROUNDS if r in step[a] and r in step[b]]
        rd = "・".join("%+.1f" % x for x in ds) + "（左が短い round %d/%d）" % (sum(1 for x in ds if x < 0), len(ds))
        w("| %s | %s − %s | %+.1f | %+.2f%% | %.1f | %s | %s |" % (label, a, b, d, pct, s, j, rd))

    w("## 4. 判定（Δ = med(左) − med(右)。S_pair は 2 腕の round の範囲の大きい方）")
    w("| 種別 | 対 | Δ（µs） | 右比 | S_pair | 判定 | round ごとの差 |")
    w("|---|---|---|---|---|---|---|")
    for a, b in JUDGED:
        pair(a, b, "判定")
    for a, b in RECORD_PAIRS:
        pair(a, b, "記録")
    w("")
    parts = [dd(a, "off")[0][0] for a in ("pre", "mask", "p3")]
    whole = dd("all", "off")[0][0]
    if whole is not None and all(x is not None for x in parts):
        w("加算性の記録（判定ではない。測った Δ だけ。単独の見込みの和は使わない）: all − off = %+.1f µs、"
          "pre − off・mask − off・p3 − off の和 = %+.1f µs（差 %+.1f µs）" % (whole, sum(parts), whole - sum(parts)))
    else:
        w("加算性の記録: 判定不能（いずれかの Δ が出ない）")
    w("")
    w("## 5. CPU 時間（/usr/bin/time -l の user + sys。プロセス全体。中央値〔min〜max〕）")
    w("| 腕 | user+sys（s） | real（s） | (user+sys)/real | ÷ %d step（µs/step） | 同じ round の − off（µs/step） | n |" % CPU_DIV)
    w("|---|---|---|---|---|---|---|")
    for a in ARMS:
        rs = [r for r in ROUNDS if r in cpu[a]]
        if len(rs) < MIN_RUNS:
            w("| %s | 不成立（n=%d） | | | | | %d |" % (a, len(rs), len(rs)))
            continue
        us = [cpu[a][r]["user"] + cpu[a][r]["sys"] for r in rs]
        re_ = [cpu[a][r]["real"] for r in rs]
        ra = [(cpu[a][r]["user"] + cpu[a][r]["sys"]) / cpu[a][r]["real"] for r in rs if cpu[a][r]["real"] > 0]
        ds = [((cpu[a][r]["user"] + cpu[a][r]["sys"]) - (cpu["off"][r]["user"] + cpu["off"][r]["sys"])) * 1e6 / CPU_DIV
              for r in rs if r in cpu["off"]]
        dcell = cell(ds) if len(ds) >= MIN_RUNS else "—"
        w("| %s | %s | %s | %s | %.1f | %s | %d |" % (a, cell(us, "%.2f"), cell(re_, "%.2f"), cell(ra, "%.3f"),
                                                     med(us) * 1e6 / CPU_DIV, dcell, len(rs)))
    w("")
    w("## 6. スイッチのカウンタ（plain の run ごと。プロセス全体の累計）")
    for a in ("pre", "mask", "p3", "all"):
        for r in ROUNDS:
            p = recs[a].get(r)
            if p is None:
                continue
            ex = {k: v for k, v in p.items() if k.startswith(("replay_pre_encode", "replay_deferred",
                                                               "replay_prefetch_mask", "replay_bwd_kernel"))}
            w("- r%d %s: spin_waits=%s spin_fallbacks=%s %s" % (r, a, p.get("replay_spin_waits"),
                                                              p.get("replay_spin_fallbacks"),
                                                              json.dumps(ex, ensure_ascii=False, sort_keys=True)))
    w("")
    w("spin の腕（spin・off・pre・mask・p3・all）の replay_spin_fallbacks（予算超過で wait に落ちた cb の数）:")
    for a in ("spin", "off", "pre", "mask", "p3", "all"):
        xs = [recs[a][r].get("replay_spin_fallbacks") for r in ROUNDS if r in recs[a]]
        w("- %s: %s" % (a, xs))
    return "\n".join(out) + "\n"


def self_test():
    import tempfile
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "steps"))
    os.makedirs(os.path.join(d, "k"))
    log = []

    def fa(arm, steps=STEPS_PLAIN, us=5000.0, verify=False):
        e = WARMUP + steps - 2
        applied = steps - 1 if verify else steps
        p = {"kind": "step", "steps": steps, "step_us_median": us, "loss_first": 2.0, "all_finite": True,
             "pad_row_zero": True, "replay": "on", "replay_applied_steps": steps, "replay_eager_steps": 0,
             "replay_waits_per_step_min": 2, "replay_waits_per_step_max": 2, "replay_batches_per_step_min": 2,
             "replay_batches_per_step_max": 2, "replay_steps_diverged": 0, "replay_shadows_mismatched": 0,
             "replay_fallbacks": FALLBACK_OK, "replay_lowering": "b", "replay_nonfinite": "gpu",
             "replay_prefetch": "l2", "replay_prefetch_staged": e, "replay_prefetch_hits": e,
             "replay_prefetch_discarded": {}}
        if arm != "wait":
            p.update(replay_wait="spin", replay_spin_waits=140, replay_spin_fallbacks=0)
        pre, mask, bwd = SW[arm]
        if pre:
            p.update(replay_pre_encode="on", replay_pre_encode_commits=applied + 9, replay_pre_encode_discards=0,
                     replay_pre_encode_fallbacks=0, replay_deferred_commits=applied + 9, replay_deferred_discards=0,
                     replay_pre_encode_probe_steps=applied + 9, replay_pre_encode_probe_max_waits=0)
        if mask:
            p.update(replay_prefetch_mask="on", replay_prefetch_mask_staged=e, replay_prefetch_mask_used=e,
                     replay_prefetch_mask_discarded={})
        if bwd:
            dsp = {k: 0 for k in BWD}
            dsp[bwd] = applied + 10
            p.update(replay_bwd_kernel=bwd, replay_bwd_kernel_dispatches=dsp)
        return p

    def fv(arm):
        n = VERIFY_STEPS
        v = fa(arm, steps=n, verify=True)
        v.update(kind="verify_replay", **{"pass": True}, mismatch_elems=0, replayed_steps=n - 1,
                 replay_prefetch_staged=2 * (n - 2), replay_prefetch_hits=n - 2,
                 replay_prefetch_discarded={"export": n - 2})
        if SW[arm][1]:
            v.update(replay_prefetch_mask_staged=2 * (n - 2), replay_prefetch_mask_used=n - 2,
                     replay_prefetch_mask_discarded={"export": n - 2})
        return v

    def wr(path, obj):
        with open(os.path.join(d, path), "w") as f:
            f.write(json.dumps(obj) + "\n")

    for r in ROUNDS:
        for a in ARMS:
            if a in MARMS:
                p = {"device": "gpu", "mode": "step_compile", "n": 60, "all_finite": True, "step_us_median": 5200.0 + r}
            else:
                p = fa(a, us=5300.0 + r + (0 if a != "all" else -100))
            wr("steps/r%d-%s.jsonl" % (r, a), p)
            with open(os.path.join(d, "steps", "r%d-%s.time" % (r, a)), "w") as f:
                f.write("real=0.43 user=%.2f sys=0.01\n" % (0.4 if a != "wait" else 0.03))
            log.append("2026-01-01T00:00:00Z done r%d %s" % (r, a))
    for a in FARMS + VERIFY_EXTRA:
        wr("k/verify-replay-%s.jsonl" % a, fv(a))
        with open(os.path.join(d, "k", "verify-replay-%s.lossbits.sha256" % a), "w") as f:
            f.write("%s %d\n" % ("a" * 64, LOSSBITS_N))
    with open(os.path.join(d, "driver.log"), "w") as f:
        f.write("\n".join(log) + "\n")
    s = aggregate(d)
    assert "## 1. hard 条件の不成立\n- なし" in s, s
    assert "| 判定 | all − off |" in s and "all が短い" in s, s
    assert "加算性の記録" in s and "判定不能" not in s.split("加算性の記録")[1].split("\n")[0], s
    # 効いていない on は hard 不成立（比較は判定不能）。
    p = fa("pre", us=5301.0)
    p["replay_pre_encode_commits"] = 1
    wr("steps/r1-pre.jsonl", p)
    s = aggregate(d)
    assert "先行 encode の commit が適用 step 数 60 未満" in s and "| 判定 | pre − off | — | — | — | 判定不能" in s, s
    wr("steps/r1-pre.jsonl", fa("pre", us=5301.0))
    # off にスイッチのキーがあれば不成立。
    p = fa("off", us=5301.0)
    p["replay_bwd_kernel"] = "base"
    wr("steps/r1-off.jsonl", p)
    s = aggregate(d)
    assert "逆伝播カーネルのキーがある（off は off）" in s, s
    wr("steps/r1-off.jsonl", fa("off", us=5301.0))
    # all の変種は p3 だけ（ほかの変種の dispatch ≠ 0 は不成立）。
    p = fa("all", us=5301.0)
    p["replay_bwd_kernel_dispatches"]["p4"] = 3
    wr("steps/r1-all.jsonl", p)
    assert "p3 以外の変種の dispatch ≠ 0" in aggregate(d)
    wr("steps/r1-all.jsonl", fa("all", us=5301.0))
    # マスクの使用回数が置き場の使用回数と違えば不成立。
    p = fa("mask", us=5301.0)
    p["replay_prefetch_mask_used"] = 3
    wr("steps/r1-mask.jsonl", p)
    assert "マスクを使った回数が置き場の使用回数" in aggregate(d)
    wr("steps/r1-mask.jsonl", fa("mask", us=5301.0))
    # 先行 encode の中に完了待ちが入ったら不成立。
    p = fa("all", us=5301.0)
    p["replay_pre_encode_probe_max_waits"] = 1
    wr("steps/r1-all.jsonl", p)
    assert "先行 encode の中に完了待ちが入った" in aggregate(d)
    wr("steps/r1-all.jsonl", fa("all", us=5301.0))
    # ゲート未通過（done なし）。
    with open(os.path.join(d, "driver.log"), "w") as f:
        f.write("\n".join(x for x in log if "r2 p3 " not in x + " ") + "\n")
    assert "r2 p3: driver.log に done なし" in aggregate(d)
    with open(os.path.join(d, "driver.log"), "w") as f:
        f.write("\n".join(log) + "\n")
    # loss_first の欠落・非有限は該当腕の hard 不成立。
    for bad_loss in (None, "x", float("nan"), True):
        p = fa("p3", us=5301.0)
        p["loss_first"] = bad_loss
        wr("steps/r1-p3.jsonl", p)
        s = aggregate(d)
        assert "r1 p3: loss_first が有限の数値でない" in s and "| 判定 | p3 − off | — | — | — | 判定不能" in s, s
    wr("steps/r1-p3.jsonl", fa("p3", us=5301.0))
    # 先行確認の loss ビット列が腕で違えば全腕の不成立（駆動の verify-check も同じ）。
    lb = lambda a: os.path.join(d, "k", "verify-replay-%s.lossbits.sha256" % a)
    good = "%s %d\n" % ("a" * 64, LOSSBITS_N)

    def setlb(a, text):
        with open(lb(a), "w") as f:
            f.write(text)
    assert verify_check(d) == []
    setlb("p4", "%s %d\n" % ("b" * 64, LOSSBITS_N))
    s = aggregate(d)
    assert "loss ビット列のハッシュが腕で違う" in s and "| 判定 | all − off | — | — | — | 判定不能" in s, s
    assert any("ハッシュが腕で違う" in x for x in verify_check(d))
    # 空入力のハッシュ（0 件）・件数不足・形式不正・欠落は全腕が一致していても不成立。
    for text, why in (("%s 0\n" % EMPTY_SHA256, "空入力の sha256"), ("%s 0\n" % ("a" * 64), "件数 0"),
                      ("%s 59\n" % ("a" * 64), "件数 59"), ("deadbeef\n", "形式が不正"), ("", "形式が不正")):
        for a in FARMS + VERIFY_EXTRA:
            setlb(a, text)
        assert any(why in x for x in verify_check(d)), (why, verify_check(d))
        assert "判定不能" in aggregate(d)
    for a in FARMS + VERIFY_EXTRA:
        setlb(a, good)
    os.remove(lb("p3p4"))
    assert any("p3p4" in x and "形式が不正" in x for x in verify_check(d))
    setlb("p3p4", good)
    # 全文があれば作り直した値と照合する（記録の改ざん・取り違えを拒否）。
    with open(os.path.join(d, "k", "verify-replay-off.full.jsonl"), "w") as f:
        f.write('{"loss_replay_bits":"400cb9be"}\n' * LOSSBITS_N)
    assert any("作り直した" in x for x in verify_check(d))
    os.remove(os.path.join(d, "k", "verify-replay-off.full.jsonl"))
    # 先行確認のカウンタ条件（効いていない on）・壊れた行は駆動が止める。
    v = fv("pre")
    v["replay_pre_encode_commits"] = 1
    wr("k/verify-replay-pre.jsonl", v)
    assert any("verify pre" in x for x in verify_check(d))
    wr("k/verify-replay-pre.jsonl", fv("pre"))
    v = fv("p4")
    v["replay_bwd_kernel_dispatches"]["p4"] = 0
    wr("k/verify-replay-p4.jsonl", v)
    assert any("verify p4" in x for x in verify_check(d))
    wr("k/verify-replay-p4.jsonl", fv("p4"))
    with open(os.path.join(d, "k", "verify-replay-all.jsonl"), "w") as f:
        f.write("{壊れ\n")
    assert any("verify all" in x for x in verify_check(d))
    wr("k/verify-replay-all.jsonl", fv("all"))
    assert verify_check(d) == []
    # plain: step_us_median の欠落・非有限・壊れた行は不成立（stats に混ぜない）。
    for bad_us in (None, float("nan"), float("inf"), -1.0, "5000"):
        p = fa("p3", us=5301.0)
        p["step_us_median"] = bad_us
        wr("steps/r1-p3.jsonl", p)
        assert "r1 p3: step_us_median が正の有限な数でない" in aggregate(d)
    with open(os.path.join(d, "steps", "r1-p3.jsonl"), "w") as f:
        f.write("{壊れ\n")
    assert "r1 p3: " in aggregate(d)
    wr("steps/r1-p3.jsonl", fa("p3", us=5301.0))
    assert "## 1. hard 条件の不成立\n- なし" in aggregate(d)
    for root, _dirs, files in os.walk(d, topdown=False):
        for fn in files:
            os.remove(os.path.join(root, fn))
        os.rmdir(root)
    print("self-test ok")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "self-test":
        self_test()
    elif len(sys.argv) == 3 and sys.argv[1] == "verify-check":
        bad = verify_check(sys.argv[2])
        for b in bad:
            print("FAIL " + b)
        sys.exit(1 if bad else 0)
    elif len(sys.argv) == 3 and sys.argv[1] == "aggregate":
        sys.stdout.write(aggregate(sys.argv[2]))
    else:
        sys.exit(__doc__)
