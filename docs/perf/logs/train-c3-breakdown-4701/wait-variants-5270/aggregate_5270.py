#!/usr/bin/env python3
"""#5270 の集計（PROCEDURE.txt の判定規則）。型は ../replay-wait-spin/aggregate_5269.py（trace の部分は除いた）。
使い方: python3 -I aggregate_5270.py aggregate <dir>   （<dir> は driver.sh の out。steps/・k/・driver.log）
        python3 -I aggregate_5270.py self-test
標準ライブラリだけを使う。値は丸め前の µs で判定し、表示だけ丸める。"""
import json
import math
import os
import re
import statistics as st
import sys

FALLBACK_OK = {"state_not_imported": 1}
ROUNDS = [1, 2, 3, 4, 5]
MIN_RUNS = 3
STEPS_PLAIN = 60
WARMUP = 10
VERIFY_STEPS = 60
CPU_DIV = WARMUP + STEPS_PLAIN
LONG_STEPS = 3000

FARMS = ["wait", "spin", "spin_p", "aprime", "g", "stage2", "stage2check"]
MARMS = ["mlx_compile"]
ARMS = FARMS + MARMS
PROTO = {"aprime": "sleepspin", "g": "enqueue", "stage2": "stage2", "stage2check": "stage2check"}
TIMED = ["wait", "spin", "spin_p", "aprime", "g", "stage2", "mlx_compile"]  # stage2check の時間は記録だけ
JUDGED = [("aprime", "spin"), ("g", "spin"), ("stage2", "spin"),
          ("aprime", "mlx_compile"), ("g", "mlx_compile"), ("stage2", "mlx_compile")]
RECORD_PAIRS = [("spin", "wait"), ("spin", "mlx_compile"), ("wait", "mlx_compile"), ("spin_p", "spin"),
                ("aprime", "wait"), ("g", "wait"), ("stage2", "wait"), ("stage2check", "stage2")]
EVENT_ZERO = ["event_fallback_error", "event_fallback_budget", "event_fallback_nosignal",
              "event_missing_after_complete", "unconfirmed_fallbacks", "invariant_i_violations"]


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


def read_time(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        m = re.fullmatch(r"real=([0-9.]+) user=([0-9.]+) sys=([0-9.]+)", f.read().strip())
    if not m:
        return None
    return {"real": float(m.group(1)), "user": float(m.group(2)), "sys": float(m.group(3))}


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


def proto_ok(p, arm):
    """試作の表示キーとカウンタ（PROCEDURE.txt 4.）。違反の一覧。"""
    bad = []
    want = PROTO.get(arm)
    if want is None:
        if "proto5270" in p or "proto5270_counters" in p:
            bad.append("試作のキーがある（%s は試作のスイッチ off）" % arm)
        return bad
    if p.get("proto5270") != want:
        bad.append("proto5270=%s なし" % want)
    c = p.get("proto5270_counters")
    if not isinstance(c, dict) or not all(is_count(v) for v in c.values()):
        return bad + ["proto5270_counters なし"]
    g = lambda k: c.get(k, -1)
    if g("invariant_i_violations") != 0:
        bad.append("invariant_i_violations ≠ 0")
    if arm == "aprime":
        if g("sleeps") <= 0:
            bad.append("sleeps が 0（A′ が働いていない）")
        if g("enqueued") != 0 or g("signals") != 0:
            bad.append("A′ なのに enqueued・signals ≠ 0")
    elif arm == "g":
        if g("enqueued") <= 0:
            bad.append("enqueued が 0（G が働いていない）")
        if g("sleeps") != 0 or g("signals") != 0:
            bad.append("G なのに sleeps・signals ≠ 0")
    else:
        if g("signals") <= 0 or g("event_waits") <= 0:
            bad.append("signals・event_waits が 0（段階 2 が働いていない）")
        for k in EVENT_ZERO:
            if g(k) != 0:
                bad.append("%s ≠ 0" % k)
        if g("sleeps") != 0 or g("enqueued") != 0:
            bad.append("段階 2 なのに sleeps・enqueued ≠ 0")
        if g("unconfirmed_reads") != g("s2_steps") or g("s2_steps") <= 0:
            bad.append("unconfirmed_reads ≠ s2_steps")
        if g("event_waits") != g("s2_steps"):
            bad.append("event_waits ≠ s2_steps")
        if arm == "stage2check":
            if g("chk_steps") != g("s2_steps"):
                bad.append("chk_steps ≠ s2_steps（毎 step の一致検査になっていない）")
        elif g("chk_steps") != 0:
            bad.append("stage2 なのに一致検査が走った")
    return bad


def keys_ok(p, arm, staged):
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
    return bad + proto_ok(p, arm)


def verify_ok(p, arm):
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
    bad = []
    if p is None:
        return ["jsonl なし"]
    if p.get("all_finite") is not True:
        bad.append("all_finite")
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
    bad += keys_ok(p, arm, (e, e, {}))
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
    verify = {}
    for a in FARMS:
        p = read_last(os.path.join(root, "k", "verify-replay-%s.jsonl" % a))
        bad = verify_ok(p, a)
        verify[a] = (p, bad)
        if bad:
            hard[a].append("verify %s: %s" % (a, ", ".join(bad)))
    lp = read_last(os.path.join(sd, "r0-long.jsonl"))
    lbad = jsonl_ok(lp, "stage2check", LONG_STEPS)
    if (0, "long") not in done:
        lbad.append("driver.log に done なし")
    return hard, step, cpu, recs, verify, (lp, lbad)


def aggregate(root):
    hard, step, cpu, recs, verify, (lp, lbad) = collect(root)
    out = []
    w = out.append
    w("# #5270 集計（aggregate_5270.py。診断値・baseline にしない）")
    w("")
    w("## 1. hard 条件の不成立")
    any_bad = False
    for a in ARMS:
        for b in hard[a]:
            w("- " + b)
            any_bad = True
    if lbad:
        w("- 長い一致検査（r0-long）: " + ", ".join(lbad) + "（一致検査の件数の記録だけに関わる）")
        any_bad = True
    if not any_bad:
        w("- なし")
    w("")
    w("## 2. 先行確認（--verify-replay 60）")
    for a in FARMS:
        p, bad = verify[a]
        if p is None:
            w("- %s: jsonl なし" % a)
            continue
        w("- %s: pass=%s mismatch_elems=%s replayed_steps=%s spin_waits=%s spin_fallbacks=%s 違反=%s" % (
            a, p.get("pass"), p.get("mismatch_elems"), p.get("replayed_steps"), p.get("replay_spin_waits"),
            p.get("replay_spin_fallbacks"), bad or "なし"))
        if "proto5270_counters" in p:
            w("  counters: " + json.dumps(p["proto5270_counters"], ensure_ascii=False, sort_keys=True))
    w("")
    w("## 3. step 時間（µs。plain の step_us_median。5 round の中央値〔min〜max〕）")
    w("| 腕 | step | r1〜r5 |")
    w("|---|---|---|")
    for a in ARMS:
        xs = [step[a][r] for r in ROUNDS if r in step[a]]
        per = "・".join("%.1f" % step[a][r] if r in step[a] else "—" for r in ROUNDS)
        w("| %s | %s | %s |" % (a, cell(xs) if xs else "不成立（n=0）", per))
    w("")

    def pair(a, b, label):
        xa = [step[a][r] for r in ROUNDS if r in step[a]]
        xb = [step[b][r] for r in ROUNDS if r in step[b]]
        blocked = hard[a] + hard[b]
        d, s, j = judge(xa, xb, blocked, (a, b))
        if d is None:
            w("| %s | %s − %s | — | — | — | %s | — |" % (label, a, b, j))
            return
        pct = 100.0 * d / med(xb)
        rd = "・".join("%+.1f" % (step[a][r] - step[b][r]) for r in ROUNDS if r in step[a] and r in step[b])
        w("| %s | %s − %s | %+.1f | %+.2f%% | %.1f | %s | %s |" % (label, a, b, d, pct, s, j, rd))

    w("## 4. 判定（Δ = med(左) − med(右)。S_pair は 2 腕の round の範囲の大きい方）")
    w("| 種別 | 対 | Δ（µs） | 右比 | S_pair | 判定 | round ごとの差 |")
    w("|---|---|---|---|---|---|---|")
    for a, b in JUDGED:
        pair(a, b, "判定")
    for a, b in RECORD_PAIRS:
        pair(a, b, "記録")
    w("")
    w("## 5. CPU 時間（/usr/bin/time -l の user + sys。プロセス全体。中央値〔min〜max〕）")
    w("| 腕 | user+sys（s） | real（s） | (user+sys)/real | ÷ %d step（µs/step） | 同じ round の − spin（µs/step） | n |" % CPU_DIV)
    w("|---|---|---|---|---|---|---|")
    for a in ARMS:
        rs = [r for r in ROUNDS if r in cpu[a]]
        if len(rs) < MIN_RUNS:
            w("| %s | 不成立（n=%d） | | | | | %d |" % (a, len(rs), len(rs)))
            continue
        us = [cpu[a][r]["user"] + cpu[a][r]["sys"] for r in rs]
        re_ = [cpu[a][r]["real"] for r in rs]
        ra = [(cpu[a][r]["user"] + cpu[a][r]["sys"]) / cpu[a][r]["real"] for r in rs if cpu[a][r]["real"] > 0]
        ds = [((cpu[a][r]["user"] + cpu[a][r]["sys"]) - (cpu["spin"][r]["user"] + cpu["spin"][r]["sys"])) * 1e6 / CPU_DIV
              for r in rs if r in cpu["spin"]]
        dcell = cell(ds) if len(ds) >= MIN_RUNS else "—"
        w("| %s | %s | %s | %s | %.1f | %s | %d |" % (a, cell(us, "%.2f"), cell(re_, "%.2f"), cell(ra, "%.3f"),
                                                     med(us) * 1e6 / CPU_DIV, dcell, len(rs)))
    w("")
    w("## 6. 試作のカウンタ（plain の run ごと。プロセス全体の累計）")
    for a in FARMS:
        for r in ROUNDS:
            p = recs[a].get(r)
            if p is None:
                continue
            c = p.get("proto5270_counters")
            extra = " spin_waits=%s spin_fallbacks=%s" % (p.get("replay_spin_waits"), p.get("replay_spin_fallbacks"))
            if c:
                w("- r%d %s:%s %s" % (r, a, extra, json.dumps(c, sort_keys=True)))
            elif a != "wait":
                w("- r%d %s:%s" % (r, a, extra))
    w("")
    w("A′ の sleep（plain の run ごと。sleep 1 回あたりの平均）:")
    for r in ROUNDS:
        c = (recs["aprime"].get(r) or {}).get("proto5270_counters") or {}
        n = c.get("sleeps", 0)
        if n:
            w("- r%d aprime: sleeps %d・sleep 平均 %.1f µs・起き遅れ平均 %.1f µs・寝過ごし %d（%.1f%%）・予想なし %d" % (
                r, n, c.get("sleep_us_total", 0) / n, c.get("oversleep_us_total", 0) / n, c.get("overshoots", 0),
                100.0 * c.get("overshoots", 0) / n, c.get("no_prediction", 0)))
    w("")
    w("## 7. 段階 2 の一致検査（event の時点で読んだ値と確認後に読み直した値の bit 比較）")
    tot = {"chk_steps": 0, "chk_steps_mismatch": 0, "chk_elems": 0, "chk_elems_mismatch": 0,
           "chk_steps_pre_terminal": 0}

    def add_chk(label, p, bad=None):
        if bad:
            w("- %s: 無効（%s）。件数は合計に加えない" % (label, ", ".join(bad)))
            return
        c = (p or {}).get("proto5270_counters") or {}
        if not c:
            w("- %s: 記録なし" % label)
            return
        w("- %s: steps %d（うち不一致 %d・読む直前に cb が終端状態の前 %d）・要素 %d（うち不一致 %d）・event を status の Completed より先に観測 %d / event 待ち %d" % (
            label, c.get("chk_steps", 0), c.get("chk_steps_mismatch", 0), c.get("chk_steps_pre_terminal", 0),
            c.get("chk_elems", 0), c.get("chk_elems_mismatch", 0), c.get("event_seen_before_completed", 0),
            c.get("event_waits", 0)))
        for k in tot:
            tot[k] += c.get(k, 0)
    for r in ROUNDS:
        if r in recs["stage2check"]:
            add_chk("r%d stage2check（plain）" % r, recs["stage2check"][r])
    add_chk("r0 long（stage2check・%d step）" % LONG_STEPS, lp, lbad)
    add_chk("verify stage2check", verify["stage2check"][0], verify["stage2check"][1])
    w("- 合計: steps %d（不一致 %d・読む直前に終端状態の前 %d）・要素 %d（不一致 %d）" % (
        tot["chk_steps"], tot["chk_steps_mismatch"], tot["chk_steps_pre_terminal"], tot["chk_elems"],
        tot["chk_elems_mismatch"]))
    for r in ROUNDS:
        if r in recs["stage2"]:
            c = recs["stage2"][r].get("proto5270_counters") or {}
            w("- r%d stage2（検査なし）: s2_steps %d・読む直前に終端状態の前 %d・event を Completed より先に観測 %d" % (
                r, c.get("s2_steps", 0), c.get("s2_steps_pre_terminal", 0), c.get("event_seen_before_completed", 0)))
    return "\n".join(out) + "\n"


def self_test():
    import tempfile
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "steps"))
    os.makedirs(os.path.join(d, "k"))
    log = []

    def fa(arm, steps=STEPS_PLAIN, us=5000.0):
        e = WARMUP + steps - 2
        p = {"kind": "step", "steps": steps, "step_us_median": us, "loss_first": 2.0, "all_finite": True,
             "pad_row_zero": True, "replay": "on", "replay_applied_steps": steps, "replay_eager_steps": 0,
             "replay_waits_per_step_min": 2, "replay_waits_per_step_max": 2, "replay_batches_per_step_min": 2,
             "replay_batches_per_step_max": 2, "replay_steps_diverged": 0, "replay_shadows_mismatched": 0,
             "replay_fallbacks": FALLBACK_OK, "replay_lowering": "b", "replay_nonfinite": "gpu",
             "replay_prefetch": "l2", "replay_prefetch_staged": e, "replay_prefetch_hits": e,
             "replay_prefetch_discarded": {}}
        if arm != "wait":
            p.update(replay_wait="spin", replay_spin_waits=140, replay_spin_fallbacks=0)
        if arm in PROTO:
            n = steps + WARMUP - 1
            c = {k: 0 for k in ["sleeps", "enqueued", "signals", "event_waits", "s2_steps", "unconfirmed_reads",
                                "chk_steps", "chk_elems", "chk_elems_mismatch", "chk_steps_mismatch",
                                "chk_steps_pre_terminal", "invariant_i_violations"] + EVENT_ZERO}
            if arm == "aprime":
                c["sleeps"] = 2 * n
            elif arm == "g":
                c["enqueued"] = 2 * n
            else:
                c.update(signals=2 * n, event_waits=n, s2_steps=n, unconfirmed_reads=n)
                if arm == "stage2check":
                    c.update(chk_steps=n, chk_elems=1000 * n)
            p.update(proto5270=PROTO[arm], proto5270_counters=c)
        return p
    for r in ROUNDS:
        for a in ARMS:
            if a in MARMS:
                p = {"device": "gpu", "mode": "step_compile", "n": 60, "all_finite": True, "step_us_median": 5200.0 + r}
            else:
                p = fa(a, us=5300.0 + r + (0 if a != "aprime" else 100))
            with open(os.path.join(d, "steps", "r%d-%s.jsonl" % (r, a)), "w") as f:
                f.write(json.dumps(p) + "\n")
            with open(os.path.join(d, "steps", "r%d-%s.time" % (r, a)), "w") as f:
                f.write("real=0.43 user=%.2f sys=0.01\n" % (0.4 if a != "wait" else 0.03))
            log.append("2026-01-01T00:00:00Z done r%d %s" % (r, a))
    for a in FARMS:
        v = fa(a, steps=VERIFY_STEPS)
        n = VERIFY_STEPS
        v.update(kind="verify_replay", **{"pass": True}, mismatch_elems=0, replayed_steps=n - 1,
                 replay_prefetch_staged=2 * (n - 2), replay_prefetch_hits=n - 2,
                 replay_prefetch_discarded={"export": n - 2})
        with open(os.path.join(d, "k", "verify-replay-%s.jsonl" % a), "w") as f:
            f.write(json.dumps(v) + "\n")
    with open(os.path.join(d, "steps", "r0-long.jsonl"), "w") as f:
        f.write(json.dumps(fa("stage2check", steps=LONG_STEPS)) + "\n")
    log.append("2026-01-01T00:00:00Z done r0 long")
    with open(os.path.join(d, "driver.log"), "w") as f:
        f.write("\n".join(log) + "\n")
    s = aggregate(d)
    assert "## 1. hard 条件の不成立\n- なし" in s, s
    assert "aprime が長い" in s, s
    # hard 条件の伝播: G のカウンタが 0 なら G を含む比較は判定不能。
    p = fa("g", us=5301.0)
    p["proto5270_counters"]["enqueued"] = 0
    with open(os.path.join(d, "steps", "r1-g.jsonl"), "w") as f:
        f.write(json.dumps(p) + "\n")
    s = aggregate(d)
    assert "enqueued が 0" in s and "| 判定 | g − spin | — | — | — | 判定不能" in s, s
    # ゲート未通過（done なし）。
    with open(os.path.join(d, "driver.log"), "w") as f:
        f.write("\n".join(x for x in log if "r2 stage2 " not in x + " ") + "\n")
    s = aggregate(d)
    assert "r2 stage2: driver.log に done なし" in s, s
    # loss_first の欠落・非有限は該当腕の hard 不成立（比較から黙って外さない）。
    for bad_loss in (None, "x", float("nan"), True):
        p = fa("g", us=5301.0)
        p["loss_first"] = bad_loss
        with open(os.path.join(d, "steps", "r1-g.jsonl"), "w") as f:
            f.write(json.dumps(p) + "\n")
        s = aggregate(d)
        assert "r1 g: loss_first が有限の数値でない" in s and "| 判定 | g − spin | — | — | — | 判定不能" in s, s
    p = fa("g", us=5301.0)
    del p["loss_first"]
    with open(os.path.join(d, "steps", "r1-g.jsonl"), "w") as f:
        f.write(json.dumps(p) + "\n")
    assert "r1 g: loss_first が有限の数値でない（None）" in aggregate(d)
    # 長い一致検査・verify の stage2check が無効なら件数を合計に加えない。
    p = fa("g", us=5301.0)
    with open(os.path.join(d, "steps", "r1-g.jsonl"), "w") as f:
        f.write(json.dumps(p) + "\n")
    with open(os.path.join(d, "driver.log"), "w") as f:
        f.write("\n".join(log) + "\n")
    s = aggregate(d)
    assert "合計: steps 3423（" in s, s
    lp = fa("stage2check", steps=LONG_STEPS)
    lp["all_finite"] = False
    with open(os.path.join(d, "steps", "r0-long.jsonl"), "w") as f:
        f.write(json.dumps(lp) + "\n")
    s = aggregate(d)
    assert "r0 long（stage2check・3000 step）: 無効（all_finite）。件数は合計に加えない" in s, s
    assert "合計: steps 414（" in s, s
    v = json.loads(open(os.path.join(d, "k", "verify-replay-stage2check.jsonl")).read())
    v["mismatch_elems"] = 1
    with open(os.path.join(d, "k", "verify-replay-stage2check.jsonl"), "w") as f:
        f.write(json.dumps(v) + "\n")
    s = aggregate(d)
    assert "verify stage2check: 無効（mismatch/replayed）。件数は合計に加えない" in s, s
    assert "合計: steps 345（" in s, s
    # wait に試作のキーがあれば不成立。
    p = fa("wait")
    p["proto5270"] = "x"
    assert proto_ok(p, "wait")
    # 一致検査の不一致は hard ではなく記録（集計に出る）。
    p = fa("stage2check")
    p["proto5270_counters"]["chk_elems_mismatch"] = 3
    assert not proto_ok(p, "stage2check")
    for root, _dirs, files in os.walk(d, topdown=False):
        for fn in files:
            os.remove(os.path.join(root, fn))
        os.rmdir(root)
    print("self-test ok")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "self-test":
        self_test()
    elif len(sys.argv) == 3 and sys.argv[1] == "aggregate":
        sys.stdout.write(aggregate(sys.argv[2]))
    else:
        sys.exit(__doc__)
