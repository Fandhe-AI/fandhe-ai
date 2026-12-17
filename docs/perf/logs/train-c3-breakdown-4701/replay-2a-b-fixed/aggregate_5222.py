#!/usr/bin/env python3
"""#5222: 段 2a の下ろし方 A・B の測定（PROCEDURE.txt の判定規則）を集計する。標準ライブラリのみ。

使い方: aggregate_5222.py <replay-2a-b-fixed ディレクトリ> <framework-compare ディレクトリ>
- <replay-2a-b-fixed>/steps/r{1..5}-<arm>.jsonl と <replay-2a-b-fixed>/trace/{eager,replaya,replayb}-r{1..3}-{a,b}/ を読む。
- 判定規則は PROCEDURE.txt を正とする（閾値は置かない）。判定は丸め前の µs で行い、表示だけを丸める。
- eager の trace は summarize_gpu_trace_c3_4972.py（第 2 引数の下）、再生の trace は ../replay-2a/summarize_replay_5182.py。
"""
import json
import os
import statistics
import sys

ARMS = ["eager-metal", "replay-a-metal", "replay-b-metal", "cpu",
        "mlx-cpu-step", "mlx-cpu-step_compile", "mlx-gpu-step", "mlx-gpu-step_compile"]
REPLAY = {"replay-a-metal": None, "replay-b-metal": "b"}
ROUNDS = [1, 2, 3, 4, 5]
FALLBACK_OK = {"state_not_imported": 1}
HERE = os.path.dirname(os.path.abspath(__file__))


def read_line(path):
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


def fmt_ms(us):
    return "%.3f" % (us / 1000.0)


def replay_ok(p, n):
    return (p.get("replay") == "on" and p.get("replay_applied_steps") == n and p.get("replay_eager_steps") == 0
            and p.get("replay_waits_per_step_min") == 2 and p.get("replay_waits_per_step_max") == 2
            and p.get("replay_batches_per_step_min") == 2 and p.get("replay_batches_per_step_max") == 2
            and p.get("replay_steps_diverged") == 0 and p.get("replay_shadows_mismatched") == 0
            and p.get("replay_fallbacks") == FALLBACK_OK)


def lowering_ok(arm, p):
    want = REPLAY[arm]
    return ("replay_lowering" not in p) if want is None else (p.get("replay_lowering") == want)


def verdict(d, s, ok):
    return "判定不能" if not ok else ("短縮" if d > s else ("悪化" if d < -s else "差なし"))


def main(root, sc):
    steps = os.path.join(root, "steps")
    data = {}
    for r in ROUNDS:
        for a in ARMS:
            p = os.path.join(steps, "r%d-%s.jsonl" % (r, a))
            if os.path.exists(p):
                data[(r, a)] = read_line(p)
    rounds_ok = [r for r in ROUNDS if all((r, a) in data for a in ARMS)]
    hard = []

    def need(cond, msg):
        hard.append((bool(cond), msg))

    need(len(rounds_ok) >= 3, "round が 3 以上（完了 %d）" % len(rounds_ok))
    for (r, a), m in sorted(data.items()):
        need(m.get("all_finite") is True, "r%d %s all_finite" % (r, a))
        n_key = "n" if a.startswith("mlx") else "steps"
        need(m.get(n_key) == 60, "r%d %s 計測 step 数が 60（%s=%s）" % (r, a, n_key, m.get(n_key)))
        if not a.startswith("mlx"):
            need(m.get("pad_row_zero") is True, "r%d %s pad_row_zero" % (r, a))
    for r in rounds_ok:
        e = data[(r, "eager-metal")]
        need("replay" not in e, "r%d eager-metal は --replay off" % r)
        for a in REPLAY:
            p = data[(r, a)]
            need(loss_close(e["loss_first"], p["loss_first"]), "r%d loss_first eager=%s %s=%s" % (r, e["loss_first"], a, p["loss_first"]))
            need(replay_ok(p, 60), "r%d %s 全 step 再生・待ち 2・batch 2・diverged 0・影の不一致 0・fallbacks=%s" % (r, a, p.get("replay_fallbacks")))
            need(lowering_ok(a, p), "r%d %s replay_lowering=%s" % (r, a, p.get("replay_lowering")))
    all_ok = all(c for c, _ in hard)
    vals = {a: [data[(r, a)]["step_us_median"] for r in rounds_ok] for a in ARMS}
    rng = {a: (min(v), max(v)) for a, v in vals.items() if v}
    med = {a: statistics.median(v) for a, v in vals.items() if v}
    spread = {a: rng[a][1] - rng[a][0] for a in rng}
    print("## step 時間（ms。round の値の中央値、括弧は min–max。round %s）" % rounds_ok)
    print("| arm | med | min–max |\n| --- | --- | --- |")
    for a in ARMS:
        if a in med:
            print("| %s | %s | %s–%s |" % (a, fmt_ms(med[a]), fmt_ms(rng[a][0]), fmt_ms(rng[a][1])))
    print("\n## round ごとの値（µs）\n| round | " + " | ".join(ARMS) + " |\n| --- |" + " --- |" * len(ARMS))
    for r in rounds_ok:
        print("| %d | " % r + " | ".join("%.1f" % data[(r, a)]["step_us_median"] for a in ARMS) + " |")
    print("\n## 対ごとの差と判定（hard 条件が 1 つでも不成立なら判定不能。下の「hard 条件」を参照）")
    pairs = [("主", "replay-a-metal", "replay-b-metal"), ("副", "eager-metal", "replay-a-metal"), ("副", "eager-metal", "replay-b-metal")]
    for kind, x, y in pairs:
        if x in med and y in med:
            d = med[x] - med[y]
            s = max(spread[x], spread[y])
            print("%s: Δ = med(%s) − med(%s) = %.1f µs（%.1f%%）、S_pair = %.1f µs（%s %.1f・%s %.1f）、判定 = %s" % (
                kind, x, y, d, 100.0 * d / med[x], s, x, spread[x], y, spread[y], verdict(d, s, all_ok)))
    print("\n## 比（同じ回・同じ機体。med ÷ med）")
    for a in ("eager-metal", "replay-a-metal", "replay-b-metal"):
        if a in med and "cpu" in med:
            print("%s: ÷ cpu = %.3f  ÷ MLX GPU step = %.3f  ÷ MLX GPU step_compile = %.3f" % (
                a, med[a] / med["cpu"], med[a] / med["mlx-gpu-step"], med[a] / med["mlx-gpu-step_compile"]))
    if "cpu" in med:
        print("cpu: ÷ MLX CPU step = %.3f  ÷ MLX CPU step_compile = %.3f  ÷ MLX GPU step = %.3f  ÷ MLX GPU step_compile = %.3f" % (
            med["cpu"] / med["mlx-cpu-step"], med["cpu"] / med["mlx-cpu-step_compile"],
            med["cpu"] / med["mlx-gpu-step"], med["cpu"] / med["mlx-gpu-step_compile"]))
    print("\n## hard 条件（step 時間の run）")
    for c, m in hard:
        if not c:
            print("不成立: " + m)
    print("成立 %d / %d" % (sum(1 for c, _ in hard if c), len(hard)))

    sys.path.insert(0, sc)
    sys.path.insert(0, os.path.join(HERE, "..", "replay-2a"))
    import summarize_gpu_trace_c3_4972 as S
    import summarize_replay_5182 as R
    tr = os.path.join(root, "trace")
    print("\n## GPU 稼働（Metal System Trace。run の値は intact step／組の中央値、経路の値は run の中央値）")
    gmed = {}
    for path in ("eager", "replaya", "replayb"):
        rows, bad, losses = [], [], []
        for r in (1, 2, 3):
            for ab in ("a", "b"):
                d = os.path.join(tr, "%s-r%d-%s" % (path, r, ab))
                if not os.path.isdir(d):
                    bad.append("%s 欠落" % os.path.basename(d))
                    continue
                try:
                    if path == "eager":
                        o = S.summarize_run(d, 10)
                        _, _, meta = S.load_run(d)
                        ok = (o["steps_found"] == 50 and o["steps_executed"] == 50 and o["steps_measured"] >= 15
                              and abs(o["wall"] / 1000.0 - o["jsonl_step_us"]) / o["jsonl_step_us"] <= 0.05
                              and "replay" not in meta)
                        rows.append((o["busy"] / 1000.0, o["wall"] / 1000.0, o["n_cb"], meta))
                    else:
                        o = R.summarize(d)
                        meta = R.read_step(d)
                        arm = "replay-a-metal" if path == "replaya" else "replay-b-metal"
                        ok = (o["valid_k_only"] and o["applied"] == 40 and o["eager"] == 0 and o["waits"] == (2, 2)
                              and o["diverged"] == 0 and o["shadow_mis"] == 0 and o["fallbacks"] == FALLBACK_OK
                              and lowering_ok(arm, meta))
                        rows.append((o["G_us"], o["period_us"], o["k"], meta))
                    m = rows[-1][3]
                    if not (ok and m.get("all_finite") is True and m.get("pad_row_zero") is True):
                        bad.append("%s 無効" % os.path.basename(d))
                except Exception as e:  # 壊れた trace・欠けた列は無効として扱い、G を推定で埋めない
                    bad.append("%s 読めない（%s）" % (os.path.basename(d), type(e).__name__))
                    continue
                losses.append(m.get("loss_first"))
        if rows:
            ncb = sorted(set(r[2] for r in rows))
            if len(ncb) != 1:
                bad.append("cb 数/step が run で異なる %s" % ncb)
            if len(set(losses)) != 1:
                bad.append("loss_first が run で異なる %s" % sorted(set(losses)))
        if bad or not rows:
            # 不成立の経路は G を出さず、比・経路間差からも外す（PROCEDURE.txt §2）。
            print("%s: G 不成立（推定で埋めない）" % path)
        else:
            g = [r[0] for r in rows]
            w = [r[1] for r in rows]
            gmed[path] = statistics.median(g)
            print("%s: run %d 本。G 中央値 %.1f µs（min %.1f・max %.1f）、wall/周期 %.1f〜%.1f µs、cb 数/step %s、run 別 G %s" % (
                path, len(rows), gmed[path], min(g), max(g), min(w), max(w), ncb, ["%.1f" % x for x in g]))
            if "cpu" in med:
                print("  G ÷ cpu med = %.3f（cpu med %.1f µs）、G ÷ 5550 µs（§30.2 の CPU）= %.3f" % (
                    gmed[path] / med["cpu"], med["cpu"], gmed[path] / 5550.0))
            if "mlx-gpu-step" in med:
                print("  G ÷ MLX GPU step = %.3f" % (gmed[path] / med["mlx-gpu-step"]))
        print("  trace の無効・不一致: %s" % (bad if bad else "なし"))
    diffs = ["G(%s) − G(%s) = %.1f µs" % (x, y, gmed[x] - gmed[y])
             for x, y in (("replaya", "replayb"), ("replaya", "eager"), ("replayb", "eager"))
             if x in gmed and y in gmed]
    if diffs:
        print("、".join(diffs))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
