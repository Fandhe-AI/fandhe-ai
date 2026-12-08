#!/usr/bin/env python3
"""summarize_cb_idle_c3_4991.py の単体テスト（標準ライブラリのみ）。実行: python3 -I -B <このファイル>。"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_cb_idle_c3_4991 as S  # noqa: E402
import summarize_gpu_trace_c3_4972 as B  # noqa: E402


def tiny(t):
    # (sub_start, sub_dur, gpu_start, gpu_dur, latency, completed)
    return (t, 1000, t + 5000, 10_000, 0, t + 20_000)


class Metrics(unittest.TestCase):
    def test_definitions_match_hand_calc(self):
        big = lambda t: (t, 2000, t + 12_000, 100_000, 0, t + 130_000)  # noqa: E731
        cbs = []
        t = 0
        for _ in range(3):  # 3 step: [big, tiny, tiny, tiny]
            cbs.append(big(t))
            t += 200_000
            for _ in range(3):
                cbs.append(tiny(t))
                t += 50_000
        steps, tail = B.segment_steps(cbs)
        self.assertEqual(len(steps), 3)
        m = B.step_metrics(cbs, [], steps, cbs[tail][0] if tail < len(cbs) else None, 1)
        p0 = m[0]["pos"][0]
        prev = cbs[3]  # 前の step 末尾の tiny
        c = cbs[4]
        self.assertEqual(p0["wait_pre"], c[2] - (c[0] + c[1]))
        self.assertEqual(p0["wait_pre"], 10_000)
        self.assertEqual(p0["notify"], c[5] - (c[2] + c[3]))
        self.assertEqual(p0["notify"], 18_000)
        self.assertEqual(p0["build"], c[0] - prev[5])
        self.assertEqual(p0["gap_before"], c[2] - (prev[2] + prev[3]))

    def test_ms_to_ns(self):
        self.assertEqual(S.ms_to_ns(0.213), 213000.0)

    def test_code_of_rotation(self):
        self.assertEqual([S.code_of("add", p) for p in (0, 3, 4, 15)], [13, 16, 1, 12])
        self.assertEqual([S.code_of("fill", p) for p in (0, 3, 4, 21)], [19, 22, 1, 18])


class Assign(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(S.assign(0), (0, 0))
        self.assertEqual(S.assign(100), (0, 0))
        self.assertEqual(S.assign(125), (0, 0))  # 同点は小さい側
        self.assertEqual(S.assign(300), (250, 250))
        self.assertEqual(S.assign(1000), (1000, 1000))
        self.assertEqual(S.assign(1001), (1000, 5000))
        self.assertEqual(S.assign(4999), (1000, 5000))
        self.assertEqual(S.assign(5000), (5000, 5000))
        self.assertEqual(S.assign(30000), (5000, 5000))


def fx():
    row = lambda c, g: {"commit_to_gpu": (c, 0, 0), "gpu_to_done": (g, 0, 0)}  # noqa: E731
    return {0: row(200, 100), 250: row(200, 100), 1000: row(200, 100), 5000: row(600, 150)}


def step(obs):
    """obs: [(build_ns, wait_pre_ns, notify_ns)]"""
    return {"pos": [{"build": b, "gap_before": b, "wait_pre": w, "notify": n} for b, w, n in obs]}


class Explain(unittest.TestCase):
    def test_signed_residual_not_clamped(self):
        s = step([(500_000, 100, 50), (500_000, 300, 160)])
        r = S.explain_step(s, fx())["wait_pre"]["lo"]
        self.assertEqual((r["obs"], r["fixed"]), (400, 400))
        self.assertEqual((r["expl"], r["pos"], r["neg"]), (300, 100, 100))
        self.assertEqual(r["obs"] - r["fixed"], r["pos"] - r["neg"])

    def test_identity_and_unmeasured_bounds(self):
        s = step([(2_000_000, 400, 120)])
        lo = S.explain_step(s, fx())["wait_pre"]["lo"]
        hi = S.explain_step(s, fx())["wait_pre"]["hi"]
        self.assertEqual((lo["fixed"], hi["fixed"]), (200, 600))
        self.assertEqual((lo["pos"], hi["pos"]), (200, 0))
        self.assertEqual((lo["neg"], hi["neg"]), (0, 200))
        for r in (lo, hi):
            self.assertEqual(r["obs"], r["expl"] + r["pos"])

    def test_median_of_step_sums_vs_sum_of_position_medians(self):
        # 位置 0 と 1 で小さい値が別 step に出る。位置中央値の和 (1+1=2) と step 和の中央値 (3) は異なる。
        steps = [{"pos": [{"k": 1}, {"k": 2}], "sums": {"k": 3}},
                 {"pos": [{"k": 2}, {"k": 1}], "sums": {"k": 3}},
                 {"pos": [{"k": 1}, {"k": 1}], "sums": {"k": 2}}]
        pos_sum = sum(S.run_pos_median(steps, p, "k") for p in range(2))
        self.assertEqual(pos_sum, 2)
        self.assertEqual(S.med([s["sums"]["k"] for s in steps]), 3)


class Eq(unittest.TestCase):
    def test_eq_values_skip_first_and_none(self):
        cbs = [(0, 10, 100, 50, 200), (300, 10, 400, 50, 500), (600, 10, None, None, 700), (900, 10, 950, 50, None)]
        b, g = S.eq_values(cbs)
        self.assertEqual(b, [100, 100, 200])  # 300-200, 600-500, 900-700
        self.assertEqual(g, [250])  # 400-(100+50)。後続は GPU 側が None で除く。最後の cb は直前の GPU が None


class Labels(unittest.TestCase):
    def test_mismatch_fails(self):
        ok = [list(S.L.EXPECTED["add"])]
        S.check_labels(ok, "add", "x")
        bad = [list(S.L.EXPECTED["add"])]
        bad[0][0] = "gemm_bias_act_strided"
        with self.assertRaises(SystemExit):
            S.check_labels(bad, "add", "x")
        with self.assertRaises(SystemExit):
            S.check_labels([], "add", "x")


if __name__ == "__main__":
    unittest.main()
