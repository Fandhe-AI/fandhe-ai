#!/usr/bin/env python3
"""summarize_cmdbuf_fixed_cost_4990.py の単体テスト（標準ライブラリのみ）。実行: python3 -I -m unittest <このファイル>。"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_cmdbuf_fixed_cost_4990 as S  # noqa: E402

MS = 1_000_000


def synth(rnd, drop_gpu_for_empty=False):
    """期待どおりの区切りを持つ合成 cb 列。条件間は 200 ms、cb 間は 1 ms。"""
    cbs, t = [], 0
    for name, n in S.expected_segments(rnd):
        t += 200 * MS
        for i in range(n):
            t += MS
            if drop_gpu_for_empty and "empty" in name:
                cbs.append((t, 10_000, None, None, t + 300_000))
            else:
                cbs.append((t, 10_000, t + 200_000, 50_000, t + 300_000))
    return cbs


class CheckTraceRowsTest(unittest.TestCase):
    def test_ok(self):
        self.assertEqual(S.check_trace_rows(synth(1, drop_gpu_for_empty=True), 1), [])

    def test_zero_rows(self):
        self.assertEqual(S.check_trace_rows([], 1), ["export が 0 行"])

    def test_missing_completed_detected(self):
        cbs = synth(1)
        cbs[5] = cbs[5][:4] + (None,)
        self.assertTrue(any("完了通知" in b for b in S.check_trace_rows(cbs, 1)))

    def test_missing_gpu_for_small_detected(self):
        cbs = synth(1)
        n = 50 + 200 * 5  # warmup と sync-empty 5 条件の後が sync-small の先頭
        cbs[n] = (cbs[n][0], cbs[n][1], None, None, cbs[n][4])
        self.assertTrue(any("GPU 区間" in b for b in S.check_trace_rows(cbs, 1)))


class SegmentTest(unittest.TestCase):
    def test_split_matches_expected(self):
        seg = S.segment_by_expected(synth(1), 1)
        self.assertEqual(len(seg), 15)
        self.assertEqual(len(seg["warmup"]), 50)

    def test_rotation_order(self):
        names = [n for n, _ in S.expected_segments(3)]
        self.assertEqual(names[1], S.conds()[2][0])

    def test_count_mismatch_fails(self):
        with self.assertRaises(ValueError):
            S.segment_by_expected(synth(1)[:-1], 1)

    def test_boundary_mismatch_fails(self):
        cbs = synth(1)
        s, d, a, b, c = cbs[60]
        cbs[60] = (s + 300 * MS, d, a, b, c)
        with self.assertRaises(ValueError):
            S.segment_by_expected(sorted(cbs), 1)


class MetricTest(unittest.TestCase):
    def test_missing_gpu_rows_kept(self):
        seg = S.segment_by_expected(synth(1, drop_gpu_for_empty=True), 1)
        cond = [c for c in S.conds() if c[0] == "sync-empty-g0"][0]
        m = S.trace_metrics(cond, seg["sync-empty-g0"])
        self.assertEqual(m["commit_to_gpu"], [])
        self.assertEqual(len(m["round_trip"]), 200)

    def test_commit_to_gpu_value(self):
        seg = S.segment_by_expected(synth(1), 1)
        cond = [c for c in S.conds() if c[0] == "sync-small-g0"][0]
        m = S.trace_metrics(cond, seg["sync-small-g0"])
        self.assertAlmostEqual(S.med(m["commit_to_gpu"]), 0.19)
        self.assertAlmostEqual(S.med(m["gpu_to_done"]), 0.05)

    def test_agg_median_and_range(self):
        a = S.agg([1.0, 3.0, 2.0, None])
        self.assertEqual(a[:3], (2.0, 1.0, 3.0))
        self.assertIsNone(S.agg([None]))

    def test_verdict_boundaries(self):
        self.assertEqual(S.ratio_verdict(0.8), "一致")
        self.assertEqual(S.ratio_verdict(1.25), "一致")
        self.assertEqual(S.ratio_verdict(0.79), "不一致")
        self.assertEqual(S.ratio_verdict(1.26), "不一致")


class HostCheckTest(unittest.TestCase):
    def row(self, **kw):
        r = dict(cond="sync-small-g0", warmup=False, mode="sync", kind="small", k=1, idx=0, status=4,
                 host_pre_commit=1.0, host_post_commit=1.1, host_post_wait=2.0, gpu_start=1.2, gpu_end=1.5)
        r.update(kw)
        return r

    def test_ok_and_violations(self):
        self.assertEqual(S.check_host_rows([self.row()]), [])
        self.assertTrue(S.check_host_rows([self.row(status=2)]))
        self.assertTrue(S.check_host_rows([self.row(gpu_start=0.0)]))
        self.assertTrue(S.check_host_rows([self.row(gpu_end=3.0)]))

    def burst(self, **over):
        rows = []
        for i in range(2):
            rows.append(self.row(cond="burst-small-k2", mode="burst", k=2, idx=i,
                                 host_post_wait=2.0 if i == 1 else None))
        rows[0].update(over)
        return rows

    def test_burst_violations(self):
        self.assertEqual(S.check_host_rows(self.burst()), [])
        self.assertTrue(S.check_host_rows(self.burst(gpu_start=0.0)))
        self.assertTrue(S.check_host_rows(self.burst(gpu_start=0.5)))
        self.assertTrue(S.check_host_rows(self.burst(gpu_start=1.6, gpu_end=1.5)))
        self.assertTrue(S.check_host_rows(self.burst(gpu_end=2.5)))


class LayoutTest(unittest.TestCase):
    def test_empty_dir_fails_closed(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(S.check_layout(d))
            self.assertEqual(S.check_probe(d), ["probe/ が空または存在しない"])
            self.assertEqual(S.cmd_check(d), 1)

    def test_probe_availability_defaults_to_na(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(S.probe_empty_gpu_available(d))

    def test_blank_empty_gpu(self):
        c = [x for x in S.conds() if x[0] == "sync-empty-g0"][0]
        m = {"commit_to_gpu": [1.0], "gpu_to_done": [1.0], "round_trip": [1.0]}
        self.assertEqual(S.blank_empty_gpu(c, dict(m), False)["commit_to_gpu"], [])
        self.assertEqual(S.blank_empty_gpu(c, dict(m), True)["commit_to_gpu"], [1.0])


if __name__ == "__main__":
    unittest.main()
