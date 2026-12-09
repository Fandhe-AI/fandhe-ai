#!/usr/bin/env python3
"""summarize_gpu_power_c3_5000.py の単体テスト（標準ライブラリのみ）。実行: python3 -B <このファイル>。"""
import gzip
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_gpu_power_c3_5000 as S  # noqa: E402

# Mac mini（Apple M4・macOS 27）の C3 add の記録（r1/b-c3-add-1）から切り出した実物の 2 サンプル。
REAL = """Machine model: Mac16,10
OS version: 26A434
Boot arguments: 
Boot time: <redacted>





*** Sampled system activity (Wed Dec  9 07:24:27 2026 +0900) (103.66ms elapsed) ***


**** GPU usage ****

GPU HW active frequency: 1567 MHz
GPU HW active residency:  97.36% (338 MHz: .85% 618 MHz:   0% 796 MHz:   0% 928 MHz:   0% 952 MHz:   0% 1056 MHz:   0% 1053 MHz:   0% 1170 MHz:   0% 1152 MHz:   0% 1278 MHz:   0% 1204 MHz:   0% 1338 MHz:   0% 1326 MHz:   0% 1470 MHz: .06% 1578 MHz:  96%)
GPU SW requested state: (P1 :   0% P2 :   0% P3 :   0% P4 :   0% P5 :   0% P6 :   0% P7 :   0% P8 :   0% P9 :   0% P10 : 100% P11 :   0% P12 :   0% P13 :   0% P14 :   0% P15 :   0%)
GPU SW state: (SW_P1 : .85% SW_P2 :   0% SW_P3 :   0% SW_P4 :   0% SW_P5 :   0% SW_P6 :   0% SW_P7 :   0% SW_P8 :   0% SW_P9 : .06% SW_P10 :  96% SW_P11 :   0% SW_P12 :   0% SW_P13 :   0% SW_P14 :   0% SW_P15 :   0%)
GPU idle residency:   2.64%
GPU Power: 6087 mW



*** Sampled system activity (Wed Dec  9 07:24:27 2026 +0900) (103.77ms elapsed) ***


**** GPU usage ****

GPU HW active frequency: 1568 MHz
GPU HW active residency:  97.07% (338 MHz: .81% 618 MHz:   0% 796 MHz:   0% 928 MHz:   0% 952 MHz:   0% 1056 MHz:   0% 1053 MHz:   0% 1170 MHz:   0% 1152 MHz:   0% 1278 MHz:   0% 1204 MHz:   0% 1338 MHz:   0% 1326 MHz:   0% 1470 MHz:   0% 1578 MHz:  96%)
GPU SW requested state: (P1 :   0% P2 :   0% P3 :   0% P4 :   0% P5 :   0% P6 :   0% P7 :   0% P8 :   0% P9 :   0% P10 : 100% P11 :   0% P12 :   0% P13 :   0% P14 :   0% P15 :   0%)
GPU SW state: (SW_P1 : .81% SW_P2 :   0% SW_P3 :   0% SW_P4 :   0% SW_P5 :   0% SW_P6 :   0% SW_P7 :   0% SW_P8 :   0% SW_P9 :   0% SW_P10 :  96% SW_P11 :   0% SW_P12 :   0% SW_P13 :   0% SW_P14 :   0% SW_P15 :   0%)
GPU idle residency:   2.93%
GPU Power: 5878 mW



"""


def sample(elapsed=100.0, freqs=None, idle=None, power=1000, freq_mhz=1578):
    """合成の 1 サンプル。freqs は [(MHz, %)]。active は freqs の和。"""
    freqs = freqs or [(338, 0), (1578, 50)]
    act = sum(p for _, p in freqs)
    idle = 100 - act if idle is None else idle
    items = " ".join(f"{f} MHz: {p}%" for f, p in freqs)
    states = " ".join(f"P{i + 1} : {p}%" for i, (_, p) in enumerate(freqs))
    sw = " ".join(f"SW_P{i + 1} : {p}%" for i, (_, p) in enumerate(freqs))
    return (f"*** Sampled system activity (Wed Dec  9 07:24:27 2026 +0900) ({elapsed}ms elapsed) ***\n\n"
            f"**** GPU usage ****\n\nGPU HW active frequency: {freq_mhz} MHz\n"
            f"GPU HW active residency:  {act:.2f}% ({items})\n"
            f"GPU SW requested state: ({states})\nGPU SW state: ({sw})\n"
            f"GPU idle residency:  {idle:.2f}%\nGPU Power: {power} mW\n\n")


class ParseTest(unittest.TestCase):
    def test_real_excerpt(self):
        s = S.parse(REAL)
        self.assertEqual(len(s), 2)
        self.assertEqual(len(s[0]["freqs"]), 15)
        self.assertEqual(s[0]["freqs"][0], (338, 0.85))  # ".85%" は先頭の 0 なし
        self.assertEqual(s[0]["freqs"][-1], (1578, 96.0))
        self.assertAlmostEqual(s[0]["active"], 97.36)
        self.assertAlmostEqual(s[0]["idle"], 2.64)
        self.assertEqual(s[0]["power"], 6087)
        self.assertAlmostEqual(s[0]["elapsed_ms"], 103.66)
        self.assertEqual(s[0]["sw_req"][9], ("P10", 100.0))

    def test_unknown_line_fails(self):
        with self.assertRaises(ValueError):
            S.parse(REAL + "GPU Something new: 1\n")

    def test_unknown_header_fails(self):
        with self.assertRaises(ValueError):
            S.parse("Hostname: x\n" + sample())

    def test_missing_field_fails(self):
        txt = sample().replace("GPU Power: 1000 mW\n", "")
        with self.assertRaises(ValueError):
            S.parse(txt)

    def test_duplicate_field_fails(self):
        txt = sample().replace("GPU Power: 1000 mW\n", "GPU Power: 1000 mW\nGPU Power: 1 mW\n")
        with self.assertRaises(ValueError):
            S.parse(txt)

    def test_freq_order_mismatch_fails(self):
        txt = sample() + sample(freqs=[(1578, 50), (338, 0)])
        with self.assertRaises(ValueError):
            S.parse(txt)

    def test_state_order_mismatch_fails(self):
        for old, new in (("P1 : 0% P2 : 50%", "P2 : 50% P1 : 0%"), ("SW_P1 : 0% SW_P2 : 50%", "SW_P1 : 0%")):
            with self.subTest(old=old):
                txt = sample() + sample().replace(old, new)
                with self.assertRaises(ValueError):
                    S.parse(txt)

    def test_garbage_in_items_fails(self):
        txt = sample().replace("338 MHz: 0%", "338 MHz: 0% junk")
        with self.assertRaises(ValueError):
            S.parse(txt)


class AggregateTest(unittest.TestCase):
    def test_time_weighted(self):
        s = S.parse(sample(elapsed=100, freqs=[(338, 10), (1578, 0)], power=100)
                    + sample(elapsed=300, freqs=[(338, 0), (1578, 50)], power=500))
        a = S.aggregate(s)
        self.assertAlmostEqual(a["power"], (100 * 100 + 500 * 300) / 400)
        self.assertAlmostEqual(a["freq_res"][0], 2.5)
        self.assertAlmostEqual(a["freq_res"][1], 37.5)
        self.assertAlmostEqual(a["low_share"], 2.5 / 40 * 100)
        self.assertAlmostEqual(a["mean_freq"], (338 * 2.5 + 1578 * 37.5) / 40)
        self.assertAlmostEqual(a["idle"], (90 * 100 + 50 * 300) / 400)
        self.assertEqual(a["busy_samples"], 2)

    def test_zero_elapsed_fails(self):
        with self.assertRaises(ValueError):
            S.aggregate(S.parse(sample(elapsed=0)))

    def test_all_idle_has_no_freq(self):
        a = S.aggregate(S.parse(sample(freqs=[(338, 0), (1578, 0)])))
        self.assertIsNone(a["mean_freq"])
        self.assertIsNone(a["low_share"])


def agg(mean_freq, low_share):
    return {"mean_freq": mean_freq, "low_share": low_share}


def rounds(r1, r2):
    return {"r1": [r1], "r2": [r2]}


class JudgeTest(unittest.TestCase):
    def test_support_by_mean_freq(self):
        v, _ = S.judge({"sync-small-g1000": rounds(agg(1500, 5), agg(1490, 5)),
                        "sync-small-g5000": rounds(agg(900, 5), agg(910, 5))})
        self.assertEqual(v, "支持（間接）")

    def test_support_by_low_share(self):
        v, _ = S.judge({"sync-small-g1000": rounds(agg(1000, 10), agg(1000, 12)),
                        "sync-small-g5000": rounds(agg(1000, 40), agg(1000, 45))})
        self.assertEqual(v, "支持（間接）")

    def test_within_spread_is_undetermined(self):
        v, _ = S.judge({"sync-small-g1000": rounds(agg(1000, 10), agg(1200, 10)),
                        "sync-small-g5000": rounds(agg(900, 10), agg(1150, 10))})
        self.assertEqual(v, "判定不能")

    def test_one_round_against_is_undetermined(self):
        v, _ = S.judge({"sync-small-g1000": rounds(agg(1000, 10), agg(1000, 10)),
                        "sync-small-g5000": rounds(agg(900, 10), agg(1100, 10))})
        self.assertEqual(v, "判定不能")

    def test_no_negative_verdict(self):
        v, _ = S.judge({"sync-small-g1000": rounds(agg(900, 10), agg(900, 10)),
                        "sync-small-g5000": rounds(agg(1500, 0), agg(1500, 0))})
        self.assertEqual(v, "判定不能")

    def test_missing_round(self):
        v, _ = S.judge({"sync-small-g1000": {"r1": [agg(1500, 0)]}, "sync-small-g5000": {"r1": [agg(900, 30)]}})
        self.assertEqual(v, "判定不能")

    def test_two_records_in_one_round_is_undetermined(self):
        # r2 が欠け r1 に 2 記録ある場合は、r1・r2 として比べない
        v, _ = S.judge({"sync-small-g1000": {"r1": [agg(1500, 0), agg(1500, 0)]},
                        "sync-small-g5000": {"r1": [agg(900, 30), agg(900, 30)]}})
        self.assertEqual(v, "判定不能")

    def test_duplicate_in_round_is_undetermined(self):
        v, _ = S.judge({"sync-small-g1000": {"r1": [agg(1500, 0), agg(1500, 0)], "r2": [agg(1500, 0)]},
                        "sync-small-g5000": rounds(agg(900, 30), agg(900, 30))})
        self.assertEqual(v, "判定不能")


class CheckRunTest(unittest.TestCase):
    def make(self, root, n=600, timing=None, hold=None):
        d = os.path.join(root, "r1", "x")
        os.makedirs(d)
        with gzip.open(os.path.join(d, "powermetrics.txt.gz"), "wt") as f:
            f.write("Machine model: Mac16,10\n" + sample() * n)
        t = timing or "cond=sync-small-g1000 label=x\npm_end=t pm_rc=0\nload_end=t load_rc=0 load_alive_at_pm_end=1\n"
        with open(os.path.join(d, "timing.txt"), "w") as f:
            f.write(t)
        h = hold or {"hold": True, "cond": "sync-small-g1000", "n_cb": 1,
                     "host_commit_to_gpu_median": 0.0002, "host_round_trip_per_cb_median": 0.0003}
        with open(os.path.join(d, "hold.jsonl"), "w") as f:
            f.write(json.dumps({"meta": True}) + "\n" + json.dumps(h) + "\n")
        return d

    def test_ok(self):
        with tempfile.TemporaryDirectory() as r:
            cond, s, info = S.check_run(self.make(r))
            self.assertEqual(cond, "sync-small-g1000")
            self.assertEqual(len(s), 600)
            self.assertEqual(info["n_cb"], 1)

    def test_sample_count(self):
        with tempfile.TemporaryDirectory() as r:
            with self.assertRaises(ValueError):
                S.check_run(self.make(r, n=599))

    def test_load_ended_early(self):
        t = "cond=sync-small-g1000\npm_end=t pm_rc=0\nload_end=t load_rc=0 load_alive_at_pm_end=0\n"
        with tempfile.TemporaryDirectory() as r:
            with self.assertRaises(ValueError):
                S.check_run(self.make(r, timing=t))

    def test_hold_cond_mismatch(self):
        h = {"hold": True, "cond": "burst-small-k16", "n_cb": 1,
             "host_commit_to_gpu_median": 0.0, "host_round_trip_per_cb_median": 0.0}
        with tempfile.TemporaryDirectory() as r:
            with self.assertRaises(ValueError):
                S.check_run(self.make(r, hold=h))

    def test_truncated_gzip(self):
        with tempfile.TemporaryDirectory() as r:
            d = self.make(r)
            p = os.path.join(d, "powermetrics.txt.gz")
            with open(p, "rb") as f:
                data = f.read()
            with open(p, "wb") as f:
                f.write(data[: len(data) // 2])
            with self.assertRaises(ValueError):
                S.check_run(d)

    def test_non_object_jsonl_row(self):
        with tempfile.TemporaryDirectory() as r:
            d = self.make(r)
            with open(os.path.join(d, "hold.jsonl"), "w") as f:
                f.write("[1, 2]\n")
            with self.assertRaises(ValueError):
                S.check_run(d)

    def test_c3_mask_mode_mismatch(self):
        t = "cond=c3-add\npm_end=t pm_rc=0\nload_end=t load_rc=0 load_alive_at_pm_end=1\n"
        row = {"kind": "step", "layer": "0", "device": "metal", "steps": 2500, "step_us_median": 1.0,
               "all_finite": True, "pad_row_zero": True, "mask_mode": "add"}
        with tempfile.TemporaryDirectory() as r:
            d = self.make(r, timing=t)
            for mode, ok in (("add", True), ("fill", False)):
                with open(os.path.join(d, "example.jsonl"), "w") as f:
                    f.write(json.dumps(dict(row, mask_mode=mode)) + "\n")
                with self.subTest(mode=mode):
                    if ok:
                        self.assertEqual(S.check_run(d)[0], "c3-add")
                    else:
                        with self.assertRaises(ValueError):
                            S.check_run(d)

    def test_summary_runs(self):
        with tempfile.TemporaryDirectory() as r:
            self.make(r)
            out = S.summary(r)
            self.assertIn("候補 (1) の判定: 判定不能", out)
            self.assertIn("100 ms 集計", out)


if __name__ == "__main__":
    unittest.main()
