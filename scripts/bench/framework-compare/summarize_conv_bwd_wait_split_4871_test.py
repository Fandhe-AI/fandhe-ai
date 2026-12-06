"""summarize_conv_bwd_wait_split_4871.py の単体テスト（CI 非接続。手動実行）。

実行: python3 -m unittest scripts/bench/framework-compare/summarize_conv_bwd_wait_split_4871_test.py
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_conv_bwd_wait_split_4871 as s  # noqa: E402


def rows(w0_wait=1, drop=None, batches=1, w0_wall=17000.0):
    out = []
    for k in s.KS:
        for _ in range(s.ROUNDS):
            out.append(dict(k=k, arm="w0", stage=None, wall_us=w0_wall, wait_min=w0_wait, wait_max=w0_wait))
            out.append(
                dict(
                    k=k, arm="w1", stage=None, upload_us=100.0, encode_w_us=50.0, encode_x_us=50.0,
                    commit_wait_us=15000.0, gpu_busy_us=12000.0, host_fixed_us=3000.0, readout_us=500.0,
                    host_post_us=100.0, wall_us=16000.0, dispatches=132, batches=batches,
                )
            )
            for i, st in enumerate(s.STAGES):
                out.append(
                    dict(k=k, arm="w2", stage=st, encode_us=10.0, commit_wait_us=2000.0,
                         gpu_busy_us=1000.0 + 1000.0 * i, host_fixed_us=100.0, dispatches=10)
                )
            for arm, depth in (("f0", 1), ("f1", 132)):
                out.append(
                    dict(k=k, arm=arm, stage="floor", commit_wait_us=500.0, depth=depth)
                )
    if drop:
        out = [r for r in out if not (r["arm"] == drop[0] and r["k"] == drop[1])]
    return out


class Test(unittest.TestCase):
    def test_ok(self):
        text = s.render(s.summarize(rows()))
        self.assertIn("## k=3", text)
        self.assertIn("振り分け", text)

    def test_wait_violation(self):
        with self.assertRaises(s.HardFail):
            s.summarize(rows(w0_wait=2))

    def test_missing_rows(self):
        with self.assertRaises(s.HardFail):
            s.summarize(rows(drop=("w2", 5)))

    def test_missing_key(self):
        r = rows()
        for x in r:
            if x["arm"] == "w1":
                del x["gpu_busy_us"]
        with self.assertRaises(s.HardFail):
            s.summarize(r)

    def test_autoflush_notes_lowered(self):
        text = s.render(s.summarize(rows(batches=2)))
        self.assertIn("規則 5", text)

    def test_low_wall_note(self):
        text = s.render(s.summarize(rows(w0_wall=1000.0)))
        self.assertIn("規則 5", text)

    def test_kernel_rule(self):
        res = s.summarize(rows())
        per_k, _ = s.classify(res)
        # gpu_busy/commit_wait=0.8・最大段 col2im は 6000/21000=0.29 < 0.4 のため単独ではない。
        self.assertIn("単独の支配項なし", per_k[3][0])


if __name__ == "__main__":
    unittest.main()
