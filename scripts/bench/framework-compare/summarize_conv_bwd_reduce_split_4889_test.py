"""summarize_conv_bwd_reduce_split_4889.py の unittest（合成 JSONL。ローカル実行のみ・CI 非接続）。"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_conv_bwd_reduce_split_4889 as s  # noqa: E402

BUSY = {"r_dw": 1000.0, "r_db": 9000.0, "r_both": 10000.0, "r_db_m2": 4600.0, "r_db_m4": 2400.0}
SHAPE = {
    "r_dw": (64, 8192),
    "r_db": (16384, 128),
    "r_both": None,
    "r_db_m2": (8192, 128),
    "r_db_m4": (4096, 128),
}


def synth(drop=None, bad_batch=False):
    rows = []
    for k in s.KS:
        for r in range(s.ROUNDS):
            rows.append({"k": k, "arm": "prep", "im2col_g_transpose_us": 100.0 + r})
            rows.append({"k": k, "arm": "h_db_1", "wall_us": 800.0})
            rows.append({"k": k, "arm": "h_db_par", "wall_us": 200.0, "threads": 8})
            for arm, sh in SHAPE.items():
                row = {
                    "k": k,
                    "arm": arm,
                    "batches": 2 if bad_batch else 1,
                    "dispatches": 1,
                    "gpu_busy_us": BUSY[arm],
                    "commit_wait_us": 10100.0,
                    "host_fixed_us": 100.0,
                    "encode_us": 50.0,
                }
                if sh:
                    row.update({"m": sh[0], "n_cols": sh[1], "threads": sh[1]})
                rows.append(row)
    if drop:
        rows = [x for x in rows if x["arm"] != drop]
    return rows


class T(unittest.TestCase):
    def test_ok(self):
        res = s.summarize(synth())
        c = s.classify(res[3])
        self.assertEqual(c["dominant"], "db 側が支配")
        self.assertTrue(c["additive"])
        self.assertIn("share_db", s.render(res))

    def test_missing_arm(self):
        with self.assertRaises(s.HardFail):
            s.summarize(synth(drop="r_db"))

    def test_bad_batch(self):
        with self.assertRaises(s.HardFail):
            s.summarize(synth(bad_batch=True))

    def test_missing_key(self):
        rows = synth()
        for r in rows:
            r.pop("gpu_busy_us", None)
        with self.assertRaises(s.HardFail):
            s.summarize(rows)


if __name__ == "__main__":
    unittest.main()
