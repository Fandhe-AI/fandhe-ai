"""summarize_conv_bwd_wait_split_4921.py の単体テスト（CI 非接続。手動実行）。

実行: python3 -m unittest scripts/bench/framework-compare/summarize_conv_bwd_wait_split_4921_test.py
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_conv_bwd_wait_split_4921 as s  # noqa: E402

LABELS = ["im2col_resident", "gemm_strided_batched", "gemm_bias_grad_reduces", "gemm_strided_batched", "col2im_resident"]
LABELS_NEW = LABELS[:3] + ["conv_dx_nchw_to_cols", "conv_dx_simdgroup_gemm", "conv_dx_kmajor_col2im"]


def rows(w0_wait=1, drop=None, batches=1, w0_wall=17000.0, gpu=None, w1_labels=None, w0_encode=5, new=False):
    stages, labels = (s.STAGES, LABELS_NEW) if new else (s.STAGES_BEFORE_5055, LABELS)
    gpu = gpu or [1000.0] * len(stages)
    w0_encode += len(stages) - 5
    out = []
    for k in s.KS:
        for _ in range(s.ROUNDS):
            out.append(dict(k=k, arm="w0", stage=None, wall_us=w0_wall, wait_min=w0_wait, wait_max=w0_wait,
                            encode_calls_min=w0_encode, encode_calls_max=w0_encode))
            out.append(
                dict(
                    k=k, arm="w1", stage=None, upload_us=100.0, encode_w_us=50.0, encode_x_us=50.0,
                    commit_wait_us=6000.0, gpu_busy_us=5000.0, host_fixed_us=1000.0, readout_us=500.0,
                    host_db_us=300.0, host_post_us=100.0, wall_us=8000.0, dispatches=len(stages), batches=batches,
                    label_seq=w1_labels or labels,
                )
            )
            for i, st in enumerate(stages):
                out.append(
                    dict(k=k, arm="w2", stage=st, encode_us=10.0, commit_wait_us=1200.0,
                         gpu_busy_us=gpu[i], host_fixed_us=100.0, dispatches=1, label_seq=[labels[i]])
                )
            out.append(dict(k=k, arm="w2", stage="host_db", wall_us=300.0))
            for arm, depth in (("f0", 1), ("f1", 5)):
                out.append(dict(k=k, arm=arm, stage="floor", commit_wait_us=500.0, depth=depth))
    if drop:
        out = [r for r in out if not (r["arm"] == drop[0] and r["k"] == drop[1])]
    return out


class Test(unittest.TestCase):
    def test_ok(self):
        text = s.render(s.summarize(rows()))
        self.assertIn("## k=3", text)
        self.assertIn("host_db/W1 wall", text)
        self.assertIn("再検討条件 (a)", text)

    def test_current_six_stages(self):
        res = s.summarize(rows(new=True))
        self.assertEqual(tuple(res[3]["w2"]), s.STAGES)
        self.assertIn("W2 dx_reorder", s.render(res))

    def test_partial_six_stages_rejected(self):
        r = rows(new=True)
        with self.assertRaises(s.HardFail):
            s.summarize([x for x in r if not (x["k"] == 5 and x["stage"] == "dx_reorder")])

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

    def test_label_mismatch(self):
        with self.assertRaises(s.HardFail):
            s.summarize(rows(w1_labels=LABELS[:-1] + ["col2im_resident", "x"]))

    def test_encode_mismatch(self):
        with self.assertRaises(s.HardFail):
            s.summarize(rows(w0_encode=6))

    def test_split_note(self):
        self.assertIn("規則 5", s.render(s.summarize(rows(batches=2))))

    def test_low_wall_note(self):
        self.assertIn("規則 5", s.render(s.summarize(rows(w0_wall=1000.0))))

    def test_kernel_rule_hit(self):
        # gpu_busy/commit_wait=0.83・dw_gemm が 8000/12000=0.67 >= 0.4 → カーネル改善（dw_gemm）。
        res = s.summarize(rows(gpu=[1000.0, 8000.0, 1000.0, 1000.0, 1000.0]))
        per_k, _ = s.classify(res)
        self.assertIn("カーネル改善（dw_gemm）", per_k[3]["verdict"])
        self.assertIn("最優先", per_k[3]["verdict"])

    def test_kernel_rule_miss_and_reduce_share(self):
        res = s.summarize(rows())
        per_k, _ = s.classify(res)
        self.assertIn("単独の支配項なし", per_k[3]["verdict"])
        self.assertAlmostEqual(per_k[3]["reduce_share"], 0.2)

    def test_host_db_not_in_transfer(self):
        per_k, _ = s.classify(s.summarize(rows()))
        # (100 + 500 + 100) / 8000。host_db は含めない。
        self.assertAlmostEqual(per_k[3]["xfer"], 700.0 / 8000.0)
        self.assertAlmostEqual(per_k[3]["host_db_ratio"], 300.0 / 8000.0)


if __name__ == "__main__":
    unittest.main()
