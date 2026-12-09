#!/usr/bin/env python3
"""summarize_candidates_c3_5012 の合成データによる検査。"""
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_candidates_c3_5012 as s  # noqa: E402

SHAS = ["aaaaaaa", "bbbbbbb", "ccccccc", "ddddddd"]


def write(root, dev, mode, rev, vals, loss=2.0, finite=True, aux_finite=True, **over):
    d = os.path.join(root, f"rev{rev}-{SHAS[rev]}-{mode}-T135")
    os.makedirs(d, exist_ok=True)
    for i, v in enumerate(vals):
        for layer in ("0", "a"):
            row = {"kind": "step", "device": dev, "layer": layer, "mask_mode": mode, "seq_len": 135,
                   "steps": 60, "step_us_median": v, "loss_first": loss,
                   "all_finite": finite if layer == "0" else aux_finite, "pad_row_zero": True}
            row.update(over)
            with open(os.path.join(d, f"r{i + 1}_{dev}_{layer}.jsonl"), "w") as f:
                f.write(json.dumps(row) + "\n")


def flat(v, n=5):
    return {(m, r): [v + k * 10 for k in range(n)] for m in s.MODES for r in range(4)}


def fill_all(root, metal, cpu=None, **kw):
    for mode in s.MODES:
        for rev in range(4):
            write(root, "metal", mode, rev, metal[(mode, rev)], **kw)
            write(root, "cpu", mode, rev, (cpu or metal)[(mode, rev)], **kw)


class Steps(unittest.TestCase):
    def run_steps(self, metal=None, cpu=None, **kw):
        with tempfile.TemporaryDirectory() as root:
            fill_all(root, metal or flat(30000.0), cpu, **kw)
            return s.steps(root)

    def test_effect(self):
        m = flat(30000.0)
        for mode in s.MODES:
            for rev in (1, 2, 3):
                m[(mode, rev)] = [x - 2000 * rev for x in m[(mode, rev)]]
        out = self.run_steps(metal=m)
        self.assertIn("**D1 総合** | | | | | **効果あり**", out)
        self.assertIn("**E 総合** | | | | | **効果あり**", out)

    def test_worse(self):
        m = flat(30000.0)
        for mode in s.MODES:
            m[(mode, 2)] = [x + 1000 for x in m[(mode, 2)]]
        out = self.run_steps(metal=m)
        self.assertIn("**D2 総合** | | | | | **効果なし**", out)
        self.assertIn("| D2（(1)→(2)） | add | -1.000 | 0.040 | 0.50 | 悪化 |", out)

    def test_below_threshold(self):
        m = flat(30000.0)
        for mode in s.MODES:
            m[(mode, 1)] = [x - 400 for x in m[(mode, 1)]]
        self.assertIn("**D1 総合** | | | | | **効果なし**", self.run_steps(metal=m))

    def test_insufficient_rounds(self):
        out = self.run_steps(metal=flat(30000.0, n=2))
        self.assertIn("round が 2 < 3", out)
        self.assertIn("**D1 総合** | | | | | **判定不能**", out)

    def test_not_finite(self):
        out = self.run_steps(finite=False)
        self.assertIn("all_finite", out)
        self.assertIn("**E 総合** | | | | | **判定不能**", out)

    def test_layer_a_not_finite(self):
        out = self.run_steps(aux_finite=False)
        self.assertIn("層 0・a のいずれかで成り立たない", out)
        self.assertIn("**E 総合** | | | | | **判定不能**", out)

    def test_layer_a_missing(self):
        with tempfile.TemporaryDirectory() as root:
            fill_all(root, flat(30000.0))
            d = os.path.join(root, f"rev0-{SHAS[0]}-fill-T135")
            os.remove(os.path.join(d, "r5_metal_a.jsonl"))
            out = s.steps(root)
        self.assertIn("round 集合", out)
        self.assertIn("**E 総合** | | | | | **判定不能**", out)

    def test_condition_mismatch(self):
        for over in ({"seq_len": 256}, {"steps": 30}, {"mask_mode": "other"}, {"layer": "x"}):
            out = self.run_steps(**over)
            self.assertIn("測定条件が不一致", out, over)
            self.assertIn("**D1 総合** | | | | | **判定不能**", out, over)

    def test_loss_mismatch(self):
        with tempfile.TemporaryDirectory() as root:
            fill_all(root, flat(30000.0))
            write(root, "metal", "add", 3, [30000.0] * 5, loss=2.5)
            out = s.steps(root)
        self.assertIn("metal/add: loss_first が rev の間で一致しない", out)
        self.assertIn("**D1 総合** | | | | | **判定不能**", out)

    def test_loss_mismatch_layer_a(self):
        with tempfile.TemporaryDirectory() as root:
            fill_all(root, flat(30000.0))
            path = os.path.join(root, f"rev3-{SHAS[3]}-add-T135", "r1_metal_a.jsonl")
            row = json.loads(open(path).read())
            row["loss_first"] = 999.0
            with open(path, "w") as f:
                f.write(json.dumps(row) + "\n")
            out = s.steps(root)
        self.assertIn("metal/add: loss_first が rev の間で一致しない", out)
        self.assertIn("**D1 総合** | | | | | **判定不能**", out)

    def test_missing_rev(self):
        with tempfile.TemporaryDirectory() as root:
            fill_all(root, flat(30000.0))
            shutil.rmtree(os.path.join(root, f"rev2-{SHAS[2]}-fill-T135"))
            out = s.steps(root)
        self.assertIn("rev2: 記録なし", out)
        self.assertIn("**D2 総合** | | | | | **判定不能**", out)

    def test_add_control_drift(self):
        m = flat(30000.0)
        m[("add", 3)] = [x - 3000 for x in m[("add", 3)]]
        self.assertIn("ドリフトの疑い（|Δ| > S_pair）", self.run_steps(metal=m))

    def test_cpu_control(self):
        c = flat(20000.0)
        c[("fill", 1)] = [x - 3000 for x in c[("fill", 1)]]
        out = self.run_steps(cpu=c)
        self.assertIn("| D1（(0)→(1)） | fill | +3.000 | 0.040 | ドリフトの疑い |", out)
        self.assertIn("| D1（(0)→(1)） | add | +0.000 | 0.040 | S_pair 以内 |", out)

    def test_bad_dir_name(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "rev9-zzz-add-T135"))
            with self.assertRaises(ValueError):
                s.steps(root)


class Helpers(unittest.TestCase):
    def test_overall(self):
        self.assertEqual(s.overall(["効果あり", "効果なし"]), "効果あり")
        self.assertEqual(s.overall(["効果あり", "悪化"]), "効果なし")
        self.assertEqual(s.overall(["判定不能", "効果あり"]), "判定不能")

    def test_power_judge(self):
        self.assertEqual(s.power_judge([3.0, 3.1], [1.0, 1.1])[2], "減った")
        self.assertEqual(s.power_judge([1.0, 1.1], [3.0, 3.1])[2], "増えた")
        self.assertEqual(s.power_judge([2.0, 2.4], [2.1, 2.0])[2], "差は S 以内")


if __name__ == "__main__":
    unittest.main()
