#!/usr/bin/env python3
"""summarize_fix_c3_5024 の合成データによる検査。"""
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_fix_c3_5024 as s  # noqa: E402

SHA = {"before": "aaaaaaa", "after": "bbbbbbb"}


def write(root, dev, mode, side, v0, va, loss=2.0, finite=True, **over):
    d = os.path.join(root, f"{side}-{SHA[side]}-{mode}-T135")
    os.makedirs(d, exist_ok=True)
    for i, (x0, xa) in enumerate(zip(v0, va)):
        for layer, v in (("0", x0), ("a", xa)):
            row = {"kind": "step", "device": dev, "layer": layer, "mask_mode": mode, "seq_len": 135,
                   "steps": 60, "step_us_median": v, "loss_first": loss,
                   "all_finite": finite, "pad_row_zero": True}
            row.update(over)
            with open(os.path.join(d, f"r{i + 1}_{dev}_{layer}.jsonl"), "w") as f:
                f.write(json.dumps(row) + "\n")


def seq(v, n=5):
    return [v + k * 10 for k in range(n)]


def fill_all(root, fill_before0=33000.0, fill_after0=30000.0, **kw):
    for dev in s.DEVICES:
        for mode in s.MODES:
            for side in s.SIDES:
                v0 = 30000.0
                if mode == "fill":
                    v0 = fill_before0 if side == "before" else fill_after0
                write(root, dev, mode, side, seq(v0), seq(30000.0), **kw)


class Steps(unittest.TestCase):
    def run_steps(self, **kw):
        with tempfile.TemporaryDirectory() as root:
            fill_all(root, **kw)
            return s.steps(root)

    def test_effect(self):
        out = self.run_steps()
        self.assertIn("| fill | +3.000 | 0.040 | 0.95 | **効果あり** |", out)

    def test_gap_shrunk(self):
        out = self.run_steps()
        self.assertIn("| fill | +3.000（+3.000–+3.000） | +0.000（+0.000–+0.000） | 縮んだ |", out)
        self.assertIn("| add | +0.000（+0.000–+0.000） | +0.000（+0.000–+0.000） | 縮んでいない |", out)

    def test_no_effect(self):
        out = self.run_steps(fill_before0=30500.0)
        self.assertIn("**効果なし**", out)

    def test_worse(self):
        out = self.run_steps(fill_before0=30000.0, fill_after0=33000.0)
        self.assertIn("**悪化**", out)

    def test_add_drift_note(self):
        with tempfile.TemporaryDirectory() as root:
            fill_all(root)
            write(root, "metal", "add", "before", seq(34000.0), seq(30000.0))
            out = s.steps(root)
        self.assertIn("判定しない（対照）・ドリフトの疑い", out)

    def test_layer_a_drift_note(self):
        with tempfile.TemporaryDirectory() as root:
            fill_all(root)
            write(root, "metal", "fill", "before", seq(33000.0), seq(34000.0))
            out = s.steps(root)
        self.assertIn("ドリフトの疑い", out)

    def test_too_few_rounds(self):
        with tempfile.TemporaryDirectory() as root:
            fill_all(root)
            d = os.path.join(root, "after-bbbbbbb-fill-T135")
            for f in os.listdir(d):
                if f.startswith(("r3_", "r4_", "r5_")):
                    os.remove(os.path.join(d, f))
            out = s.steps(root)
        self.assertIn("round が 2 < 3", out)
        self.assertIn("**判定不能**", out)

    def test_zero_rounds(self):
        with tempfile.TemporaryDirectory() as root:
            fill_all(root)
            d = os.path.join(root, "after-bbbbbbb-fill-T135")
            for f in os.listdir(d):
                os.remove(os.path.join(d, f))
            out = s.steps(root)
        self.assertIn("round が 0 < 3", out)
        self.assertIn("**判定不能**", out)

    def test_not_finite(self):
        out = self.run_steps(finite=False)
        self.assertIn("all_finite／pad_row_zero", out)
        self.assertIn("**判定不能**", out)

    def test_loss_mismatch(self):
        with tempfile.TemporaryDirectory() as root:
            fill_all(root)
            write(root, "metal", "fill", "after", seq(30000.0), seq(30000.0), loss=3.0)
            out = s.steps(root)
        self.assertIn("loss_first が before と after の間で一致しない", out)
        self.assertIn("**判定不能**", out)

    def test_condition_mismatch(self):
        with tempfile.TemporaryDirectory() as root:
            fill_all(root)
            write(root, "metal", "fill", "after", seq(30000.0), seq(30000.0), seq_len=256)
            out = s.steps(root)
        self.assertIn("測定条件が不一致", out)
        self.assertIn("**判定不能**", out)

    def test_missing(self):
        with tempfile.TemporaryDirectory() as root:
            fill_all(root)
            shutil.rmtree(os.path.join(root, "after-bbbbbbb-add-T135"))
            out = s.steps(root)
        self.assertIn("metal/add/after: 記録なし", out)

    def test_rev_mismatch_between_modes(self):
        with tempfile.TemporaryDirectory() as root:
            fill_all(root)
            os.rename(os.path.join(root, "after-bbbbbbb-add-T135"), os.path.join(root, "after-ccccccc-add-T135"))
            out = s.steps(root)
        self.assertIn("rev: after のリビジョンが mode 間で一致しない", out)
        self.assertIn("**判定不能**", out)

    def test_rev_same_before_after(self):
        with tempfile.TemporaryDirectory() as root:
            fill_all(root)
            for m in s.MODES:
                os.rename(os.path.join(root, f"after-bbbbbbb-{m}-T135"), os.path.join(root, f"after-aaaaaaa-{m}-T135"))
            out = s.steps(root)
        self.assertIn("rev: before と after が同じリビジョン", out)
        self.assertIn("**判定不能**", out)

    def test_unusable_propagates_to_controls(self):
        out = self.run_steps(finite=False)
        self.assertIn("判定しない（対照）・判定不能", out)
        self.assertIn("| metal | add | n/a | n/a | 判定不能 |", out)

    def test_bad_dir_name(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "x-T135"))
            with self.assertRaises(ValueError):
                s.steps(root)


if __name__ == "__main__":
    unittest.main()
