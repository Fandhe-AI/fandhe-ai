#!/usr/bin/env python3
"""summarize_conv_fwd_resident_ab_4918.py の判定分岐の固定 fixture テスト。"""
import os
import tempfile
import unittest

import summarize_conv_fwd_resident_ab_4918 as s


def build(times, bit=None, drop_rows=0, no_evidence=False):
    """times[k][arm] = wall_us（全 round・全反復で同値）。bit[(k, arm)] = False で不一致。"""
    bit = bit or {}
    lines = []
    for k in s.KS:
        for rnd in range(1, s.ROUNDS + 1):
            rev = 1 if rnd % 2 == 0 else 0
            ev = "false" if no_evidence else "true"
            lines.append(
                f'{{"type":"header","k":{k},"round_reverse":{rev},"resident_some":{ev},"bias_batch_some":true}}'
            )
            for arm in s.ARMS:
                for i in range(s.MEASURE):
                    b = "true" if bit.get((k, arm), True) else "false"
                    lines.append(
                        f'{{"type":"row","k":{k},"round_reverse":{rev},"arm":"{arm}","iter":{i},'
                        f'"wall_us":{times[k][arm]},"bit_equal":{b},"finite":true}}'
                    )
    if drop_rows:
        lines = lines[:-drop_rows]
    return lines


def run(lines):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "r.jsonl")
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        try:
            res = s.summarize(s.parse(p))
        except s.Invalid:
            return "INVALID"
        return s.decide(res)


def t(c0, a, b):
    return {k: {"C0": c0, "A": a, "B": b} for k in s.KS}


def times_with(c0):
    return t(c0, 80.0, 90.0)


class Decide(unittest.TestCase):
    def test_nonfinite_wall_us_invalid(self):
        for bad in ("Infinity", "1e999"):
            lines = [ln.replace('"wall_us":100.0', f'"wall_us":{bad}', 1) for ln in build(times_with(100.0))]
            self.assertEqual(run(lines), "INVALID", bad)

    def test_adopt(self):
        self.assertEqual(run(build(t(100.0, 80.0, 90.0))), "ADOPT")

    def test_one_k_a_loses(self):
        times = t(100.0, 80.0, 90.0)
        times[5]["A"] = 120.0
        self.assertEqual(run(build(times)), "RETURN_TO_OWNER")

    def test_only_b_wins(self):
        self.assertEqual(run(build(t(100.0, 110.0, 90.0))), "RETURN_TO_OWNER")

    def test_a_bit_mismatch(self):
        self.assertEqual(run(build(t(100.0, 80.0, 90.0), bit={(3, "A"): False})), "RETURN_TO_OWNER")

    def test_both_bit_mismatch_is_keep(self):
        bit = {(3, "A"): False, (3, "B"): False}
        self.assertEqual(run(build(t(100.0, 80.0, 90.0), bit=bit)), "KEEP")

    def test_keep(self):
        self.assertEqual(run(build(t(100.0, 110.0, 120.0))), "KEEP")

    def test_equal_is_not_faster(self):
        self.assertEqual(run(build(t(100.0, 100.0, 100.0))), "KEEP")

    def test_missing_rows_invalid(self):
        self.assertEqual(run(build(t(100.0, 80.0, 90.0), drop_rows=1)), "INVALID")

    def test_no_evidence_invalid(self):
        self.assertEqual(run(build(t(100.0, 80.0, 90.0), no_evidence=True)), "INVALID")


class Meta(unittest.TestCase):
    def _valid_env(self, d):
        e, r = os.path.join(d, "e"), os.path.join(d, "r")
        with open(r, "w", encoding="utf-8") as f:
            f.write("x")
        with open(e, "w", encoding="utf-8") as f:
            f.write(f"rule_sha256={s.sha256_of(r)}\ncpu_brand=Apple M4\n")
        return e, r

    def test_skipped_nonempty_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "skip.log")
            with open(p, "w", encoding="utf-8") as f:
                f.write("round1: gate\n")
            e, r = self._valid_env(d)
            with self.assertRaises(s.Invalid) as cm:
                s.check_meta(e, r, p)
            self.assertIn("skipped", str(cm.exception))

    def test_rule_sha_mismatch_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            e, r = os.path.join(d, "e"), os.path.join(d, "r")
            with open(r, "w", encoding="utf-8") as f:
                f.write("x")
            with open(e, "w", encoding="utf-8") as f:
                f.write("rule_sha256=deadbeef\ncpu_brand=Apple M4\n")
            k = os.path.join(d, "k")
            with open(k, "w", encoding="utf-8") as f:
                f.write("")
            with self.assertRaises(s.Invalid) as cm:
                s.check_meta(e, r, k)
            self.assertIn("rule_sha256", str(cm.exception))

    def test_missing_meta_invalid(self):
        for args in [(None, None, None), ("e", None, "s"), ("e", "r", None)]:
            with self.assertRaises(s.Invalid):
                s.check_meta(*args)

    def test_valid_meta_passes(self):
        with tempfile.TemporaryDirectory() as d:
            e, r, k = (os.path.join(d, n) for n in ("e", "r", "k"))
            for path, body in ((r, "x"), (k, "")):
                with open(path, "w", encoding="utf-8") as f:
                    f.write(body)
            with open(e, "w", encoding="utf-8") as f:
                f.write(f"rule_sha256={s.sha256_of(r)}\ncpu_brand=Apple M4\n")
            s.check_meta(e, r, k)


if __name__ == "__main__":
    unittest.main()
