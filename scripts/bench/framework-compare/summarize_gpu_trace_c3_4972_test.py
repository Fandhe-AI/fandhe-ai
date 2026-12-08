#!/usr/bin/env python3
"""summarize_gpu_trace_c3_4972.py の単体テスト（標準ライブラリのみ）。実行: python3 -I -m unittest <このファイル>。"""
import gzip
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_gpu_trace_c3_4972 as S  # noqa: E402

MS = 1_000_000


def synth_cbs(n_steps):
    """1 step = 大 3 個 + 小 3 個。大は 5 ms 起動待ち 0.1 ms・完了通知 0.05 ms、ホスト処理 1 ms。"""
    cbs = []
    t = 10 * MS
    for _ in range(n_steps):
        for gpu in (5 * MS, 4 * MS, 3 * MS, 10_000, 10_000, 10_000):
            sub = t + MS
            gs = sub + 100_000
            done = gs + gpu + 50_000
            cbs.append((sub, 10_000, gs, gpu, 100_000, done))
            t = done
    return cbs


class SegmentTest(unittest.TestCase):
    def test_steps_split_after_tiny_run(self):
        steps, tail = S.segment_steps(synth_cbs(5))
        self.assertEqual(len(steps), 5)
        self.assertTrue(all(b - a == 6 for a, b in steps))
        self.assertEqual(tail, 30)

    def test_two_tiny_do_not_split(self):
        cbs = synth_cbs(1)
        cbs[4] = (*cbs[4][:3], 5 * MS, *cbs[4][4:])
        steps, _ = S.segment_steps(cbs)
        self.assertEqual(len(steps), 0)


class IntervalTest(unittest.TestCase):
    def test_merge_overlap_subtract(self):
        self.assertEqual(S.merge([(5, 8), (0, 3), (2, 4)]), [(0, 4), (5, 8)])
        self.assertEqual(S.overlap([(0, 4), (5, 8)], 3, 6), 2)
        self.assertEqual(S.subtract([(0, 10)], [(2, 3), (5, 7)]), [(0, 2), (3, 5), (7, 10)])


class SummaryTest(unittest.TestCase):
    def test_decomposition_adds_up(self):
        cbs = synth_cbs(30)
        steps, tail = S.segment_steps(cbs)
        m = S.step_metrics(cbs, [], steps, cbs[tail][0] if tail < len(cbs) else None, 5)
        self.assertGreater(len(m), 0)
        x = m[3]
        s = x["sums"]
        self.assertEqual(s["gpu"], 12 * MS + 30_000)
        self.assertEqual(s["build"] + s["commit"] + s["wait"], x["wall"])
        self.assertEqual(s["wait"], s["wait_pre"] + s["gpu"] + s["notify"])
        self.assertEqual(s["wait_pre"], 6 * 90_000)

    def test_intact_drops_short_and_long_steps(self):
        mk = lambda n, w: {"n_cb": n, "wall": w}
        kept = S.intact([mk(6, 10)] * 5 + [mk(5, 10), mk(6, 40)])
        self.assertEqual(len(kept), 5)


class XmlGuardTest(unittest.TestCase):
    def write(self, text):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "t.xml.gz")
        with gzip.open(p, "wb") as f:
            f.write(text.encode())
        return p

    def test_rejects_doctype_and_entity(self):
        for body in ('<!DOCTYPE a [<!ENTITY x "y">]><a/>', '<?xml version="1.0"?><!DOCTYPE a><a/>'):
            with self.assertRaises(ValueError):
                S.read_xml_table(self.write(body))

    def test_reads_ref_cells(self):
        xml = ('<?xml version="1.0"?><r><schema name="s"><col><mnemonic>a</mnemonic></col><col><mnemonic>b</mnemonic></col>'
               '</schema><row><x id="1">5</x><y>6</y></row><row><x ref="1"/><y>7</y></row></r>')
        rows = S.read_xml_table(self.write(xml))
        self.assertEqual([S.num(r["a"]) for r in rows], [5, 5])
        self.assertEqual([S.num(r["b"]) for r in rows], [6, 7])


if __name__ == "__main__":
    unittest.main()
