#!/usr/bin/env python3
"""summarize_cb_labels_c3_4989.py の単体テスト（標準ライブラリのみ）。実行: python3 -I <このファイル>。"""
import gzip
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_cb_labels_c3_4989 as L  # noqa: E402


def write_xml(path, mnemonics, rows):
    cols = "".join("<col><mnemonic>%s</mnemonic></col>" % m for m in mnemonics)
    body = "".join("<row>%s</row>" % "".join(r) for r in rows)
    xml = "<trace-query-result><node><schema>%s</schema>%s</node></trace-query-result>" % (cols, body)
    with gzip.open(path, "wt") as f:
        f.write(xml)


def make_run(d, labels, shift=0):
    """cb 1 個ずつの合成 run。labels は cb ごとのラベル（逆順に書いて行順に依存しないことも確かめる）。"""
    sub, gpu, comp, enc, cbs = [], [], [], [], []
    for i, lab in enumerate(labels):
        cid = str(100 + i)
        start = 1000 * (i + 1) + shift
        sub.append(["<start>%d</start>" % start, "<duration>10</duration>", "<cmdbuffer-id>%s</cmdbuffer-id>" % cid])
        gpu.append(["<start>%d</start>" % (start + 20), "<duration>50</duration>", "<start-latency>5</start-latency>",
                    "<cmdbuffer-id>%s</cmdbuffer-id>" % cid])
        comp.append(["<timestamp>%d</timestamp>" % (start + 90), "<cmdbuffer-id>%s</cmdbuffer-id>" % cid])
        enc.append(["<start>%d</start>" % start, "<cmdbuffer-label>%s</cmdbuffer-label>" % lab,
                    "<encoder-label>%s</encoder-label>" % lab, "<cmdbuffer-id>%s</cmdbuffer-id>" % cid])
        cbs.append((start, 10, start + 20, 50, 5, start + 90))
    write_xml(os.path.join(d, "metal-application-command-buffer-submissions.xml.gz"),
              ["start", "duration", "cmdbuffer-id"], reversed(sub))
    write_xml(os.path.join(d, "metal-gpu-intervals.xml.gz"),
              ["start", "duration", "start-latency", "cmdbuffer-id"], gpu)
    write_xml(os.path.join(d, "metal-command-buffer-completed.xml.gz"), ["timestamp", "cmdbuffer-id"], comp)
    write_xml(os.path.join(d, L.LABEL_TABLE + ".xml.gz"),
              ["start", L.CB_LABEL_COL, L.ENC_LABEL_COL, "cmdbuffer-id"], enc)
    with gzip.open(os.path.join(d, "cb.tsv.gz"), "wt") as f:
        f.write("h\n")
        for c in cbs:
            f.write("\t".join(str(x) for x in c) + "\n")


class ExtractTest(unittest.TestCase):
    def test_labels_follow_cb_order(self):
        with tempfile.TemporaryDirectory() as d:
            make_run(d, ["a", "b", "c"])
            self.assertEqual(L.extract(d), 3)
            self.assertEqual([x[1] for x in L.load_labels(d)], ["a", "b", "c"])

    def test_row_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as d:
            make_run(d, ["a", "b"])
            with gzip.open(os.path.join(d, "cb.tsv.gz"), "wt") as f:
                f.write("h\n1\t1\t1\t1\t1\t1\n")
            with self.assertRaises(ValueError):
                L.extract(d)


class VerdictTest(unittest.TestCase):
    def test_position_verdict(self):
        exp = ["x", "x", "y", "x"]
        self.assertEqual(L.position_verdict(exp, 0), "判別不能")
        self.assertEqual(L.position_verdict(exp, 2), "確定")
        self.assertEqual(L.position_verdict(exp, 3), "確定")

    def test_expected_lengths(self):
        self.assertEqual(len(L.EXPECTED["add"]), 16)
        self.assertEqual(len(L.EXPECTED["fill"]), 22)

    def test_loss_close(self):
        self.assertTrue(L.loss_close(2.198837, 2.198837))
        self.assertTrue(L.loss_close(2.198837, 2.199))
        self.assertFalse(L.loss_close(2.198837, 2.3))


class JudgeTest(unittest.TestCase):
    def run_judge(self, a_vals, b_vals):
        """round r の A・B それぞれ 2 run の周期。busy は wall と同値。"""
        names, table = [], {}
        for arm, vals in (("A", a_vals), ("B", b_vals)):
            for r, (x, y) in enumerate(vals, 1):
                for suf, v in (("a", x), ("b", y)):
                    n = "/t/add-%s-r%d-%s" % (arm, r, suf)
                    names.append(n)
                    table[n] = v
        with mock.patch.object(L.B, "summarize_run", lambda r, w: {"wall": table[r], "busy": table[r]}):
            return L.judge(names, 0)

    def test_fits_when_diff_within_spread(self):
        res = self.run_judge([(100, 100), (110, 110), (105, 105)], [(104, 104), (108, 108), (106, 106)])
        mode, k, d, s, fits, same, na, nb, ma, mb = res[0]
        self.assertEqual((d, s, fits, na, nb), (1, 10, True, 6, 6))

    def test_boundary_equal_fits_and_over_does_not(self):
        res = self.run_judge([(100, 100), (110, 110), (105, 105)], [(110, 110), (120, 120), (115, 115)])
        self.assertEqual((res[0][2], res[0][3], res[0][4]), (10, 10, True))
        res = self.run_judge([(100, 100), (101, 101), (100, 100)], [(110, 110), (111, 111), (110, 110)])
        self.assertFalse(res[0][4])
        self.assertTrue(res[0][5])

    def test_bad_run_name(self):
        with self.assertRaises(SystemExit):
            L.judge(["/t/foo"], 0)

    @staticmethod
    def names(rounds, skip=(), extra=()):
        out = ["add-%s-r%d-%s" % (a, r, s) for r in rounds for a in "AB" for s in "ab"]
        return ["/t/" + n for n in out if n not in skip] + list(extra)

    def test_design_ok(self):
        L.check_design(self.names([1, 2, 3]))

    def test_design_too_few_rounds(self):
        with self.assertRaises(SystemExit):
            L.check_design(self.names([1, 2]))

    def test_design_duplicate(self):
        with self.assertRaises(SystemExit):
            L.check_design(self.names([1, 2, 3], extra=["/t/add-A-r1-a"]))

    def test_design_missing_arm_or_side(self):
        with self.assertRaises(SystemExit):
            L.check_design(self.names([1, 2, 3], skip=("add-B-r2-b",)))
        with self.assertRaises(SystemExit):
            L.check_design(self.names([1, 2, 3], skip=("add-A-r1-a", "add-A-r1-b")))


if __name__ == "__main__":
    unittest.main()
