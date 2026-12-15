#!/usr/bin/env python3
"""#5182: 再生（--replay on）の Metal System Trace を集計する（標準ライブラリのみ）。

summarize_gpu_trace_c3_4972.py の step 区切りは「GPU 時間 30 µs 未満の cb が 3 個以上続く区間」を前提にしており、
再生の step（cb 2 個）には当てはまらない。そのため再生の trace だけ、cb.tsv.gz（同じ extract の出力）の末尾から
固定個数ずつ区切る。eager の trace は従来どおり summarize_gpu_trace_c3_4972.py を使う。

使い方: summarize_replay_5182.py <run_dir>...   （各 run_dir に cb.tsv.gz と example.jsonl）

規則（PROCEDURE.txt に計測前に固定）:
- K = jsonl の replay_batches_per_step_min（min と max が等しいことを要求する）。N = jsonl の steps（計測 step 数）。
- 計測区間の cb は提出時刻（sub_start）順の末尾 K×N 個。step k は末尾から数えた K 個ずつの組。
- 周期 = 組の先頭 cb の提出時刻の間隔（N−1 個）の中央値。jsonl の step_us_median との差が 5% 以内なら有効。
  K を 1〜4 に振った周期も出し、有効なのが宣言した K だけであることを確かめる（組の位相ずれには影響されない）。
- G（GPU 稼働）= step ごとの「組内の cb の GPU 区間の和集合の長さ」の中央値。
"""
import gzip
import json
import statistics
import sys
import os


def read_cb(run):
    with gzip.open(os.path.join(run, "cb.tsv.gz"), "rt") as f:
        lines = f.read().splitlines()[1:]
    return [tuple(int(x) for x in l.split("\t")) for l in lines if l]


def read_step(run):
    meta = {}
    with open(os.path.join(run, "example.jsonl")) as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                rec = json.loads(line)
                if rec.get("kind") == "step":
                    meta = rec
    return meta


def union_len(iv):
    iv = sorted(iv)
    tot, cur_s, cur_e = 0, None, None
    for s, e in iv:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


def period_us(cbs, k, n):
    tail = cbs[len(cbs) - k * n:]
    starts = [tail[i * k][0] for i in range(n)]
    return statistics.median([(starts[i + 1] - starts[i]) / 1000.0 for i in range(n - 1)])


def summarize(run):
    cbs = read_cb(run)
    m = read_step(run)
    n = int(m["steps"])
    kmin, kmax = m.get("replay_batches_per_step_min"), m.get("replay_batches_per_step_max")
    if kmin is None or kmin != kmax or kmin < 1:
        raise SystemExit("%s: replay_batches_per_step が一定でない: %s %s" % (run, kmin, kmax))
    k = int(kmin)
    if len(cbs) < k * n:
        raise SystemExit("%s: cb が足りない: %d < %d" % (run, len(cbs), k * n))
    jsonl_us = float(m["step_us_median"])
    pers = {kk: period_us(cbs, kk, n) for kk in (1, 2, 3, 4) if len(cbs) >= kk * n}
    ok = {kk: abs(p - jsonl_us) / jsonl_us <= 0.05 for kk, p in pers.items()}
    only_k = ok.get(k, False) and not any(v for kk, v in ok.items() if kk != k)
    tail = cbs[len(cbs) - k * n:]
    g = []
    for i in range(n):
        grp = tail[i * k:(i + 1) * k]
        g.append(union_len([(c[2], c[2] + c[3]) for c in grp]) / 1000.0)
    per_pos = []
    for p in range(k):
        per_pos.append(statistics.median([tail[i * k + p][3] / 1000.0 for i in range(n)]))
    gaps = []
    for i in range(n):
        for p in range(k):
            j = i * k + p
            if j > 0:
                prev = tail[j - 1]
            elif len(cbs) > k * n:
                prev = cbs[len(cbs) - k * n - 1]
            else:
                continue
            gaps.append((p, (tail[j][2] - (prev[2] + prev[3])) / 1000.0))
    gap_pos = [statistics.median([v for pp, v in gaps if pp == p]) for p in range(k)]
    return {"run": os.path.basename(run.rstrip("/")), "cb_total": len(cbs), "k": k, "n": n,
            "jsonl_us": jsonl_us, "period_us": pers.get(k), "periods": pers, "valid_k_only": only_k,
            "G_us": statistics.median(g), "G_min": min(g), "G_max": max(g),
            "pos_gpu_us": per_pos, "pos_gap_before_us": gap_pos,
            "all_finite": m.get("all_finite"), "pad_row_zero": m.get("pad_row_zero"),
            "loss_first": m.get("loss_first"), "applied": m.get("replay_applied_steps"),
            "eager": m.get("replay_eager_steps"), "waits": (m.get("replay_waits_per_step_min"), m.get("replay_waits_per_step_max")),
            "diverged": m.get("replay_steps_diverged"), "shadow_mis": m.get("replay_shadows_mismatched"),
            "fallbacks": m.get("replay_fallbacks")}


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    for run in argv[1:]:
        s = summarize(run)
        print("== %s cb_total=%d cb/step=%d steps=%d valid_k_only=%s" % (s["run"], s["cb_total"], s["k"], s["n"], s["valid_k_only"]))
        print("jsonl_step_us=%.1f period_us=%.1f (K別 %s)" % (s["jsonl_us"], s["period_us"], {kk: round(v, 1) for kk, v in s["periods"].items()}))
        print("gpu_busy_us=%.1f (min %.1f max %.1f)" % (s["G_us"], s["G_min"], s["G_max"]))
        print("pos\tgpu_us\tgap_before_us")
        for p in range(s["k"]):
            print("%d\t%.1f\t%.1f" % (p, s["pos_gpu_us"][p], s["pos_gap_before_us"][p]))
        print("loss_first=%s all_finite=%s pad_row_zero=%s applied=%s eager=%s waits=%s diverged=%s shadows_mismatched=%s fallbacks=%s" % (
            s["loss_first"], s["all_finite"], s["pad_row_zero"], s["applied"], s["eager"], s["waits"], s["diverged"], s["shadow_mis"], s["fallbacks"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
