#!/usr/bin/env python3
"""#5285 の集計（PROCEDURE.txt の有効条件）。値は診断値で、判定には使わない。
使い方: python3 -I aggregate_5285.py aggregate <dir>   （<dir> は driver.sh の out。k/・driver.log）
        python3 -I aggregate_5285.py self-test
標準ライブラリだけを使う。"""
import json
import os
import statistics as st
import sys

ROUNDS = [1, 2, 3, 4, 5]
MIN_RUNS = 3
MIN_APPLIED = 59


def read_last(path):
    last = None
    if not os.path.exists(path):
        return None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                last = json.loads(line)
    return last


def read_rc(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def time_run_problems(arm, rc, row):
    """time の 1 run が有効条件を外れた理由（空なら有効）。"""
    p = []
    if rc != 0:
        p.append(f"rc={rc}")
    if not row or row.get("kind") != "step":
        return p + ["最終行が kind:step でない"]
    if row.get("replay_applied_steps", 0) < MIN_APPLIED:
        p.append("replay_applied_steps が少ない")
    if row.get("replay_waits_per_step_min") != 2 or row.get("replay_waits_per_step_max") != 2:
        p.append("待ちが 2 回でない")
    has = "replay_pre_encode" in row
    if arm == "off":
        if has:
            p.append("off なのに replay_pre_encode がある")
    else:
        if row.get("replay_pre_encode") != "on":
            p.append("on なのに replay_pre_encode が on でない")
        commits = row.get("replay_pre_encode_commits", 0)
        if commits < row.get("replay_applied_steps", 0):
            p.append("commits が再生 step 数より少ない（効いていない）")
        if row.get("replay_pre_encode_discards", 1) != 0:
            p.append("discards が 0 でない")
        if row.get("replay_pre_encode_fallbacks", 1) != 0:
            p.append("fallbacks が 0 でない")
        if row.get("replay_deferred_commits", 0) < commits:
            p.append("Metal 側の commit が計画側より少ない")
        p += probe_problems(row, commits)
    return p


def probe_problems(row, commits):
    """先行 encode の中の完了待ちの探り（begin から待ち 1 の直前までの増分が 0）。"""
    p = []
    if row.get("replay_pre_encode_probe_steps", 0) < commits:
        p.append("探りが測った step 数が commits より少ない")
    if row.get("replay_pre_encode_probe_max_waits", 1) != 0:
        p.append("先行 encode の中に完了待ちが入っている（増分が 0 でない）")
    return p


def verify_problems(arm, rc, row):
    p = []
    if rc != 0:
        p.append(f"rc={rc}")
    if not row or row.get("kind") != "verify_replay":
        return p + ["最終行が kind:verify_replay でない"]
    if row.get("pass") is not True:
        p.append("pass が true でない")
    if row.get("mismatch_elems", 0) != 0:
        p.append("mismatch_elems が 0 でない")
    if arm == "on":
        commits = row.get("replay_pre_encode_commits", 0)
        if row.get("replay_pre_encode") != "on" or commits < 1:
            p.append("on なのに commits が 0（効いていない）")
        if row.get("replay_pre_encode_fallbacks", 1) != 0:
            p.append("fallbacks が 0 でない")
        if row.get("replay_deferred_commits", 0) < commits:
            p.append("Metal 側の commit が計画側より少ない")
        p += probe_problems(row, commits)
    elif "replay_pre_encode" in row:
        p.append("off なのに replay_pre_encode がある")
    return p


def aggregate(d):
    k = os.path.join(d, "k")
    out = []
    for arm in ("off", "on"):
        row = read_last(os.path.join(k, f"verify-{arm}.jsonl"))
        pr = verify_problems(arm, read_rc(os.path.join(k, f"verify-{arm}.rc")), row)
        keys = {x: row.get(x) for x in ("pass", "mismatch_elems", "replayed_steps", "replay_pre_encode_commits",
                                        "replay_pre_encode_discards", "replay_pre_encode_fallbacks",
                                        "replay_deferred_commits", "replay_deferred_discards",
                                        "replay_pre_encode_probe_steps", "replay_pre_encode_probe_max_waits")} if row else {}
        out.append(f"verify {arm}: {'OK' if not pr else 'NG ' + '; '.join(pr)} {keys}")
    vals = {"off": {}, "on": {}}
    for r in ROUNDS:
        for arm in ("off", "on"):
            row = read_last(os.path.join(k, f"r{r}-{arm}.jsonl"))
            pr = time_run_problems(arm, read_rc(os.path.join(k, f"r{r}-{arm}.rc")), row)
            if pr:
                out.append(f"  r{r} {arm}: 除外 {'; '.join(pr)}")
            else:
                vals[arm][r] = row["step_us_median"]
    for arm in ("off", "on"):
        v = list(vals[arm].values())
        if len(v) < MIN_RUNS:
            out.append(f"time {arm}: 不成立（有効 run {len(v)} < {MIN_RUNS}）")
        else:
            out.append(f"time {arm}: n={len(v)} median={st.median(v):.1f}us min={min(v):.1f} max={max(v):.1f} （参考・判定に使わない）")
    both = [r for r in ROUNDS if r in vals["off"] and r in vals["on"]]
    if both:
        less = sum(vals["on"][r] < vals["off"][r] for r in both)
        out.append(f"同じ round の対 {len(both)} 組のうち on が off より短い: {less} 組（差の大きさは足し引きしない）")
    return "\n".join(out)


def self_test():
    ok = {"kind": "step", "step_us_median": 1.0, "replay_applied_steps": 69, "replay_waits_per_step_min": 2,
          "replay_waits_per_step_max": 2}
    on = dict(ok, replay_pre_encode="on", replay_pre_encode_commits=69, replay_pre_encode_discards=0,
              replay_pre_encode_fallbacks=0, replay_deferred_commits=69,
              replay_pre_encode_probe_steps=69, replay_pre_encode_probe_max_waits=0)
    assert time_run_problems("off", 0, ok) == []
    assert time_run_problems("on", 0, on) == []
    assert time_run_problems("on", 0, ok), "on なのに効いていない run を通した"
    assert time_run_problems("on", 0, dict(on, replay_pre_encode_commits=3))
    assert time_run_problems("on", 0, dict(on, replay_pre_encode_fallbacks=1))
    assert time_run_problems("on", 0, dict(on, replay_deferred_commits=0))
    assert time_run_problems("on", 0, dict(on, replay_pre_encode_probe_max_waits=1)), "待ちが入った on を通した"
    assert time_run_problems("on", 0, dict(on, replay_pre_encode_probe_steps=0))
    assert time_run_problems("off", 0, on), "off に on のキーがある run を通した"
    assert time_run_problems("off", 1, ok) and time_run_problems("off", 0, dict(ok, replay_waits_per_step_max=3))
    assert time_run_problems("off", 0, dict(ok, replay_applied_steps=3))
    vok = {"kind": "verify_replay", "pass": True, "mismatch_elems": 0}
    von = dict(vok, replay_pre_encode="on", replay_pre_encode_commits=58, replay_pre_encode_fallbacks=0,
               replay_deferred_commits=58, replay_pre_encode_probe_steps=58,
               replay_pre_encode_probe_max_waits=0)
    assert verify_problems("off", 0, vok) == [] and verify_problems("on", 0, von) == []
    assert verify_problems("on", 0, dict(von, replay_pre_encode_probe_max_waits=1))
    assert verify_problems("on", 0, vok), "効いていない on の verify を通した"
    assert verify_problems("on", 0, dict(von, **{"pass": False}))
    print("self-test OK")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "self-test":
        self_test()
    elif len(sys.argv) == 3 and sys.argv[1] == "aggregate":
        print(aggregate(sys.argv[2]))
    else:
        sys.exit(__doc__)
