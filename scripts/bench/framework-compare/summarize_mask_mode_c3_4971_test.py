#!/usr/bin/env python3
"""summarize_mask_mode_c3_4971.py の自己検査。実行: python3 -I <this>"""
import importlib.util
import json
import os
import tempfile

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("s", os.path.join(here, "summarize_mask_mode_c3_4971.py"))
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)

# 判定の境界（丸め前）
assert s.verdict_ratio(100.0, 50.0, s.HALF) == "達成"  # ちょうど 1/2
assert s.verdict_ratio(100.0, 50.1, s.HALF) == "未達"
assert s.verdict_ratio(0.0, 0.0, s.HALF) == "判定不能"
assert s.verdict_ratio(300.0, 200.0, s.TWO_THIRDS) == "達成"
assert s.verdict_ratio(300.0, 200.5, s.TWO_THIRDS) == "未達"
assert s.verdict_gain(10000.0, 5000.0, s.RELU_MASK_MAX_GAIN_US) == "達成"  # ちょうど 5 ms
assert s.verdict_gain(10000.0, 5000.1, s.RELU_MASK_MAX_GAIN_US) == "未達"
assert s.verdict_deferred(0.0, 0.0, 0) == "達成"  # count=0
assert s.verdict_deferred(5000.0, 4000.0, 3) == "達成"  # ちょうど 1 ms 短縮
assert s.verdict_deferred(5000.0, 4000.1, 3) == "未達"
assert not s.loss_mismatch(2.2082286, 2.2082286)
assert s.loss_mismatch(2.3, 2.2082286)


def step(layer, dev, step_us, loss=2.2, **kw):
    r = {"kind": "step", "layer": layer, "device": dev, "seq_len": 135, "step_us_median": step_us,
         "sections_us_median": {}, "loss_first": loss, "all_finite": True, "pad_row_zero": True}
    r.update(kw)
    return r


def bd(deferred_count, deferred_us, reshape_us):
    inner = {"deferred_recompute": {"us": deferred_us, "count": deferred_count, "bytes": 0}}
    return {"kind": "backward_breakdown", "total_inner": inner,
            "vjp_by_label": {"Reshape": {"us": reshape_us, "count": 1},
                             "Max": {"us": reshape_us, "count": 1}, "Relu": {"us": reshape_us, "count": 1}}}


def write(root, name, dev, layer, rounds, rows_fn):
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    for r in range(1, rounds + 1):
        with open(os.path.join(d, f"r{r}_{dev}_{layer}.jsonl"), "w", encoding="utf-8") as f:
            for row in rows_fn(r):
                f.write(json.dumps(row) + "\n")


def sections(relu_mask_max=10000.0, drop=()):
    sec = {n: 1000.0 for n in s.LAYER_A_SECTIONS + s.CONV_SECTIONS}
    sec["fwd_relu_mask_max"] = relu_mask_max
    for n in drop:
        sec.pop(n, None)
    return sec


def make(root, rev, rounds, loss=2.2, relu_mask_max=10000.0, reshape=1000.0, dcount=0):
    for mode in s.MODES:
        for dev in s.DEVICES:
            write(root, f"{rev}-{mode}-T135", dev, "0", rounds, lambda r: [step("0", dev, 50000.0, loss)])
            write(root, f"{rev}-{mode}-T135", dev, "a", rounds,
                  lambda r: [step("a", dev, 50000.0, loss, sections_us_median=sections(relu_mask_max))])
            write(root, f"{rev}-{mode}-T135-d", dev, "d", rounds,
                  lambda r: [step("d", dev, 50000.0, loss), bd(dcount, 2000.0, reshape)])


with tempfile.TemporaryDirectory() as root:
    make(root, "base", 3)
    make(root, "after", 3, relu_mask_max=5000.0, reshape=500.0, dcount=0)
    text, ok = s.render(root, "base", "after")
    assert ok and text.count("| 達成 |") == 10 and "未達" not in text, text  # 5 行 × 2 機体

with tempfile.TemporaryDirectory() as root:
    make(root, "base", 3)
    make(root, "after", 3, relu_mask_max=5001.0, reshape=501.0, dcount=2)
    text, ok = s.render(root, "base", "after")
    assert ok and text.count("未達") >= 6, text

# round 不足は判定不能
with tempfile.TemporaryDirectory() as root:
    make(root, "base", 3)
    make(root, "after", 2)
    text, ok = s.render(root, "base", "after")
    assert not ok and "round が 2" in text

# 初回 loss が rev 間で不一致なら検出する
with tempfile.TemporaryDirectory() as root:
    make(root, "base", 3)
    make(root, "after", 3, loss=2.5)
    text, ok = s.render(root, "base", "after")
    assert not ok and "loss_first 不一致" in text

# 層 d の step 行欠落・層 a の必須区間欠落・VJP ラベル欠落は判定不能
for tweak in ("d_no_step", "a_missing_section", "d_missing_label"):
    with tempfile.TemporaryDirectory() as root:
        make(root, "base", 3)
        make(root, "after", 3)
        dev = s.DEVICES[0]
        if tweak == "d_no_step":
            write(root, "after-add-T135-d", dev, "d", 3, lambda r: [bd(0, 2000.0, 500.0)])
        elif tweak == "a_missing_section":
            write(root, "after-add-T135", dev, "a", 3,
                  lambda r: [step("a", dev, 50000.0, sections_us_median=sections(drop=("fwd_relu_mask_max",)))])
        else:
            row = bd(0, 2000.0, 500.0)
            del row["vjp_by_label"]["Relu"]
            write(root, "after-add-T135-d", dev, "d", 3, lambda r: [step("d", dev, 50000.0), row])
        text, ok = s.render(root, "base", "after")
        assert not ok, tweak

print("ok")
