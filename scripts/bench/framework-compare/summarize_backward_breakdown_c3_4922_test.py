#!/usr/bin/env python3
"""summarize_backward_breakdown_c3_4922.py の自己検査。実行: python3 -I <this>"""
import importlib.util
import os

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("s", os.path.join(here, "summarize_backward_breakdown_c3_4922.py"))
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)

KINDS = s.KINDS


def inner(**kw):
    return {k: {"us": float(kw.get(k, 0.0))} for k in KINDS}


phases = {p: {"us": 0.0, "inner": inner()} for p in s.NON_VJP_PHASES + ["vjp"]}
phases["node_materialize"] = {"us": 1000.0, "inner": inner(deferred_recompute=900.0)}
phases["accumulate_add"] = {"us": 500.0, "inner": inner(device_wait=200.0)}
bd = {
    "phases": phases,
    "vjp_by_label": {"Conv2d": {"us": 10000.0}, "Dropout": {"us": 300.0}, "MatMul": {"us": 100.0}},
    "loop_residual_us": 100.0,
    "phase_sum_us": 11900.0,
    "backward_wall_us": 12000.0,
}
# Σ層 B = 9500 のとき: a = 1000+500+100、b = 300、c = 10100 - 9500
r = s.decompose(bd, 12100.0, 9500.0, 50000.0)
assert r["a_non_vjp_us"] == 1600.0
assert r["b_uncovered_vjp_us"] == 300.0
assert r["c_covered_minus_b_us"] == 600.0
assert r["R_from_d_us"] == 2500.0 and r["R_us"] == 2600.0
assert r["a_inner_us"]["deferred_recompute"] == 900.0 and r["a_inner_us"]["device_wait"] == 200.0
assert r["closure_ok"]
# 壁時計との差が 2% を超える、または層 A との差が 10% を超えると判定不能になる
# 閉包は phase_sum_us ではなく表示項目（non_vjp + covered + uncovered + residual）の合計で検査する
bad = dict(bd, vjp_by_label={"Conv2d": {"us": 7000.0}, "Dropout": {"us": 300.0}, "MatMul": {"us": 100.0}})
assert not s.decompose(bad, 12100.0, 9500.0, 50000.0)["closure_ok"]
assert s.decompose(dict(bd, phase_sum_us=1.0), 12100.0, 9500.0, 50000.0)["closure_ok"]
assert not s.decompose(bd, 20000.0, 9500.0, 50000.0)["closure_ok"]
assert "判定不能" in s.render("cpu", s.decompose(bad, 12100.0, 9500.0, 50000.0), 20.0)
assert "成立" in s.render("cpu", r, 20.0)
# hard 条件: 全 run の loss 有限・padding 行ゼロ・初回 loss 一致を集計前に検査する
ok_row = {"all_finite": True, "pad_row_zero": True, "loss_first": 1.5}
d_ok = [[dict(ok_row, kind="step")]]
assert s.hard_violations([ok_row], [ok_row], d_ok) == []
assert s.hard_violations([dict(ok_row, all_finite=False)], [ok_row], d_ok)
assert s.hard_violations([ok_row], [dict(ok_row, pad_row_zero=False)], d_ok)
assert s.hard_violations([ok_row], [dict(ok_row, loss_first=2.0)], d_ok)
assert s.hard_violations([ok_row], [ok_row], [[]])

# 層 B は relu_mask_max を 3 本分として数える。入力検査: round 集合・seq_len・op 集合
assert s.LAYER_B_OPS["relu_mask_max"] == 3 and sum(s.LAYER_B_OPS.values()) == 9
def srow(t):
    return [dict(ok_row, kind="step", seq_len=t)]
def brows(t):
    return [{"op": o, "seq_len": t, "bwd_us": 1.0} for o in s.LAYER_B_OPS]
def dsets(t, rounds=(1, 2, 3, 4, 5)):
    return (
        {r: srow(t) for r in rounds}, {r: srow(t) for r in rounds}, {r: brows(t) for r in rounds},
        {r: srow(t) + [{"kind": "backward_breakdown", "seq_len": t}] for r in rounds},
    )
assert s.input_violations(*dsets(128)) == []
z, a, b, d = dsets(128)
b[2] = brows(64)
assert s.input_violations(z, a, b, d)
z, a, b, d = dsets(128)
del d[2]
assert s.input_violations(z, a, b, d)
z, a, b, d = dsets(128)
b[1] = brows(128)[:-1]
assert s.input_violations(z, a, b, d)
# round 集合は {1..5} と一致させる（不足・範囲外・欠落は不成立。重複は dict キーで 1 件に潰れ不足として検出）
for rs in [(1, 2, 3, 4), (1, 2, 3, 4, 5, 6), (0, 1, 2, 3, 4), (1,)]:
    assert any("期待" in v for v in s.input_violations(*dsets(128, rs))), rs
# 初回 loss の基準値照合（T=256 は 2.2082286。許容は loss 一致判定と共通。基準値なしの系列長は不成立）
assert s.baseline_violations(2.2082286, 256) == []
assert s.baseline_violations(2.2082290, 256) == []
assert s.baseline_violations(2.3, 256)
assert s.baseline_violations(1.5, 128)
assert s.losses_close(1.5, 1.5000001) and not s.losses_close(1.5, 1.6)
assert s.baseline_violations(None, 256)

# 空の JSONL は例外でなく不成立にする
z, a, b, d = dsets(128)
a[3] = []
assert any("空" in v for v in s.input_violations(z, a, b, d))

# env_info.txt の rev・chip 検査（不一致・欠落は不成立）と、欠損入力での判定不能化
import json
import tempfile
def mkdir(root, name, env, files):
    p = os.path.join(root, name)
    os.makedirs(p)
    if env is not None:
        with open(os.path.join(p, "env_info.txt"), "w") as f:
            f.write(env)
    for fn, rows in files.items():
        with open(os.path.join(p, fn), "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
    return p
E_OK = "chip=Apple M4\nrev=abc\n2026-12-07T00:00:00Z\n"
with tempfile.TemporaryDirectory() as root:
    p0 = mkdir(root, "p0", E_OK, {})
    assert s.env_violations(p0, mkdir(root, "p1", E_OK, {})) == []
    assert s.env_violations(p0, mkdir(root, "p2", "chip=Apple M4\nrev=xyz\n", {}))
    assert s.env_violations(p0, mkdir(root, "p3", "chip=Apple M3\nrev=abc\n", {}))
    assert s.env_violations(p0, mkdir(root, "p4", "chip=Apple M4\n", {}))
    assert s.env_violations(p0, mkdir(root, "p5", None, {}))
    # env 不一致なら集計せず判定不能
    assert "判定不能" in s.summarize(p0, os.path.join(root, "p2"))
    # 空の JSONL・キー欠落・op 欠落で例外を出さず判定不能にする
    full = {}
    for r in range(1, 6):
        z0 = dict(ok_row, kind="step", seq_len=256, loss_first=2.2082286, step_us_median=1.0)
        full[f"r{r}_cpu_0.jsonl"] = [z0]
        full[f"r{r}_cpu_a.jsonl"] = [dict(z0, sections_us_median={"backward": 1.0})]
        full[f"r{r}_cpu_b.jsonl"] = [{"op": o, "seq_len": 256, "bwd_us": 1.0} for o in s.LAYER_B_OPS]
    dfull = {f"r{r}_cpu_d.jsonl": [dict(ok_row, kind="step", seq_len=256, loss_first=2.2082286)] for r in range(1, 6)}
    q0 = mkdir(root, "q0", E_OK, full)
    q1 = mkdir(root, "q1", E_OK, dfull)  # backward_breakdown 行なし
    out = s.summarize(q0, q1)
    assert "判定不能" in out, out
    dempty = dict(dfull, **{"r3_cpu_d.jsonl": []})
    out = s.summarize(q0, mkdir(root, "q2", E_OK, dempty))
    assert "判定不能" in out, out
    nokey = {k: [{kk: vv for kk, vv in v[0].items() if kk != "loss_first"}] for k, v in full.items()}
    out = s.summarize(mkdir(root, "q3", E_OK, nokey), q1)
    assert "判定不能" in out, out
print("ok")
