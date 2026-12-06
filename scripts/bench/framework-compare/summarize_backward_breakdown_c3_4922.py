#!/usr/bin/env python3
"""逆伝播のうち層 B の op 単体に帰属しない差 R を分解して表にする（イシュー #4922）。

使い方: summarize_backward_breakdown_c3_4922.py <層0・A・B の outdir> <層 d の outdir>
- 入力: run_breakdown_train_c3_fixed_t_4833.sh の出力（r<round>_<dev>_{0,a,b}.jsonl）と
  run_backward_breakdown_c3_4922.sh の出力（r<round>_<dev>_d.jsonl）。同じコミットで測ること。
- R = 層 A の backward − Σ層 B の逆伝播。層 d の total を使い次の恒等式で 3 つに分ける。
  R = (a) VJP 以外の段 + ループ残り + (b) 層 B 未測定の op の VJP + (c) 測定済み op のグラフ内 VJP − Σ層 B
- 閉包: |Σ段 + 残り − 例側の壁時計| ≤ 2%、|層 d の backward − 層 A の backward| ≤ 10%。超えたら判定不能。
- 標準ライブラリのみ。
"""

import glob
import json
import os
import statistics
import sys

# 層 B の項目と op ラベルの対応（計測前に PROCEDURE.txt で固定。Add はマスク加算と bias 加算で共有）。
COVERED_LABELS = {
    "Conv2d", "Reshape", "Embedding", "Relu", "Max", "Add", "MatMul", "Concat",
}
NON_VJP_PHASES = [
    "loss_seed", "upstream_clone", "hooks", "node_materialize", "accumulate_add",
    "accumulate_move", "requires_grad_filter", "checkpoint_release", "unreached_skip", "finalize",
]
KINDS = ["contiguous_copy", "deferred_recompute", "host_to_device", "device_to_host", "device_wait"]
CLOSURE_WALL = 0.02
CLOSURE_LAYER_A = 0.10


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def med(xs):
    xs = list(xs)
    return statistics.median(xs) if xs else 0.0


def decompose(bd, layer_a_backward_us, layer_b_bwd_sum_us, step0_us):
    """層 d の 1 行（backward_breakdown）から差 R の分解を計算する（マイクロ秒）。"""
    phases = bd["phases"]
    non_vjp = sum(phases[p]["us"] for p in NON_VJP_PHASES)
    residual = bd["loop_residual_us"]
    covered = sum(v["us"] for k, v in bd["vjp_by_label"].items() if k in COVERED_LABELS)
    uncovered = sum(v["us"] for k, v in bd["vjp_by_label"].items() if k not in COVERED_LABELS)
    a_part = non_vjp + residual
    c_part = covered - layer_b_bwd_sum_us
    r_d = a_part + uncovered + c_part
    inner = {}
    for k in KINDS:
        inner[k] = sum(phases[p]["inner"][k]["us"] for p in NON_VJP_PHASES)
    closure_wall = abs(non_vjp + covered + uncovered + residual - bd["backward_wall_us"]) / max(bd["backward_wall_us"], 1e-9)
    closure_a = abs(bd["backward_wall_us"] - layer_a_backward_us) / max(layer_a_backward_us, 1e-9)
    return {
        "R_us": layer_a_backward_us - layer_b_bwd_sum_us,
        "R_from_d_us": r_d,
        "a_non_vjp_us": a_part,
        "a_inner_us": inner,
        "b_uncovered_vjp_us": uncovered,
        "c_covered_minus_b_us": c_part,
        "closure_wall": closure_wall,
        "closure_layer_a": closure_a,
        "closure_ok": closure_wall <= CLOSURE_WALL and closure_a <= CLOSURE_LAYER_A,
        "step0_us": step0_us,
    }


def pct(v, step0):
    return 100.0 * v / step0 if step0 else 0.0


def render(dev, d, teardown_us):
    s = d["step0_us"]
    lines = [f"## {dev}  層 0 step {s / 1e3:.1f} ms"]
    lines.append(f"R（層 A backward − Σ層 B）: {d['R_us'] / 1e3:.2f} ms（{pct(d['R_us'], s):.1f}%）")
    lines.append(f"R（層 d の恒等式）: {d['R_from_d_us'] / 1e3:.2f} ms")
    for key, name in [
        ("a_non_vjp_us", "(a) VJP 以外の段＋ループ残り"),
        ("b_uncovered_vjp_us", "(b) 層 B 未測定 op の VJP"),
        ("c_covered_minus_b_us", "(c) 測定済み op のグラフ内 VJP − 層 B"),
    ]:
        lines.append(f"  {name:<36} {d[key] / 1e3:8.2f} ms  {pct(d[key], s):5.1f}%")
    lines.append("  (a) の内側種別（排他時間）:")
    for k in KINDS:
        v = d["a_inner_us"][k]
        lines.append(f"    {k:<20} {v / 1e3:8.2f} ms  {pct(v, s):5.1f}%")
    ok = "成立" if d["closure_ok"] else "判定不能（許容超過）"
    lines.append(
        f"閉包: 壁時計 {100 * d['closure_wall']:.2f}%（許容 2%）・層 A 比 {100 * d['closure_layer_a']:.2f}%（許容 10%）→ {ok}"
    )
    lines.append(f"tape の後始末（backward 区間の外）: {teardown_us / 1e3:.2f} ms")
    return "\n".join(lines)


def hard_violations(z, a, dl):
    """層 0・A・d の step 行から hard 条件（loss 有限・padding 行ゼロ・初回 loss 一致）の違反を列挙する。"""
    steps = list(z) + list(a)
    for rows in dl:
        s = [x for x in rows if x.get("kind") == "step"]
        if not s:
            return ["層 d の step 行なし"]
        steps.append(s[0])
    bad = []
    if not all(r.get("all_finite") is True for r in steps):
        bad.append("loss 非有限")
    if not all(r.get("pad_row_zero") is True for r in steps):
        bad.append("padding 行が非ゼロ")
    if len({r.get("loss_first") for r in steps}) != 1:
        bad.append("初回 loss 不一致")
    return bad


def summarize(d0, dd):
    out = []
    for dev in ("cpu", "metal"):
        z = [load(p)[0] for p in sorted(glob.glob(f"{d0}/r*_{dev}_0.jsonl"))]
        a = [load(p)[0] for p in sorted(glob.glob(f"{d0}/r*_{dev}_a.jsonl"))]
        b = [load(p) for p in sorted(glob.glob(f"{d0}/r*_{dev}_b.jsonl"))]
        dl = [load(p) for p in sorted(glob.glob(f"{dd}/r*_{dev}_d.jsonl"))]
        if not (z or a or b or dl):
            continue
        if not (z and a and b and dl):
            out.append(f"## {dev}\n判定不能（入力欠損: 層 0={len(z)}・A={len(a)}・B={len(b)}・d={len(dl)} 件）")
            continue
        bad = hard_violations(z, a, dl)
        if bad:
            out.append(f"## {dev}\n判定不能（hard 条件不成立: {'・'.join(bad)}）")
            continue
        step0 = med(r["step_us_median"] for r in z)
        back_a = med(r["sections_us_median"]["backward"] for r in a)
        ops = [o["op"] for o in b[0]]
        b_sum = sum(med(next(o for o in r if o["op"] == op)["bwd_us"] for r in b) for op in ops)
        bds = [next(x for x in rows if x["kind"] == "backward_breakdown") for rows in dl]
        merged = merge_bd(bds)
        res = decompose(merged, back_a, b_sum, step0)
        out.append(render(dev, res, merged["teardown_outside_backward_us"]))
    return "\n\n".join(out)


def merge_bd(bds):
    """round 間の中央値を取った 1 行にまとめる。"""
    def m(path):
        vals = []
        for b in bds:
            x = b
            for p in path:
                x = x[p]
            vals.append(x)
        return med(vals)

    out = {
        "backward_wall_us": m(["backward_wall_us"]),
        "phase_sum_us": m(["phase_sum_us"]),
        "loop_residual_us": m(["loop_residual_us"]),
        "teardown_outside_backward_us": m(["teardown_outside_backward_us"]),
        "phases": {},
        "vjp_by_label": {},
    }
    for p in bds[0]["phases"]:
        out["phases"][p] = {
            "us": m(["phases", p, "us"]),
            "inner": {k: {"us": m(["phases", p, "inner", k, "us"])} for k in KINDS},
        }
    labels = sorted({k for b in bds for k in b["vjp_by_label"]})
    for lab in labels:
        vals = [b["vjp_by_label"].get(lab, {"us": 0.0})["us"] for b in bds]
        out["vjp_by_label"][lab] = {"us": med(vals)}
    return out


def main(argv):
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    print(summarize(argv[1], argv[2]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
