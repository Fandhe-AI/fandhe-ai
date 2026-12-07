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
import re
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
# 層 B の測定項目（1 回ずつ測る）と、学習グラフ内での実行回数（層 B は 1 本分のみ測る op は回数を掛ける）。
# relu_mask_max は 3 本の畳み込み枝それぞれで走るため 3 回分。conv1d_k3/k5/k7・embedding・cat3・linear は各 1 回。
LAYER_B_OPS = {
    "embedding": 1, "conv1d_k3": 1, "conv1d_k5": 1, "conv1d_k7": 1,
    "relu_mask_max": 3, "cat3": 1, "linear": 1,
}
# 系列長ごとの初回 loss の基準値。出典: docs/perf/train-c3-step-breakdown.md の T=256 の値。
# 基準値のない系列長は判定不能にする（loss の許容は下の LOSS_* と共通）。
BASELINE_LOSS_FIRST = {256: 2.2082286}
EXPECTED_ROUNDS = frozenset({1, 2, 3, 4, 5})
LOSS_REL_TOL = 1e-3
LOSS_ABS_TOL = 1e-5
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
    steps = [r for r in list(z) + list(a) if isinstance(r, dict)]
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


def load_rounds(pattern):
    """{round 番号: 行リスト}。round はファイル名 r<N>_ から取る。"""
    out = {}
    for p in sorted(glob.glob(pattern)):
        m = re.search(r"/r(\d+)_[^/]*$", p)
        if m:
            out[int(m.group(1))] = load(p)
    return out


def read_env(outdir):
    """outdir/env_info.txt の rev=・chip= 行を読む（ランナーの書式）。読めない・欠落は None を値にする。"""
    found = {"rev": None, "chip": None}
    try:
        with open(os.path.join(outdir, "env_info.txt"), encoding="utf-8") as f:
            for line in f:
                for k in found:
                    if line.startswith(k + "="):
                        found[k] = line[len(k) + 1:].strip() or None
    except OSError:
        pass
    return found


def env_violations(d0, dd):
    """層 0・A・B と層 d が同じ rev・chip で測られたかを検査する。欠落・不一致は不成立。"""
    e0, ed = read_env(d0), read_env(dd)
    bad = []
    for k in ("rev", "chip"):
        if e0[k] is None or ed[k] is None:
            bad.append(f"env_info.txt の {k} が欠落（層0・A・B={e0[k]!r}・d={ed[k]!r}）")
        elif e0[k] != ed[k]:
            bad.append(f"{k} が層間で不一致（層0・A・B={e0[k]!r}・d={ed[k]!r}）")
    return bad


def input_violations(z, a, b, dl):
    """入力の整合（round 集合・seq_len・層 B の op 集合）の違反を列挙する。各引数は {round: 行リスト}。"""
    bad = []
    for k, v in {"層0": z, "A": a, "B": b, "d": dl}.items():
        if set(v) != EXPECTED_ROUNDS:
            bad.append(f"round 集合が期待 {sorted(EXPECTED_ROUNDS)} と不一致 {k}={sorted(v)}")
    rounds = {"層0": set(z), "A": set(a), "B": set(b), "d": set(dl)}
    if len({frozenset(v) for v in rounds.values()}) != 1:
        bad.append("round 集合が層間で不一致 " + ", ".join(f"{k}={sorted(v)}" for k, v in rounds.items()))
    for k, v in {"層0": z, "A": a, "B": b, "d": dl}.items():
        if any(not rows for rows in v.values()):
            bad.append(f"空の JSONL がある {k}")
    if bad:
        return list(dict.fromkeys(bad))
    seqs = set()
    for layer in (z, a):
        for rows in layer.values():
            seqs.add(rows[0].get("seq_len"))
    for rows in b.values():
        seqs.update(o.get("seq_len") for o in rows)
        ops = [o.get("op") for o in rows]
        if sorted(ops) != sorted(LAYER_B_OPS):
            bad.append(f"層 B の op 集合が想定外 {sorted(ops)}")
    for rows in dl.values():
        seqs.update(x.get("seq_len") for x in rows if x.get("kind") in ("step", "backward_breakdown"))
    if len(seqs) != 1 or None in seqs:
        bad.append(f"seq_len が層間で不一致または欠落 {sorted(seqs, key=str)}")
    return list(dict.fromkeys(bad))


def baseline_violations(loss_first, seq_len):
    """初回 loss を系列長ごとの基準値と照合する。基準値がない系列長は不成立。"""
    if isinstance(loss_first, bool) or not isinstance(loss_first, (int, float)):
        return [f"初回 loss が数値でない {loss_first!r}"]
    base = BASELINE_LOSS_FIRST.get(seq_len)
    if base is None:
        return [f"seq_len={seq_len} の初回 loss 基準値なし"]
    if not losses_close(loss_first, base):
        return [f"初回 loss が基準値と不一致 {loss_first!r} vs {base!r}"]
    return []


def losses_close(x, y):
    d = abs(x - y)
    return d < LOSS_ABS_TOL or d < LOSS_REL_TOL * max(abs(x), abs(y))


def summarize(d0, dd):
    env_bad = env_violations(d0, dd)
    if env_bad:
        return "## 全体\n判定不能（実行環境の不一致: " + "・".join(env_bad) + "）"
    out = []
    losses = {}
    for dev in ("cpu", "metal"):
        zr = load_rounds(f"{d0}/r*_{dev}_0.jsonl")
        ar = load_rounds(f"{d0}/r*_{dev}_a.jsonl")
        br = load_rounds(f"{d0}/r*_{dev}_b.jsonl")
        dr = load_rounds(f"{dd}/r*_{dev}_d.jsonl")
        if not (zr or ar or br or dr):
            continue
        if not (zr and ar and br and dr):
            out.append(
                f"## {dev}\n判定不能（入力欠損: 層 0={len(zr)}・A={len(ar)}・B={len(br)}・d={len(dr)} 件）"
            )
            continue
        bad = input_violations(zr, ar, br, dr)
        if not bad:
            z = [v[0] for v in zr.values()]
            a = [v[0] for v in ar.values()]
            dl = list(dr.values())
            bad = hard_violations(z, a, dl)
        if not bad:  # 入力・run 間の一致が済んでから基準値と照合する
            bad = baseline_violations(z[0].get("loss_first"), z[0].get("seq_len"))
        if bad:
            out.append(f"## {dev}\n判定不能（入力・hard 条件不成立: {'・'.join(bad)}）")
            continue
        try:
            text, loss = summarize_dev(dev, zr, ar, br, dr)
        except (KeyError, IndexError, StopIteration, TypeError, ValueError) as e:
            out.append(f"## {dev}\n判定不能（入力のキー・op 欠落: {type(e).__name__} {e}）")
            continue
        losses[dev] = loss
        out.append(text)
    if len(losses) == 2 and not losses_close(losses["cpu"], losses["metal"]):
        out.append(f"## 全体\n判定不能（デバイス間で初回 loss が不一致: cpu={losses['cpu']!r}・metal={losses['metal']!r}）")
    return "\n\n".join(out)


def summarize_dev(dev, zr, ar, br, dr):
    """検査済みの入力から 1 デバイス分の表を作る。キー・op 欠落は呼び出し側が判定不能にする。"""
    z = [v[0] for v in zr.values()]
    a = [v[0] for v in ar.values()]
    b = list(br.values())
    dl = list(dr.values())
    step0 = med(r["step_us_median"] for r in z)
    back_a = med(r["sections_us_median"]["backward"] for r in a)
    b_sum = sum(
        n * med(next(o for o in r if o["op"] == op)["bwd_us"] for r in b) for op, n in LAYER_B_OPS.items()
    )
    loss = z[0]["loss_first"]  # hard_violations で全 run 一致済み
    bds = [next(x for x in rows if x["kind"] == "backward_breakdown") for rows in dl]
    merged = merge_bd(bds)
    res = decompose(merged, back_a, b_sum, step0)
    return render(dev, res, merged["teardown_outside_backward_us"]) + f"\n初回 loss: {loss!r}", loss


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
