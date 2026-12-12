#!/usr/bin/env python3
"""イシュー #4921: 常駐 conv 逆伝播（現行経路）の GPU 内訳の集計と優先順の振り分け（stdlib のみ）。

手順の正本: docs/perf/logs/conv-bwd-wait-split-4921/RULE.txt。
- 入力: ランナーの results JSONL（1 round 1 行。k・arm・stage 別に 5 行ずつ。dx_reorder の無い旧ログも読む）。
- 代表値は 5 round の中央値の中央値。min-max を併記する。
- hard 条件違反（行数不足・W0 の wait != 1・必須キー欠落・ラベル列の不一致）は非 0 終了（fail-closed）。
- 使い方: summarize_conv_bwd_wait_split_4921.py <results.jsonl>   /   テストは _test.py を参照。
"""
import json
import statistics
import sys

ROUNDS = 5
KS = (3, 5, 7)
STAGES = ("im2col_x", "dw_gemm", "dw_reduce", "dx_reorder", "dx_gemm", "col2im")
# dX が統合 GEMM 経路になる前（#5055 より前）のログの段。
STAGES_BEFORE_5055 = ("im2col_x", "dw_gemm", "dw_reduce", "dx_gemm", "col2im")
REF_STEP_US = 51_000.0  # 実 step の待ち（約 51 ms）
REF_W0_US = {3: 17816.0, 5: 21280.0, 7: 24576.0}  # 設計記録 §8.3
REF_LAYER_B_US = {3: 4800.0, 5: 6900.0, 7: 8300.0}  # train-c3-step-breakdown.md §18.2 層 B
REF_GPU_US = {3: 3065.0, 5: 4966.0, 7: 6807.0}  # 設計記録 §13 の推定
REDUCE_RECHECK = 0.4  # §13 再検討条件 (a)


class HardFail(Exception):
    pass


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError as e:
                raise HardFail(f"{path}:{n}: JSON 不正: {e}")
    return rows


def pick(rows, k, arm, stage=None):
    out = [
        r
        for r in rows
        if r.get("k") == k and r.get("arm") == arm and r.get("stage") == stage
    ]
    if len(out) != ROUNDS:
        raise HardFail(f"k={k} arm={arm} stage={stage}: {len(out)} 行（{ROUNDS} 行必要）")
    return out


def stages_of(rows):
    """ログの段構成。dx_reorder が 1 行でもあれば今の 6 段とみなす（欠けは pick が落とす）。"""
    new = any(r.get("stage") == "dx_reorder" for r in rows)
    return STAGES if new else STAGES_BEFORE_5055


def rep(rs, key):
    try:
        v = [float(r[key]) for r in rs]
    except KeyError:
        raise HardFail(f"キー欠落: {key}")
    return statistics.median(v), min(v), max(v)


def summarize(rows):
    res = {}
    stages = stages_of(rows)
    for k in KS:
        w0 = pick(rows, k, "w0")
        for r in w0:
            if r.get("wait_min") != 1 or r.get("wait_max") != 1:
                raise HardFail(f"k={k} W0: wait の差分が 1 でない: {r}")
            if r.get("encode_calls_min") != r.get("encode_calls_max"):
                raise HardFail(f"k={k} W0: encode_calls が反復間で揺れた: {r}")
        w1 = pick(rows, k, "w1")
        w2 = {s: pick(rows, k, "w2", s) for s in stages}
        host_db = pick(rows, k, "w2", "host_db")
        # 構造検査の再確認: W1 のラベル列 == 全段のラベル列の連結・W0 の encode 数 == W1 の dispatch 数。
        for i in range(ROUNDS):
            joined = [l for s in stages for l in w2[s][i].get("label_seq", [])]
            if joined != w1[i].get("label_seq"):
                raise HardFail(f"k={k} round{i}: W2 のラベル列の連結が W1 と一致しない")
            if w0[i].get("encode_calls_max") != w1[i].get("dispatches"):
                raise HardFail(f"k={k} round{i}: W0 の encode 数が W1 の dispatch 数と違う")
        f0 = pick(rows, k, "f0", "floor")
        f1 = pick(rows, k, "f1", "floor")
        d = {"w0_wall": rep(w0, "wall_us")}
        for key in (
            "upload_us",
            "encode_w_us",
            "encode_x_us",
            "commit_wait_us",
            "gpu_busy_us",
            "host_fixed_us",
            "readout_us",
            "host_db_us",
            "host_post_us",
            "wall_us",
            "dispatches",
        ):
            d["w1_" + key] = rep(w1, key)
        d["w1_batches_max"] = max(int(r["batches"]) for r in w1)
        d["w2"] = {
            s: {
                key: rep(w2[s], key)
                for key in ("encode_us", "commit_wait_us", "gpu_busy_us", "host_fixed_us", "dispatches")
            }
            for s in stages
        }
        d["w2_host_db"] = rep(host_db, "wall_us")
        d["f0_commit_wait"] = rep(f0, "commit_wait_us")
        d["f1_commit_wait"] = rep(f1, "commit_wait_us")
        d["f1_depth"] = rep(f1, "depth")
        res[k] = d
    return res


def classify(res):
    """RULE.txt「振り分け」を k 別・機械的に適用する。戻りは (k 別の結果, 全体注記)。"""
    notes = []
    wall_sum = sum(res[k]["w0_wall"][0] for k in KS)
    split = any(res[k]["w1_batches_max"] > 1 for k in KS)
    if split or wall_sum < 0.5 * REF_STEP_US:
        notes.append(
            "規則 5: 孤立実行は下限（優先順は参考扱い）。"
            f"（バッチ分割={split}・W0 wall 和={wall_sum / 1000:.1f} ms・実 step の待ち約 51 ms）"
        )
    per_k = {}
    for k in KS:
        d = res[k]
        cw = d["w1_commit_wait_us"][0]
        hit = []
        ratios = {}
        hf = d["w1_host_fixed_us"][0] / cw if cw else 0.0
        ratios["dispatch の一括化・削減"] = hf
        if hf >= 0.5 and d["f1_commit_wait"][0] >= 0.5 * d["w1_host_fixed_us"][0]:
            hit.append("dispatch の一括化・削減")
        gb = d["w1_gpu_busy_us"][0] / cw if cw else 0.0
        tot = sum(d["w2"][s]["gpu_busy_us"][0] for s in d["w2"])
        top = max(d["w2"], key=lambda s: d["w2"][s]["gpu_busy_us"][0])
        share = d["w2"][top]["gpu_busy_us"][0] / tot if tot else 0.0
        ratios[f"カーネル改善（{top}）"] = gb
        if gb >= 0.5 and share >= 0.4:
            hit.append(f"カーネル改善（{top}）")
        xfer = (
            d["w1_upload_us"][0] + d["w1_readout_us"][0] + d["w1_host_post_us"][0]
        ) / d["w1_wall_us"][0]
        ratios["案 2（一括 API）または転送の削減"] = xfer
        if xfer >= 0.30:
            hit.append("案 2（一括 API）または転送の削減")
        if len(hit) == 1:
            verdict = f"{hit[0]} を最優先"
        else:
            order = sorted(ratios.items(), key=lambda kv: -kv[1])
            verdict = "単独の支配項なし（比の大きい順: " + "、".join(
                f"{n}={v:.2f}" for n, v in order
            ) + "）"
        reduce_share = d["w2"]["dw_reduce"]["gpu_busy_us"][0] / tot if tot else 0.0
        host_db_ratio = d["w1_host_db_us"][0] / d["w1_wall_us"][0]
        per_k[k] = dict(
            verdict=verdict, hf=hf, gb=gb, top=top, share=share, xfer=xfer,
            tot=tot, reduce_share=reduce_share, host_db_ratio=host_db_ratio,
        )
    return per_k, notes


def render(res):
    per_k, notes = classify(res)
    out = ["# conv 逆伝播の GPU 内訳（#4921・現行の常駐経路）", ""]
    for k in KS:
        d = res[k]
        p = per_k[k]
        out.append(f"## k={k}")
        out.append(
            f"- W0 wall: {d['w0_wall'][0]:.1f} us（min {d['w0_wall'][1]:.1f}・max {d['w0_wall'][2]:.1f}）"
        )
        for key in (
            "upload_us",
            "encode_w_us",
            "encode_x_us",
            "commit_wait_us",
            "gpu_busy_us",
            "host_fixed_us",
            "readout_us",
            "host_db_us",
            "host_post_us",
            "wall_us",
        ):
            m, lo, hi = d["w1_" + key]
            out.append(f"- W1 {key}: {m:.1f}（min {lo:.1f}・max {hi:.1f}）")
        out.append(
            f"- W1 dispatch 数: {d['w1_dispatches'][0]:.0f}・バッチ数最大: {d['w1_batches_max']}"
        )
        for s in d["w2"]:
            g = d["w2"][s]
            out.append(
                f"- W2 {s}: gpu_busy {g['gpu_busy_us'][0]:.1f}・commit_wait {g['commit_wait_us'][0]:.1f}"
                f"・host_fixed {g['host_fixed_us'][0]:.1f}・encode {g['encode_us'][0]:.1f}・dispatch {g['dispatches'][0]:.0f}"
            )
        out.append(f"- W2 host_db wall: {d['w2_host_db'][0]:.1f} us")
        out.append(
            f"- F0 commit_wait: {d['f0_commit_wait'][0]:.1f}・F1 commit_wait: {d['f1_commit_wait'][0]:.1f}"
            f"（深さ {d['f1_depth'][0]:.0f}）"
        )
        out.append(
            f"- 比: host_fixed/commit_wait={p['hf']:.2f}・gpu_busy/commit_wait={p['gb']:.2f}"
            f"・最大段 {p['top']} の割合={p['share']:.2f}・転送/wall={p['xfer']:.2f}"
            f"・host_db/W1 wall={p['host_db_ratio']:.2f}"
        )
        out.append(f"- 振り分け: {p['verdict']}")
        flag = "該当" if p["reduce_share"] >= REDUCE_RECHECK else "非該当"
        out.append(
            f"- §13 再検討条件 (a): dw_reduce の割合 {p['reduce_share']:.2f}（>= {REDUCE_RECHECK} で{flag}）"
        )
        out.append(
            f"- 突き合わせ: W0 wall {d['w0_wall'][0]:.0f} us（§8.3 {REF_W0_US[k]:.0f}・§18.2 層 B {REF_LAYER_B_US[k]:.0f}）"
            f"・Σ W2 gpu_busy {p['tot']:.0f} us（§13 推定 {REF_GPU_US[k]:.0f}）"
        )
        out.append("")
    wall_sum = sum(res[k]["w0_wall"][0] for k in KS)
    out.append(f"W0 wall の和 {wall_sum / 1000:.1f} ms（実 step の待ち約 {REF_STEP_US / 1000:.0f} ms と突き合わせ）")
    out.extend(notes)
    return "\n".join(out) + "\n"


def main(argv):
    if len(argv) != 2:
        print("usage: summarize_conv_bwd_wait_split_4921.py <results.jsonl>", file=sys.stderr)
        return 2
    try:
        print(render(summarize(load(argv[1]))), end="")
    except HardFail as e:
        print(f"HARD FAIL: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
