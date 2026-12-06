#!/usr/bin/env python3
"""イシュー #4889: conv 逆伝播の縮約段を dW 側・db 側に分けた測定の集計と振り分け（stdlib のみ）。

手順の正本: docs/perf/logs/conv-bwd-reduce-split-4889/RULE.txt。
- 入力: ランナーの results JSONL（k・arm 別に 5 round 分の行）。代表値は 5 round の中央値の中央値と min-max。
- 行数不足・必須キー欠落・バッチ数が 1 でない場合は非 0 終了（fail-closed）。
- 使い方: summarize_conv_bwd_reduce_split_4889.py <results.jsonl>
"""
import json
import statistics
import sys

ROUNDS = 5
KS = (3, 5, 7)
REDUCE_ARMS = ("r_dw", "r_db", "r_both", "r_db_m2", "r_db_m4")
REF_REDUCE_US = (10000.0, 10300.0)  # §8.3 の縮約段


class HardFail(Exception):
    pass


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except ValueError as e:
                    raise HardFail(f"{path}:{n}: JSON 不正: {e}")
    return rows


def pick(rows, k, arm):
    out = [r for r in rows if r.get("k") == k and r.get("arm") == arm]
    if len(out) != ROUNDS:
        raise HardFail(f"k={k} arm={arm}: {len(out)} 行（{ROUNDS} 行必要）")
    return out


def rep(rs, key):
    try:
        v = [float(r[key]) for r in rs]
    except KeyError:
        raise HardFail(f"キー欠落: {key}")
    return statistics.median(v), min(v), max(v)


def summarize(rows):
    res = {}
    for k in KS:
        d = {}
        for arm in REDUCE_ARMS:
            rs = pick(rows, k, arm)
            for r in rs:
                if r.get("batches") != 1 or r.get("dispatches") != 1:
                    raise HardFail(f"k={k} {arm}: バッチ数・dispatch 数が 1 でない: {r}")
            d[arm] = {
                key: rep(rs, key)
                for key in ("gpu_busy_us", "commit_wait_us", "host_fixed_us", "encode_us")
            }
            if arm != "r_both":
                try:
                    d[arm]["m"] = int(rs[0]["m"])
                    d[arm]["threads"] = int(rs[0]["threads"])
                except KeyError as e:
                    raise HardFail(f"キー欠落: {e}")
        d["prep"] = rep(pick(rows, k, "prep"), "im2col_g_transpose_us")
        d["h1"] = rep(pick(rows, k, "h_db_1"), "wall_us")
        hp = pick(rows, k, "h_db_par")
        d["hp"] = rep(hp, "wall_us")
        d["hp_threads"] = int(hp[0]["threads"])
        res[k] = d
    return res


def classify(d):
    """RULE.txt「振り分け」を機械的に適用する。"""
    dw, db = d["r_dw"]["gpu_busy_us"][0], d["r_db"]["gpu_busy_us"][0]
    both = d["r_both"]["gpu_busy_us"][0]
    share = db / (dw + db) if dw + db else 0.0
    if share >= 0.7:
        dom = "db 側が支配"
    elif share <= 0.3:
        dom = "dW 側が支配"
    else:
        dom = "併記"
    additive = abs(both - (dw + db)) / both <= 0.10 if both else False
    m_db, m4 = d["r_db"]["m"], d["r_db_m4"]["m"]
    slope = (db - d["r_db_m4"]["gpu_busy_us"][0]) / (m_db - m4) if m_db != m4 else 0.0
    chain = slope * m_db
    return {
        "share_db": share,
        "dominant": dom,
        "additive": additive,
        "move_single": db + d["prep"][0] - d["h1"][0],
        "move_par": db + d["prep"][0] - d["hp"][0],
        "ns_per_add": slope * 1000.0,
        "chain_us": chain,
        "half_cost_gain": chain / 2,
    }


def render(res):
    def f(t):
        return f"{t[0]:.1f} [{t[1]:.1f}-{t[2]:.1f}]"

    out = ["# #4889 縮約段の dW 側・db 側の分離（Mac mini・5 round の中央値の中央値［min-max］、us）", ""]
    out.append("| k | 項目 | R_DW | R_DB | R_BOTH | R_DB_M2 | R_DB_M4 | im2col_g_transpose | H_DB 単一 | H_DB 並列 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for k in KS:
        d = res[k]
        out.append(
            f"| {k} | gpu_busy | " + " | ".join(f(d[a]["gpu_busy_us"]) for a in REDUCE_ARMS)
            + f" | {f(d['prep'])} | {f(d['h1'])} | {f(d['hp'])} |"
        )
        out.append(
            f"| {k} | commit_wait | " + " | ".join(f(d[a]["commit_wait_us"]) for a in REDUCE_ARMS) + " | | | |"
        )
    out += ["", "## 振り分け（RULE.txt）", ""]
    for k in KS:
        d, c = res[k], classify(res[k])
        out.append(
            f"- k={k}: share_db={c['share_db']:.2f}（{c['dominant']}）・加法性={'あり' if c['additive'] else 'なし'}"
            f"・ホスト移設の見込み 単一={c['move_single']:+.0f} us／並列（{d['hp_threads']} スレッド）={c['move_par']:+.0f} us"
            f"・ns/add={c['ns_per_add']:.2f}・直列鎖由来={c['chain_us']:.0f} us・加算コスト半減の短縮見込み={c['half_cost_gain']:.0f} us"
        )
        out.append(
            f"  - R_DW+R_DB={d['r_dw']['gpu_busy_us'][0] + d['r_db']['gpu_busy_us'][0]:.0f} us"
            f"（§8.3 の縮約段 {REF_REDUCE_US[0]:.0f}〜{REF_REDUCE_US[1]:.0f} us）"
            f"・形: dW m={d['r_dw']['m']} threads={d['r_dw']['threads']}／db m={d['r_db']['m']} threads={d['r_db']['threads']}"
        )
    return "\n".join(out) + "\n"


def main(argv):
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        print(render(summarize(load(argv[1]))), end="")
    except HardFail as e:
        print(f"HARD FAIL: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
