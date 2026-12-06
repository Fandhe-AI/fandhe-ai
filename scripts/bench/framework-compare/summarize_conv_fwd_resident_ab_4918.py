#!/usr/bin/env python3
"""イシュー #4918: conv 順伝播の常駐経路 A/B（C0・A・B）の集計と判定（stdlib のみ・CI 非接続）。

規則の正本: docs/perf/logs/conv-fwd-resident-ab-4918/RULE.txt。
- 入力: ランナーの results JSONL（k ごとに round 順で header 行 1 + row 行 180）。
- 代表値は 5 round の round 中央値の中央値。min-max は round 中央値の範囲。
- 判定: ADOPT / RETURN_TO_OWNER / KEEP / INVALID。INVALID は終了コード 1。
- 使い方: summarize_conv_fwd_resident_ab_4918.py <results.jsonl> --env-info F --rule F --skipped F（3 つとも必須。欠けたら INVALID）
"""
import hashlib
import json
import math
import statistics
import sys

ROUNDS = 5
MEASURE = 60
KS = (3, 5, 7)
ARMS = ("C0", "A", "B")


class Invalid(Exception):
    pass


def parse(path):
    """k -> round 順の [(header, rows)]。形が崩れていれば Invalid。"""
    blocks = {k: [] for k in KS}
    cur = None
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError as e:
                raise Invalid(f"{path}:{n}: JSON 不正: {e}")
            if not isinstance(r, dict) or r.get("k") not in KS:
                raise Invalid(f"{path}:{n}: k が不正")
            t = r.get("type")
            if t == "header":
                cur = (r, [])
                blocks[r["k"]].append(cur)
            elif t == "row":
                if cur is None or cur[0]["k"] != r["k"]:
                    raise Invalid(f"{path}:{n}: header の前に row がある")
                cur[1].append(r)
            else:
                raise Invalid(f"{path}:{n}: type が不正")
    return blocks


def check_rows(k, rnd, header, rows):
    want_rev = 1 if rnd % 2 == 0 else 0
    if header.get("round_reverse") != want_rev:
        raise Invalid(f"k={k} round{rnd}: round_reverse が期待 {want_rev} と違う")
    if header.get("resident_some") is not True or header.get("bias_batch_some") is not True:
        raise Invalid(f"k={k} round{rnd}: 経路の証拠がない")
    if len(rows) != len(ARMS) * MEASURE:
        raise Invalid(f"k={k} round{rnd}: {len(rows)} 行（{len(ARMS) * MEASURE} 行必要）")
    out = {}
    for arm in ARMS:
        rs = [r for r in rows if r.get("arm") == arm]
        if sorted(r.get("iter", -1) for r in rs) != list(range(MEASURE)):
            raise Invalid(f"k={k} round{rnd} arm={arm}: iter がそろわない")
        for r in rs:
            if r.get("finite") is not True:
                raise Invalid(f"k={k} round{rnd} arm={arm}: 非有限の出力")
            if r.get("round_reverse") != want_rev or not isinstance(r.get("bit_equal"), bool):
                raise Invalid(f"k={k} round{rnd} arm={arm}: 行の値が不正")
            us = r.get("wall_us")
            if isinstance(us, bool) or not isinstance(us, (int, float)) or not math.isfinite(us) or not us > 0:
                raise Invalid(f"k={k} round{rnd} arm={arm}: wall_us が不正")
        out[arm] = (statistics.median(r["wall_us"] for r in rs), all(r["bit_equal"] for r in rs))
    return out


def summarize(blocks):
    res = {}
    for k in KS:
        if len(blocks[k]) != ROUNDS:
            raise Invalid(f"k={k}: {len(blocks[k])} round（{ROUNDS} 必要）")
        per = [check_rows(k, i + 1, h, rs) for i, (h, rs) in enumerate(blocks[k])]
        res[k] = {}
        for arm in ARMS:
            meds = [p[arm][0] for p in per]
            res[k][arm] = {
                "med": statistics.median(meds),
                "min": min(meds),
                "max": max(meds),
                "bit": all(p[arm][1] for p in per),
            }
    return res


def decide(res):
    def faster(arm):
        return all(res[k][arm]["med"] < res[k]["C0"]["med"] for k in KS)

    def bit(arm):
        return all(res[k][arm]["bit"] for k in KS)

    if faster("A") and bit("A"):
        return "ADOPT"
    if faster("B") and bit("B"):
        return "RETURN_TO_OWNER"
    return "KEEP"


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def check_meta(env_info, rule, skipped):
    if env_info is None or rule is None or skipped is None:
        raise Invalid("--env-info・--rule・--skipped は必須（機体同定・規則ハッシュ・ゲート通過を検証できない）")
    with open(skipped, encoding="utf-8") as f:
        if f.read().strip():
            raise Invalid("skipped ログが空でない（ゲート不通過・失敗あり）")
    kv = {}
    with open(env_info, encoding="utf-8") as f:
        for line in f:
            if "=" in line:
                a, b = line.rstrip("\n").split("=", 1)
                kv[a] = b
    if kv.get("rule_sha256") != sha256_of(rule):
        raise Invalid("env_info の rule_sha256 が RULE.txt と一致しない")
    if kv.get("cpu_brand") != "Apple M4":
        raise Invalid("cpu_brand が Apple M4 でない")


def render(res, verdict):
    lines = [
        "| k | 腕 | 中央値の中央値 (us) | min-max (us) | 比 (/C0) | bit 一致 |",
        "|---|----|------------------:|--------------|--------:|---------|",
    ]
    for k in KS:
        base = res[k]["C0"]["med"]
        for arm in ARMS:
            r = res[k][arm]
            lines.append(
                f"| {k} | {arm} | {r['med']:.1f} | {r['min']:.1f}-{r['max']:.1f} | "
                f"{r['med'] / base:.3f} | {'全反復' if r['bit'] else '不一致あり'} |"
            )
    lines.append("")
    lines.append(f"判定: {verdict}")
    return "\n".join(lines)


def main(argv):
    args = argv[1:]
    if not args:
        print(__doc__, file=sys.stderr)
        return 2
    path, opts = args[0], {}
    it = iter(args[1:])
    for a in it:
        if a in ("--env-info", "--rule", "--skipped"):
            opts[a[2:].replace("-", "_")] = next(it, None)
        else:
            print(f"不明な引数: {a}", file=sys.stderr)
            return 2
    try:
        check_meta(opts.get("env_info"), opts.get("rule"), opts.get("skipped"))
        res = summarize(parse(path))
    except (Invalid, OSError) as e:
        print(f"判定: INVALID（{e}）")
        return 1
    print(render(res, decide(res)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
