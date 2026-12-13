#!/usr/bin/env python3
"""イシュー #5149: kernel_probe_5149 の Metal System Trace をブロック別に集計する診断専用ツール。

入力: `xctrace export` した metal-gpu-intervals の XML（.xml / .xml.gz。列 start・duration・cmdbuffer-id。
形式は scripts/bench/framework-compare/summarize_gpu_trace_c3_4972.py と同じ）と、
プローブの標準出力（JSON Lines のブロック順序表）。
処理: プローブのプロセス（event-label に "(kernel_probe_5149 (" を含む行）の cb だけを開始順に並べ、
順序表の iters の順に数で切ってブロックにする（cb の総数が iters の和と違えば終了コード 1）。
同じ cb が複数行に割れた（ほかのプロセスに割り込まれた）ときは GPU 時間を足す。
先頭 SKIP 個の cb を捨てた GPU 時間の中央値を k x kind の表にし、dx+dw+db の和と all の比、forward も出す。
標準ライブラリのみ。製品経路には触れない。
使い方: summarize_probe_5149.py <gpu-intervals.xml[.gz]> <probe.jsonl> | --self-test
"""
import gzip
import json
import statistics
import sys
import xml.etree.ElementTree as ET

PROC_TAG = "(kernel_probe_5149 ("
SKIP = 2
MAX_XML_BYTES = 256 * 1024 * 1024
KINDS = ["all", "dx", "dw", "db"]


def read_xml_bytes(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        data = f.read(MAX_XML_BYTES + 1)
    if len(data) > MAX_XML_BYTES:
        raise ValueError("xml too large: " + path)
    return data


def parse_cbs(data):
    """XML バイト列からプローブの cb を {cmdbuffer-id: [start_ns, gpu_ns, 行数]} で返す。"""
    low = data.lower()
    if b"<!doctype" in low or b"<!entity" in low:
        raise ValueError("DOCTYPE/ENTITY is not allowed")
    root = ET.fromstring(data)
    ids = {e.attrib["id"]: e for e in root.iter() if "id" in e.attrib}
    schema = root.find(".//schema")
    if schema is None:
        raise ValueError("no schema")
    mn = [m.text for m in schema.iter("mnemonic")]
    for need in ("start", "duration", "cmdbuffer-id", "event-label"):
        if need not in mn:
            raise ValueError("missing column: " + need)
    cbs = {}
    for r in root.iter("row"):
        cells = [ids[c.attrib["ref"]] if "ref" in c.attrib else c for c in r]
        if len(cells) != len(mn):
            raise ValueError("column count mismatch")
        row = dict(zip(mn, cells))
        try:
            s, d = int(row["start"].text), int(row["duration"].text)
        except (TypeError, ValueError):
            continue
        if PROC_TAG not in (row["event-label"].attrib.get("fmt") or ""):
            continue
        cid = row["cmdbuffer-id"].text
        if cid in cbs:
            cbs[cid][0] = min(cbs[cid][0], s)
            cbs[cid][1] += d
            cbs[cid][2] += 1
        else:
            cbs[cid] = [s, d, 1]
    return cbs


def split_blocks(cbs, order):
    """cb を開始順に並べ、順序表の iters の数ずつ切る。各要素は (GPU 時間 ns, 割れた cb か)。"""
    items = sorted(cbs.values())
    need = sum(o["iters"] for o in order)
    if len(items) != need:
        raise ValueError(f"cb count mismatch: trace={len(items)} order={need}")
    blocks, i = [], 0
    for o in order:
        blocks.append([(d, n > 1) for _, d, n in items[i:i + o["iters"]]])
        i += o["iters"]
    return blocks


def read_order(lines):
    out = []
    for line in lines:
        line = line.strip()
        if line.startswith("{"):
            rec = json.loads(line)
            if "block_index" in rec:
                out.append(rec)
    out.sort(key=lambda r: r["block_index"])
    return out


def med_us(durs):
    d = durs[SKIP:]
    return statistics.median(d) / 1000.0 if d else None


def fmt(v):
    return "-" if v is None else f"{v:9.1f}"


def summarize(data, order_lines):
    """表を文字列で返す。順序表とブロック数が違えば ValueError。"""
    order = read_order(order_lines)
    blocks = split_blocks(parse_cbs(data), order)
    res, notes = {}, []
    for o, blk in zip(order, blocks):
        res[(o["k"], o["kind"])] = med_us([d for d, _ in blk])
        n = sum(1 for _, split in blk if split)
        if n:
            notes.append(f"block {o['block_index']} (k={o['k']} {o['kind']}): 割れた cb {n} 個")
    lines = ["GPU 時間の中央値（us, cb あたり。先頭 %d 個を除く）" % SKIP,
             "k  " + "".join(f"{c:>10}" for c in KINDS + ["dx+dw+db", "sum/all", "fwd"])]
    for k in sorted({k for k, kind in res if kind in KINDS}):
        vals = [res.get((k, c)) for c in KINDS]
        part = [v for v in vals[1:]]
        s = sum(part) if all(v is not None for v in part) else None
        ratio = s / vals[0] if s is not None and vals[0] else None
        row = f"{k:<3}" + "".join(fmt(v).rjust(10) for v in vals)
        row += fmt(s).rjust(10) + (f"{ratio:10.2f}" if ratio is not None else "-".rjust(10))
        row += fmt(res.get((k, "fwd"))).rjust(10)
        lines.append(row)
    if notes:
        lines.append("注意: ほかのプロセスに割り込まれて割れた cb がある（GPU 時間は足し合わせた）")
        lines += ["  " + n for n in notes]
    return "\n".join(lines)


def synth_xml(blocks_ns, foreign=0, split_first=False):
    """自己テスト用の合成 XML。ほかのプロセスの行を foreign 個混ぜ、split_first なら最初の cb を 2 行に割る。"""
    cols = "".join(f"<col><mnemonic>{m}</mnemonic></col>" for m in ("start", "duration", "cmdbuffer-id", "event-label"))
    lab = '<formatted-label fmt="dispatch_sync   (kernel_probe_5149 (1)) 0x1">x</formatted-label>'
    other = '<formatted-label fmt="x   (WindowServer (2)) 0x2">y</formatted-label>'
    rows, t, n = [], 1_000_000, 0
    for durs in blocks_ns:
        for d in durs:
            if split_first and n == 0:
                h = d // 2
                rows.append(f"<row><start>{t}</start><duration>{h}</duration><cmdbuffer-id>{n}</cmdbuffer-id>{lab}</row>")
                rows.append(f"<row><start>{t + h + 500}</start><duration>{d - h}</duration><cmdbuffer-id>{n}</cmdbuffer-id>{lab}</row>")
            else:
                rows.append(f"<row><start>{t}</start><duration>{d}</duration><cmdbuffer-id>{n}</cmdbuffer-id>{lab}</row>")
            if foreign > 0:
                rows.append(f"<row><start>{t + 10}</start><duration>5</duration><cmdbuffer-id>f{n}</cmdbuffer-id>{other}</row>")
                foreign -= 1
            t += d + 1_000_000
            n += 1
        t += 100_000_000
    return f'<?xml version="1.0"?><trace-query-result><node><schema name="s">{cols}</schema>{"".join(rows)}</node></trace-query-result>'.encode()


def self_test():
    order = [
        {"block_index": 0, "k": 0, "kind": "setup", "iters": 3},
        {"block_index": 1, "k": 3, "kind": "warmup", "iters": 5},
        {"block_index": 2, "k": 3, "kind": "all", "iters": 5},
        {"block_index": 3, "k": 3, "kind": "dx", "iters": 5},
        {"block_index": 4, "k": 3, "kind": "dw", "iters": 5},
        {"block_index": 5, "k": 3, "kind": "db", "iters": 5},
        {"block_index": 6, "k": 3, "kind": "fwd", "iters": 5},
    ]
    lines = [json.dumps(o) for o in order]
    blocks = [[10_000] * 3, [900_000] * 5,
              [900_000, 900_000, 500_000, 500_000, 500_000],  # 先頭 2 個は捨てる
              [300_000, 300_000, 200_000, 200_000, 200_000],
              [400_000, 400_000, 250_000, 250_000, 250_000],
              [60_000, 60_000, 50_000, 50_000, 50_000],
              [700_000, 700_000, 600_000, 600_000, 600_000]]
    want = ["3", "500.0", "200.0", "250.0", "50.0", "500.0", "1.00", "600.0"]
    for data in (synth_xml(blocks), synth_xml(blocks, foreign=7, split_first=True)):
        out = summarize(data, lines)
        print(out)
        cols = out.splitlines()[2].split()
        assert cols == want, cols
    # 割れた cb の GPU 時間は足し合わせる
    one = parse_cbs(synth_xml([[1000]], split_first=True))
    assert list(one.values()) == [[1_000_000, 1000, 2]], one
    # cb の総数の不一致は ValueError
    try:
        summarize(synth_xml(blocks[:-1]), lines)
    except ValueError as e:
        assert "cb count mismatch" in str(e)
    else:
        raise AssertionError("mismatch not detected")
    # DOCTYPE 拒否
    try:
        parse_cbs(b'<!DOCTYPE a [<!ENTITY x "y">]><a/>')
    except ValueError:
        pass
    else:
        raise AssertionError("DOCTYPE accepted")
    print("self-test ok")


def main(argv):
    if argv[1:] == ["--self-test"]:
        self_test()
        return 0
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    with open(argv[2]) as f:
        lines = f.readlines()
    try:
        print(summarize(read_xml_bytes(argv[1]), lines))
    except ValueError as e:
        print("error: " + str(e), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
