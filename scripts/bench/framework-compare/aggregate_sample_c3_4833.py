#!/usr/bin/env python3
"""C3 学習の `sample` 出力を集計する（イシュー #4833。python3 標準ライブラリのみ）。

- report <sample.txt[.gz]>...: 匿名化済みの全スレッドのコールツリーを読み、busy 標本の構成比・
  メインスレッドの内訳・呼び出し元別の標本数を出す。パーサの自己検査として、コールツリーから
  求めた葉の標本数を `sample` 自身の「Sort by top of stack」表と突き合わせる。
- table <sample_*.txt.gz>...: (リビジョン, device) ごとに主な指標の中央値と min–max を表で出す。
- legacy <sample_top.txt>...: トップ・オブ・スタック表だけのファイル（#4701 の保存形）から
  busy 標本と構成比を出す。
- 待機標本の除外規則は WAIT_EXACT・WAIT_SUBSTR（下記）。手順の正は
  docs/perf/logs/train-c3-breakdown-4701/sample/PROCEDURE.txt
- 表示名の demangle に c++filt（Rust v0 対応版）があれば使う。分類は生の記号名で行うため結果は変わらない。
"""

import gzip
import re
import shutil
import subprocess
import sys

# 待機・スケジューラの記号（葉がこれなら busy 標本から除く）。
# 条件変数・mutex・ulock の待ちと通知、workqueue の待ち受け、yield、rayon の待ち受けとワーク盗み。
WAIT_EXACT = {
    "__psynch_cvwait",
    "__psynch_mutexwait",
    "__psynch_cvsignal",
    "__psynch_cvbroad",
    "__ulock_wait",
    "__ulock_wait2",
    "__semwait_signal",
    "swtch_pri",
    "__workq_kernreturn",
    "start_wqthread",
    "_pthread_wqthread",
}
WAIT_SUBSTR = ("12WorkerThread15wait_until_cold", "15crossbeam_deque", "15crossbeam_epoch")

MEM_EXACT = {"_platform_memmove", "_platform_memcpy", "_platform_memset", "__bzero", "_platform_bzero"}


def is_wait(sym):
    return sym in WAIT_EXACT or any(s in sym for s in WAIT_SUBSTR)


def category(sym, lib):
    """葉の記号を §5 のシンボル群へ分ける（上から最初に当たったもの）。"""
    if "backend_cpu" in sym and "gemm" in sym:
        return "gemm(cpu)"
    if "tensor_core" in sym and "10contiguous" in sym:
        return "contiguous"
    if "im2col" in sym or "col2im" in sym:
        return "im2col/col2im"
    if sym in MEM_EXACT:
        return "memmove/bzero/memset"
    if "backend_cpu" in sym and "elementwise" in sym:
        return "elementwise(cpu)"
    if (
        sym in {"madvise", "_free", "free", "_malloc", "malloc", "mmap", "munmap", "__mmap", "__munmap"}
        or sym.startswith("_xzm")
        or sym.startswith("xzm")
        or re.search(r"malloc|calloc|realloc", sym)
    ):
        return "alloc"
    if re.search(r"6Tensor[a-z]E3get", sym):
        return "Tensor::get"
    if lib == "IOKit":
        return "iokit"
    return "other"


CATS = ["gemm(cpu)", "contiguous", "im2col/col2im", "memmove/bzero/memset", "elementwise(cpu)", "alloc",
        "Tensor::get", "iokit", "other"]


class Node:
    __slots__ = ("sym", "lib", "count", "children", "parent")

    def __init__(self, sym, lib, count, parent):
        self.sym, self.lib, self.count, self.children, self.parent = sym, lib, count, [], parent

    def self_count(self):
        return self.count - sum(c.count for c in self.children)


FRAME_RE = re.compile(r"^(    [+!:| ]*?)(\d+) (.*)$")
TOP_RE = re.compile(r"^\s+(.*?)  \(in (.*?)\)\s+(\d+)$")


def split_frame(text):
    m = re.match(r"^(.*?)  \(in (.*?)\)", text)
    return (m.group(1), m.group(2)) if m else (text.strip(), "")


def open_text(path):
    """保存形は gzip（sample_<tag>.txt.gz）。素のテキストも読める。"""
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def parse_sample(path):
    """戻り値: (threads, top)。threads は [(header, root Node)]、top は [(sym, lib, count)]。"""
    threads, top = [], []
    mode = None
    stack = []
    with open_text(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("Call graph:"):
                mode = "graph"
                continue
            if line.startswith("Sort by top of stack"):
                mode = "top"
                continue
            if line.startswith("Total number in stack") or line.startswith("Binary Images"):
                mode = None
                continue
            if mode == "graph":
                if not line.strip():
                    mode = None
                    continue
                m = FRAME_RE.match(line)
                if not m:
                    continue
                col, count, text = len(m.group(1)), int(m.group(2)), m.group(3)
                if col == 4 and text.startswith("Thread_"):
                    root = Node(text, "", count, None)
                    threads.append((text, root))
                    stack = [(col, root)]
                    continue
                while stack and stack[-1][0] >= col:
                    stack.pop()
                if not stack:
                    raise ValueError(f"{path}: 親のない行: {line[:80]}")
                sym, lib = split_frame(text)
                node = Node(sym, lib, count, stack[-1][1])
                stack[-1][1].children.append(node)
                stack.append((col, node))
            elif mode == "top":
                if not line.strip():
                    mode = None
                    continue
                m = TOP_RE.match(line)
                if m:
                    top.append((m.group(1), m.group(2), int(m.group(3))))
    return threads, top


def walk(node):
    yield node
    for c in node.children:
        yield from walk(c)


def leaf_counts(root):
    """スレッドの葉（トップ・オブ・スタック）ごとの標本数 {(sym, lib): n}。"""
    out = {}
    for n in walk(root):
        if n.parent is None:
            continue
        s = n.self_count()
        if s > 0:
            out[(n.sym, n.lib)] = out.get((n.sym, n.lib), 0) + s
    return out


def is_fandhe(sym):
    return "fandhe_ai" in sym or "c3_train_breakdown" in sym


def fandhe_chain(node, depth=1, skip=()):
    """node から外側へ、fandhe のフレームを depth 個（呼び出し元の帰属に使う）。"""
    out, p = [], node.parent
    while p is not None and p.parent is not None and len(out) < depth:
        if is_fandhe(p.sym) and not any(s in p.sym for s in skip) and (not out or out[-1] != p.sym):
            out.append(p.sym)
        p = p.parent
    return tuple(out) or ("(none)",)


def has_ancestor(node, sub):
    p = node.parent
    while p is not None:
        if sub in p.sym:
            return True
        p = p.parent
    return False


def outermost(root, pred):
    """pred に当たる最も外側のノード（入れ子を二重に数えない）。"""
    res = []

    def rec(n):
        if n.parent is not None and pred(n):
            res.append(n)
            return
        for c in n.children:
            rec(c)

    rec(root)
    return res


_demangle_cache = {}


def demangle_all(syms):
    todo = [s for s in set(syms) if s not in _demangle_cache]
    exe = shutil.which("c++filt")
    if todo and exe:
        out = subprocess.run([exe], input="\n".join(todo) + "\n", capture_output=True, text=True, check=False)
        lines = out.stdout.split("\n")
        if out.returncode == 0 and len(lines) >= len(todo):
            for s, d in zip(todo, lines):
                _demangle_cache[s] = d
    for s in todo:
        _demangle_cache.setdefault(s, s)


def short(sym):
    d = _demangle_cache.get(sym, sym)
    d = re.sub(r"\[[0-9a-f]{16}\]", "", d)
    d = re.sub(r"<([\w:]+(?:<\w+>)?) as [\w:]+>", r"\1", d)
    d = d.replace("fandhe_ai_", "")
    return d[:110]


def pct(a, b):
    return f"{100.0 * a / b:.1f}%" if b else "n/a"


def busy_breakdown(leaves):
    busy = {k: v for k, v in leaves.items() if not is_wait(k[0])}
    total = sum(busy.values())
    cats = {c: 0 for c in CATS}
    for (sym, lib), v in busy.items():
        cats[category(sym, lib)] += v
    return total, cats, busy


def print_busy(total, cats, busy, wait_total):
    print(f"busy 標本（全スレッド・待機を除く）: {total}（除外した待機標本 {wait_total}）")
    for c in CATS:
        print(f"  {c:<22} {cats[c]:>7}  {pct(cats[c], total)}")
    others = sorted(((v, k) for k, v in busy.items() if category(*k) == "other"), reverse=True)[:12]
    demangle_all([k[0] for _, k in others])
    print("  other の上位:")
    for v, (sym, lib) in others:
        print(f"    {v:>6}  {short(sym)}  ({lib})")


def report(path):
    threads, top = parse_sample(path)
    print(f"# {path.split('/')[-1]}")
    # パーサの自己検査: 葉の合計を sample 自身の表（>=5 の行）と突き合わせる。
    allleaf = {}
    for _, root in threads:
        for k, v in leaf_counts(root).items():
            allleaf[k] = allleaf.get(k, 0) + v
    bysym = {}
    for (sym, lib), v in allleaf.items():
        bysym[(sym, lib)] = bysym.get((sym, lib), 0) + v
    mism = [(s, lib, c, bysym.get((s, lib), 0)) for s, lib, c in top if bysym.get((s, lib), 0) != c]
    print(f"自己検査: top-of-stack 表 {len(top)} 行・不一致 {len(mism)} 行")
    for s, lib, c, got in mism[:5]:
        print(f"  mismatch {short(s)} 表={c} 木={got}")
    thread_total = sum(r.count for _, r in threads)
    wait_total = sum(v for k, v in allleaf.items() if is_wait(k[0]))
    print(f"全スレッドの標本: {thread_total}（スレッド {len(threads)}）")
    total, cats, busy = busy_breakdown(allleaf)
    print_busy(total, cats, busy, wait_total)

    main = [r for h, r in threads if "com.apple.main-thread" in h]
    if not main:
        print("メインスレッドなし")
        return
    main = main[0]
    ml = leaf_counts(main)
    mw = sum(v for k, v in ml.items() if is_wait(k[0]))
    print(f"\nメインスレッド: {main.count} 標本（うち待機の葉 {mw}・busy {main.count - mw}）")
    contig = sum(v for k, v in ml.items() if category(*k) == "contiguous")
    contig32 = sum(v for k, v in ml.items() if category(*k) == "contiguous" and "6TensorfE" in k[0])
    print(f"  contiguous（葉）: {contig}（{pct(contig, main.count)}）・うち Tensor<f32> {contig32}（{pct(contig32, main.count)}）")
    mtop = sorted(((v, k) for k, v in ml.items()), reverse=True)[:12]
    demangle_all([k[0] for _, k in mtop])
    print("  葉の上位:")
    for v, (sym, lib) in mtop:
        print(f"    {v:>6}  {pct(v, main.count):>6}  {short(sym)}  ({lib})")

    # contiguous の呼び出し元（最寄りの fandhe フレーム・逆伝播か・gemm_batched 経由か）。
    groups = {}
    for n in walk(main):
        if n.parent is None or category(n.sym, n.lib) != "contiguous":
            continue
        s = n.self_count()
        if s <= 0:
            continue
        phase = "backward" if has_ancestor(n, "13backward_impl") else "forward"
        via = "gemm_batched" if has_ancestor(n, "gemm_batched") else "-"
        caller = fandhe_chain(n, 1, skip=("10contiguous",))
        key = (phase, via, caller)
        groups[key] = groups.get(key, 0) + s
    demangle_all([c for k in groups for c in k[2]])
    print("  contiguous（葉）の呼び出し元: 段階 / gemm_batched 経由 / 最寄りの呼び出し元")
    for (phase, via, caller), v in sorted(groups.items(), key=lambda x: -x[1])[:12]:
        print(f"    {v:>6}  {phase:<8} {via:<12} {short(caller[0])}")

    def incl(label, pred, within=None):
        nodes = outermost(main, pred)
        if within:
            nodes = [n for n in nodes if has_ancestor(n, within)]
        tot = sum(n.count for n in nodes)
        g = {}
        for n in nodes:
            c = fandhe_chain(n, 3)
            g[c] = g.get(c, 0) + n.count
        demangle_all([x for c in g for x in c])
        print(f"  {label}: {tot}（{pct(tot, main.count)}）")
        for c, v in sorted(g.items(), key=lambda x: -x[1])[:8]:
            print(f"    {v:>6}  ← " + " ← ".join(short(x)[:60] for x in c))

    incl("waitUntilCompleted（包含）", lambda n: "waitUntilCompleted" in n.sym)
    incl("materialize_fallible（包含・Var::max 配下）", lambda n: "materialize_fallible" in n.sym, within="3Var3max")
    incl("im2col/col2im（包含）", lambda n: "im2col" in n.sym or "col2im" in n.sym)
    incl("memmove（包含）", lambda n: n.sym == "_platform_memmove")
    print()


def metrics(path):
    """table モード用の指標（割合は %）。report と同じ規則で数える。"""
    threads, _ = parse_sample(path)
    allleaf = {}
    for _, root in threads:
        for k, v in leaf_counts(root).items():
            allleaf[k] = allleaf.get(k, 0) + v
    total, cats, _ = busy_breakdown(allleaf)
    m = {"busy": total}
    for c in CATS:
        m[f"busy:{c}"] = 100.0 * cats[c] / total if total else 0.0
    main = next((r for h, r in threads if "com.apple.main-thread" in h), None)
    if main is None:
        return m
    n = main.count
    m["main"] = n
    ml = leaf_counts(main)
    m["main:wait"] = 100.0 * sum(v for k, v in ml.items() if is_wait(k[0])) / n
    m["main:contiguous"] = 100.0 * sum(v for k, v in ml.items() if category(*k) == "contiguous") / n
    m["main:memmove/bzero/memset"] = 100.0 * sum(
        v for k, v in ml.items() if category(*k) == "memmove/bzero/memset") / n
    g = {"bwd gemm_batched": 0, "bwd other": 0, "fwd gemm_batched": 0, "fwd other": 0}
    for node in walk(main):
        if node.parent is None or category(node.sym, node.lib) != "contiguous":
            continue
        sc = node.self_count()
        if sc > 0:
            ph = "bwd" if has_ancestor(node, "13backward_impl") else "fwd"
            via = "gemm_batched" if has_ancestor(node, "gemm_batched") else "other"
            g[f"{ph} {via}"] += sc
    for k, v in g.items():
        m[f"main:contiguous {k}"] = 100.0 * v / n
    for label, pred in (("waitUntilCompleted", lambda x: "waitUntilCompleted" in x.sym),
                        ("im2col/col2im", lambda x: "im2col" in x.sym or "col2im" in x.sym)):
        m[f"main:{label}(incl)"] = 100.0 * sum(x.count for x in outermost(main, pred)) / n
    mf = [x for x in outermost(main, lambda x: "materialize_fallible" in x.sym) if has_ancestor(x, "3Var3max")]
    m["main:Var::max materialize(incl)"] = 100.0 * sum(x.count for x in mf) / n
    return m


def table(paths):
    """ファイル名の _<回> を除いた組ごとに、指標の中央値と min–max を出す。"""
    groups = {}
    for p in paths:
        key = re.sub(r"_\d+\.txt(\.gz)?$", "", p.split("/")[-1]).replace("sample_", "")
        groups.setdefault(key, []).append(metrics(p))
    keys = []
    for ms in groups.values():
        for m in ms:
            keys += [k for k in m if k not in keys]
    names = list(groups)
    print("| 指標 | " + " | ".join(f"{g}（n={len(groups[g])}）" for g in names) + " |")
    print("| --- |" + " --- |" * len(names))
    for k in keys:
        cells = []
        for g in names:
            vals = sorted(m[k] for m in groups[g] if k in m)
            if not vals:
                cells.append("-")
                continue
            med = vals[len(vals) // 2] if len(vals) % 2 else (vals[len(vals) // 2 - 1] + vals[len(vals) // 2]) / 2
            fmt = (lambda v: f"{v:.0f}") if k in ("busy", "main") else (lambda v: f"{v:.1f}")
            cells.append(f"{fmt(med)}（{fmt(vals[0])}–{fmt(vals[-1])}）")
        print(f"| {k} | " + " | ".join(cells) + " |")


def legacy(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = TOP_RE.match(line.rstrip("\n"))
            if m:
                rows.append((m.group(1), m.group(2), int(m.group(3))))
    leaves = {}
    for s, lib, c in rows:
        leaves[(s, lib)] = leaves.get((s, lib), 0) + c
    wait_total = sum(v for k, v in leaves.items() if is_wait(k[0]))
    print(f"# {path.split('/')[-1]}（トップ・オブ・スタック表のみ・{len(rows)} 行・合計 {sum(leaves.values())}）")
    total, cats, busy = busy_breakdown(leaves)
    print_busy(total, cats, busy, wait_total)
    c32 = sum(v for k, v in busy.items() if category(*k) == "contiguous" and "6TensorfE" in k[0])
    print(f"  contiguous のうち Tensor<f32>: {c32}\n")


def main(argv):
    if len(argv) < 3 or argv[1] not in ("report", "legacy", "table"):
        print(__doc__, file=sys.stderr)
        return 2
    if argv[1] == "table":
        table(argv[2:])
        return 0
    for p in argv[2:]:
        (report if argv[1] == "report" else legacy)(p)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
