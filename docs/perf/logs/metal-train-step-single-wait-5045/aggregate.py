"""表 F（docs/metal-train-step-single-wait-design.md §2.1）の値を生ログから再計算する。
使い方: このディレクトリで `python3 aggregate.py`。5 round の中央値と min-max を出す。"""
import json, glob, statistics as st, collections

def q(x):
    return x['median'] if isinstance(x, dict) else x

SOURCES = [
    ('stage2-main', 'stage2-main/s2_r?.jsonl'),
    ('stage2-strict-b（a: 周期）', 'stage2-strict-b/r?.a.jsonl'),
    ('stage2-db-variants', 'stage2-db-variants/s2c_r?.jsonl'),
]
for name, pat in SOURCES:
    rows = collections.defaultdict(list)
    for f in sorted(glob.glob(pat)):
        for line in open(f):
            if not line.startswith('{'):
                continue
            d = json.loads(line)
            if d.get('proto') == 'c3_stage2' and 'period_ms' in d:
                rows[(d['mode'], d['mask'])].append((q(d['period_ms']), q(d['gpu_busy_ms'])))
    print('==', name)
    for (mode, mask), v in rows.items():
        p = [x[0] for x in v]
        g = [x[1] for x in v]
        print(f'{mode:28s} {mask:5s} n={len(v)} period {st.median(p):.2f} [{min(p):.2f}-{max(p):.2f}] gpu_busy {st.median(g):.2f}')

print('== mlx-yardstick（step_us_median の 5 run 中央値・ms）')
for f in ['a_gpu_step', 'a_gpu_step_compile']:
    v = [json.loads(l)['step_us_median'] for l in open(f'mlx-yardstick/{f}.jsonl') if l.startswith('{')]
    print(f'{f:22s} {st.median(v) / 1000:.3f}')
