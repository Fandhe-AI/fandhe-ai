"""C3 (ByteCNN) の MLX 計測。モデル・学習ループは fandhe-edge-trainer kinds/c3.py の写し（合成データ）。
使い方: c3_bench.py --device cpu|gpu --mode step|epochs|step_compile [--steps 60 --warmup 10 --seq-len 135]
1 プロセス 1 計測。JSON を 1 行出力する。"""
import argparse, json, math, statistics, time
from functools import partial
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

N_TOKENS = 257
NEG = -1e9
BATCH = 64
CLASSES = 9


class ByteCNN(nn.Module):
    def __init__(self, n_classes, emb, filters, widths, dropout):
        super().__init__()
        self.embed = nn.Embedding(N_TOKENS, emb)
        self.convs = [nn.Conv1d(emb, filters, k, padding=k // 2) for k in widths]
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(filters * len(widths), n_classes)

    def __call__(self, x, mask):
        h = self.embed(x)
        neg = (1.0 - mask)[..., None] * NEG
        pooled = [mx.max(nn.relu(c(h)) + neg, axis=1) for c in self.convs]
        return self.out(self.drop(mx.concatenate(pooled, axis=-1)))


def zero_pad_row(model):
    w = np.array(model.embed.weight, dtype=np.float32)
    w[0, :] = 0.0
    model.embed.weight = mx.array(w)


def gen_ids(rng, n, t):
    """長さは [t//4, t] の一様（両端含む）、id は 1..256、詰め物は 0（example の make_batch と同じ分布）。"""
    lens = t // 4 + rng.integers(0, t - t // 4 + 1, size=n)
    ids = rng.integers(1, 257, size=(n, t), dtype=np.int32)
    ids[np.arange(t)[None, :] >= lens[:, None]] = 0
    labels = rng.integers(0, CLASSES, size=n).astype(np.int32)
    return ids, labels


def build(compile_step):
    model = ByteCNN(CLASSES, 64, 128, (3, 5, 7), 0.3)
    mx.eval(model.parameters())
    zero_pad_row(model)
    opt = optim.AdamW(learning_rate=1e-3, weight_decay=1e-4)

    def loss_fn(mdl, x, m, y):
        return nn.losses.cross_entropy(mdl(x, m), y, reduction="mean")

    vg = nn.value_and_grad(model, loss_fn)
    model.train()
    if not compile_step:
        def step(x, m, y):
            loss, grads = vg(model, x, m, y)
            opt.update(model, grads)
            return loss
    else:
        opt.init(model.trainable_parameters())
        state = [model.state, opt.state, mx.random.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def step(x, m, y):
            loss, grads = vg(model, x, m, y)
            opt.update(model, grads)
            return loss
    return model, opt, step


def one_step(model, opt, step, ids, labels):
    m = (ids > 0).astype(np.float32)
    loss = step(mx.array(ids), mx.array(m), mx.array(labels))
    zero_pad_row(model)
    mx.eval(model.parameters(), opt.state, loss)
    return float(loss.item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", required=True, choices=["cpu", "gpu"])
    ap.add_argument("--mode", required=True, choices=["step", "epochs", "step_compile"])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--seq-len", type=int, default=135)
    ap.add_argument("--n-examples", type=int, default=885)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    mx.set_default_device(mx.cpu if a.device == "cpu" else mx.gpu)
    mx.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    t_proc0 = time.perf_counter()
    model, opt, step = build(a.mode == "step_compile")
    out = {"device": a.device, "mode": a.mode, "seq_len": a.seq_len, "mlx": mx.__version__ if hasattr(mx, "__version__") else None}
    if a.mode in ("step", "step_compile"):
        times, losses = [], []
        for s in range(a.warmup + a.steps):
            t0 = time.perf_counter()  # バッチ生成・転送・step・pad ゼロ化・eval・loss 読み出しを含む
            ids, labels = gen_ids(rng, BATCH, a.seq_len)
            l = one_step(model, opt, step, ids, labels)
            dt = (time.perf_counter() - t0) * 1e6
            losses.append(l)
            if s >= a.warmup:
                times.append(dt)
        q = statistics.quantiles(times, n=4, method="inclusive")
        out.update(step_us_median=statistics.median(times), step_us_q1=q[0], step_us_q3=q[2],
                   step_us_min=min(times), step_us_max=max(times), n=len(times),
                   loss_first=losses[0], loss_last=losses[-1], all_finite=all(math.isfinite(x) for x in losses))
    else:
        ids_all, labels_all = gen_ids(rng, a.n_examples, a.seq_len)
        t0 = time.perf_counter()
        nsteps, losses, sizes = 0, [], set()
        for _ in range(a.epochs):
            order = rng.permutation(a.n_examples)
            for st in range(0, a.n_examples, BATCH):
                idx = order[st:st + BATCH]
                sizes.add(len(idx))
                losses.append(one_step(model, opt, step, ids_all[idx], labels_all[idx]))
                nsteps += 1
        total = time.perf_counter() - t0
        out.update(train_loop_s=total, total_incl_init_s=time.perf_counter() - t_proc0, steps=nsteps,
                   batch_sizes=sorted(sizes), loss_first=losses[0], loss_last=losses[-1],
                   all_finite=all(math.isfinite(x) for x in losses))
    print(json.dumps(out))


main()
