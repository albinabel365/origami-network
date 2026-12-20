"""Main run, part 1: every model family x 20 seeds, final metrics only.

python sweep.py      -> results/sweep.json
"""
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from origami_nn.data import fan_points, wine_pca3, Standardizer  # noqa: E402
from origami_nn.mlp import MLP  # noqa: E402

STEPS, LR = 4000, 0.01
SEEDS = list(range(100, 120))
FAMILIES = {
    "linear": dict(widths=[3, 3, 3, 3], act="linear", seeds=SEEDS[:5], data="fan"),
    "narrow": dict(widths=[3, 3, 3, 3], act="relu", seeds=SEEDS, data="fan"),
    "wide": dict(widths=[16, 16, 3], act="relu", seeds=SEEDS, data="fan"),
    "deep": dict(widths=[3] * 8, act="relu", seeds=SEEDS, data="fan"),
    "wine_narrow": dict(widths=[3, 3, 3, 3], act="relu", seeds=SEEDS, data="wine"),
    "wine_linear": dict(widths=[3, 3, 3, 3], act="linear", seeds=SEEDS[:5], data="wine"),
}


def load(name):
    if name == "fan":
        Xtr, ytr, _, _ = fan_points(1500, seed=11)
        Xte, yte, _, _ = fan_points(1500, seed=12)
        sd = Standardizer(Xtr)
        return sd(Xtr), ytr, sd(Xte), yte
    Xtr, ytr, Xte, yte, _ = wine_pca3(seed=0)
    sd = Standardizer(Xtr)
    return sd(Xtr), ytr, sd(Xte), yte


def job(args):
    fam, seed = args
    cfg = FAMILIES[fam]
    Xtr, ytr, Xte, yte = load(cfg["data"])
    m = MLP([3] + cfg["widths"] + [3], act=cfg["act"], seed=seed)
    for _ in range(STEPS):
        m.adam_step(Xtr, ytr, lr=LR)
    return dict(family=fam, seed=seed,
                train_acc=float((m.predict(Xtr) == ytr).mean()),
                test_acc=float((m.predict(Xte) == yte).mean()),
                dead=m.dead_units(Xtr) if cfg["act"] == "relu" else [],
                params=m.get_flat().tolist())


if __name__ == "__main__":
    t = time.time()
    jobs = [(f, s) for f, c in FAMILIES.items() for s in c["seeds"]]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(job, jobs)):
            res.append(r)
            print(f"[{i + 1}/{len(jobs)}] {r['family']:12s} seed {r['seed']} "
                  f"test {r['test_acc']:.3f} dead {r['dead']}  ({time.time() - t:.0f}s)", flush=True)
    os.makedirs(os.path.join(os.path.dirname(__file__), "results"), exist_ok=True)
    with open(os.path.join(os.path.dirname(__file__), "results", "sweep.json"), "w") as f:
        json.dump(res, f)
    print("done", time.time() - t)
