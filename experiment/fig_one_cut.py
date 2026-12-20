"""Figure 04: what a network with no bend can and can't do to the fan.

python fig_one_cut.py -> ../diagrams/04_one_cut_fails.png   (also called from main.py)

Three panels on the same flat view of the paper (pleats pressed out):
  1. the true colours;
  2. the network's three flat cuts drawn over the true colours, each slice
     labelled with the answer the network gives everywhere inside it;
  3. right or wrong: true colour where the slice's answer matches, grey where not.
Nothing is moved in any panel: the paper stays where it is and is only cut.
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from origami_nn import render as R  # noqa: E402
from origami_nn.data import fan_points, fan_sheet_grid, Standardizer  # noqa: E402
from origami_nn.mlp import MLP  # noqa: E402

plt = R.plt
OUT = os.path.join(HERE, "..", "diagrams")
WRONG = "#D9D2C3"


def make(steps=4000, lr=0.01):
    Xtr0, ytr, _, _ = fan_points(1500, seed=11)
    Xte0, yte, _, _ = fan_points(1500, seed=12)
    sd = Standardizer(Xtr0)
    Xtr, Xte = sd(Xtr0), sd(Xte0)
    Xs0, ys, Ps, RT = fan_sheet_grid()
    Xsheet = sd(Xs0)

    lin = MLP([3, 3, 3, 3, 3, 3], act="linear", seed=100)
    for _ in range(steps):
        lin.adam_step(Xtr, ytr, lr)
    pl = lin.predict(Xsheet)
    test_acc = (lin.predict(Xte) == yte).mean()
    sheet_acc = (pl == ys).mean()

    th = np.deg2rad(-90 + (Ps + RT[:, 1]) * 30)
    x, y = RT[:, 0] * np.cos(th), RT[:, 0] * np.sin(th)
    from matplotlib.colors import to_rgba_array
    cols = to_rgba_array(R.CLS)

    fig, axs = plt.subplots(1, 3, figsize=(13, 4.9))
    titles = ["1. The true colours",
              "2. The network's three flat cuts",
              f"3. Right (colour) or wrong (grey): {test_acc:.0%}"]
    bg = to_rgba_array([R.BG])
    faded = 0.38 * cols[ys] + 0.62 * bg      # pale true colours, so the cuts stand out
    paint = [cols[ys], faded, np.where((pl == ys)[:, None], cols[ys], to_rgba_array([WRONG]))]
    for i, ax in enumerate(axs):
        c = paint[i]
        ax.scatter(x, y, c=c, s=3, linewidths=0, alpha=1.0)
        R.crease_lines(ax)
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_xlim(-0.12, 1.12); ax.set_ylim(-1.08, 1.08)
        ax.set_title(titles[i], fontsize=11.5, color=R.INK, fontweight="bold")

    # the cuts: borders between the network's three answers, drawn on panels 2 and 3
    import matplotlib.tri as mtri
    tri = mtri.Triangulation(x, y)
    cx, cy = x[tri.triangles].mean(1), y[tri.triangles].mean(1)
    tri.set_mask(np.hypot(cx, cy) < 0.26)  # no triangles across the pivot hole
    for ax in axs[1:]:
        for k in range(3):
            ax.tricontour(tri, (pl == k).astype(float), levels=[0.5], colors=R.INK, linewidths=2.4)
    # label each slice with the network's answer, at the slice's centre on the paper
    for k in range(3):
        m = pl == k
        if m.any():
            j = np.argmin((x - x[m].mean()) ** 2 + (y - y[m].mean()) ** 2 + 1e9 * (~m))
            axs[1].text(x[j], y[j], f"says\n{'ABC'[k]}", ha="center", va="center", fontsize=10,
                        fontweight="bold", color="white",
                        bbox=dict(boxstyle="round,pad=0.25", fc=R.CLS[k], ec="none"))
    fig.suptitle("Without a bend, four layers can only cut the fan where it lies",
                 fontsize=13.5, fontweight="bold")
    fig.text(0.5, 0.035,
             "Seen from above, pleats pressed flat; dashed lines are the pleat creases. Nothing moves: "
             "each slice gets one answer,\nso it is right only on the panels it happens to share a colour "
             f"with ({sheet_acc:.0%} of the paper, {test_acc:.0%} of test points; guessing gives 33%).",
             ha="center", color=R.MUTED, fontsize=10)
    fig.subplots_adjust(0.01, 0.13, 0.99, 0.86, wspace=0.04)
    path = os.path.join(OUT, "04_one_cut_fails.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return dict(test_acc=float(test_acc), sheet_acc=float(sheet_acc),
                slice_share=[float((pl == k).mean()) for k in range(3)])


if __name__ == "__main__":
    print(make())
