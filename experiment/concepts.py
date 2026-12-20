"""Concept diagrams (no training): what a ReLU does to space, drawn in 2D.

python concepts.py -> ../diagrams/c*.png
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from origami_nn import render as R  # noqa: E402

plt = R.plt
OUT = os.path.join(HERE, "..", "diagrams")
LEFT, RIGHT = R.CLS[1], R.CLS[0]


def grid_lines(lo=-1, hi=1, k=9, m=200):
    s = np.linspace(lo, hi, m)
    g = np.linspace(lo, hi, k)
    return [np.stack([s, np.full(m, v)], 1) for v in g] + [np.stack([np.full(m, v), s], 1) for v in g]


def sheet(n=1600, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-1, 1, (n, 2))


def panel(ax, P, col, lines, title, sub=None, lim=(-1.25, 1.25)):
    for L in lines:
        ax.plot(L[:, 0], L[:, 1], color=R.MUTED, lw=0.6, alpha=0.5)
    ax.scatter(P[:, 0], P[:, 1], c=col, s=6, linewidths=0, alpha=0.8)
    ax.axhline(0, color=R.GRID, lw=1, zorder=0); ax.axvline(0, color=R.GRID, lw=1, zorder=0)
    ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=12)
    if sub:
        import textwrap
        ax.text(0.5, -0.04, textwrap.fill(sub, 34), transform=ax.transAxes, ha="center", va="top",
                fontsize=9.5, color=R.MUTED)


# ---------------------------------------------------------------- C1: ReLU folds
P = sheet()
col = np.where(P[:, 0] < 0, LEFT, RIGHT)
GL = grid_lines()
relu = lambda A: np.maximum(A, 0)
fig, axs = plt.subplots(1, 4, figsize=(15, 4.4))
panel(axs[0], P, col, GL, "1. A flat sheet", "Amber on the left, blue on the right. Grey lines are straight.")
f2 = lambda A: np.stack([relu(A[:, 0]), A[:, 1]], 1)
panel(axs[1], f2(P), col, [f2(L) for L in GL], "2. ReLU on one direction",
      "Everything left of the wall is pressed flat against it. Half the sheet becomes a line.")
f3 = relu
panel(axs[2], f3(P), col, [f3(L) for L in GL], "3. ReLU on both directions",
      "Pressed into a corner: three quarters of the sheet now lie on the two walls.")
f4 = lambda A: np.stack([relu(A[:, 0]) + relu(-A[:, 0]), A[:, 1]], 1)
panel(axs[3], f4(P), col, [f4(L) for L in GL], "4. Two ReLUs, then add them",
      "relu(x) + relu(−x) = |x|. The left half lands exactly on top of the right: a real fold.")
fig.suptitle("What one bend does to space: ReLU presses, and two ReLUs fold",
             fontsize=14, fontweight="bold")
fig.subplots_adjust(0.01, 0.17, 0.99, 0.84, wspace=0.08)
fig.savefig(os.path.join(OUT, "06_relu_folds.png"), dpi=160)
plt.close(fig)

# ------------------------------------------------- C2: no bend, no bending
A1 = np.array([[1.2, 0.5], [-0.4, 0.9]])
A2 = np.array([[0.8, -0.6], [0.7, 0.9]])
b1 = np.array([0.15, -0.1])
lin = lambda X: (X @ A1 + b1) @ A2
bent = lambda X: relu(X @ A1 + b1) @ A2
P2 = sheet(1200, 1)
col2 = np.where(P2[:, 1] < 0, LEFT, RIGHT)
fig, axs = plt.subplots(1, 3, figsize=(12, 4.6))
panel(axs[0], P2, col2, GL, "The sheet", lim=(-1.6, 1.6))
panel(axs[1], lin(P2), col2, [lin(L) for L in GL], "Layer, layer (no bend)",
      "Two matrices are one matrix: lines stay straight and parallel.", lim=(-2.2, 2.2))
panel(axs[2], bent(P2), col2, [bent(L) for L in GL], "Layer, ReLU, layer",
      "The lines snap at the crease. This is the only place bending comes from.", lim=(-2.2, 2.2))
fig.suptitle("Stack a hundred layers with no bend, and you still have one straight cut",
             fontsize=14, fontweight="bold")
fig.subplots_adjust(0.01, 0.16, 0.99, 0.84, wspace=0.08)
fig.savefig(os.path.join(OUT, "05_no_bend_no_bending.png"), dpi=160)
plt.close(fig)

# --------------------------------------------- C3: the folding trick on a strip
fig, axs = plt.subplots(3, 1, figsize=(10, 5.6), gridspec_kw=dict(height_ratios=[1, 1.4, 1]))
seq = [0, 1, 2, 0, 1, 2]
for ax in axs:
    ax.set_xlim(-0.5, 6.5); ax.axis("off")
ax = axs[0]
for i, k in enumerate(seq):
    ax.add_patch(plt.Rectangle((i, 0), 0.96, 0.6, color=R.CLS[k]))
    ax.text(i + 0.48, 0.3, "ABC"[k], ha="center", va="center", color="white", fontsize=14, fontweight="bold")
ax.set_ylim(-0.3, 1.0)
ax.text(-0.45, 0.85, "1. A strip painted A B C A B C. No single cut can put both A's on one side alone.",
        fontsize=11, color=R.INK)
ax = axs[1]
for i, k in enumerate(seq[:3]):
    ax.add_patch(plt.Rectangle((i + 1.5, 0), 0.96, 0.45, color=R.CLS[k]))
for i, k in enumerate(seq[3:]):
    ax.add_patch(plt.Rectangle((i + 1.5, 0.55), 0.96, 0.45, color=R.CLS[k], alpha=0.85))
    ax.text(i + 1.98, 0.775, "ABC"[k] + " on " + "ABC"[k], ha="center", va="center",
            color="white", fontsize=11, fontweight="bold")
ax.annotate("", xy=(4.6, 0.95), xytext=(4.6, 0.05),
            arrowprops=dict(arrowstyle="->", color=R.INK, lw=1.5, connectionstyle="arc3,rad=-0.8"))
ax.text(5.1, 0.45, "fold the second half\nover the first", fontsize=10, color=R.MUTED, va="center")
ax.set_ylim(-0.25, 1.35)
ax.text(-0.45, 1.2, "2. One fold in the right place stacks each colour on its twin.", fontsize=11, color=R.INK)
ax = axs[2]
for i, k in enumerate(seq[:3]):
    ax.add_patch(plt.Rectangle((i + 1.5, 0), 0.96, 0.6, color=R.CLS[k]))
for x in (2.48, 3.48):
    ax.plot([x, x], [-0.2, 0.8], color=R.INK, lw=2.2, ls="--")
ax.text(4.8, 0.3, "two straight cuts\nnow finish the job", fontsize=10, color=R.MUTED, va="center")
ax.set_ylim(-0.3, 1.1)
ax.text(-0.45, 0.9, "3. Now flat cuts are enough.", fontsize=11, color=R.INK)
fig.suptitle("The whole trick in one dimension: fold first, then cut", fontsize=14, fontweight="bold")
fig.subplots_adjust(0.02, 0.02, 0.98, 0.9, hspace=0.25)
fig.savefig(os.path.join(OUT, "07_fold_then_cut.png"), dpi=160)
plt.close(fig)

# ------------------------------------------------------- C4: the workshop line
fig, ax = plt.subplots(figsize=(14, 2.6))
ax.axis("off"); ax.set_xlim(0, 14); ax.set_ylim(0, 2.6)
boxes = [("Open fan\n(3 numbers\nper point)", R.GRID), ("Fold 1\nmix + ReLU", "#DCE5F2"),
         ("Fold 2\nmix + ReLU", "#DCE5F2"), ("Fold 3\nmix + ReLU", "#DCE5F2"),
         ("Fold 4\nmix + ReLU", "#DCE5F2"), ("One flat cut\n(softmax)", "#F2E4C6"), ("Colour\nA, B or C", R.GRID)]
for i, (t, c) in enumerate(boxes):
    x = 0.2 + i * 1.98
    ax.add_patch(R.matplotlib.patches.FancyBboxPatch((x, 0.6), 1.6, 1.4, boxstyle="round,pad=0.05",
                                                     fc=c, ec=R.INK, lw=1.2))
    ax.text(x + 0.8, 1.3, t, ha="center", va="center", fontsize=10.5, color=R.INK)
    if i < len(boxes) - 1:
        ax.annotate("", xy=(x + 1.95, 1.3), xytext=(x + 1.68, 1.3),
                    arrowprops=dict(arrowstyle="->", color=R.INK, lw=1.4))
ax.text(7, 0.2, "Each fold: three weighted sums (a rotate-and-stretch of space), then ReLU presses whatever is negative flat.",
        ha="center", fontsize=10, color=R.MUTED)
fig.savefig(os.path.join(OUT, "08_workshop_line.png"), dpi=160, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------- C5: Jacobian rank
fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], float) - 0.5
Ms = [("A small square of paper", np.eye(2)),
      ("rank 2: still a sheet\n(stretched, turned)", np.array([[1.3, 0.5], [-0.4, 0.8]])),
      ("rank 1: pressed into a line", np.array([[1.0, 0.6], [0.0, 0.0]])),
      ("rank 0: crushed to a point", np.zeros((2, 2)))]
for ax, (t, M) in zip(axs, Ms):
    Q = sq @ M.T
    ax.fill(Q[:, 0], Q[:, 1], color="#C7D3E6", ec=R.INK, lw=1.5)
    ax.scatter(Q[:-1, 0], Q[:-1, 1], color=R.INK, s=18, zorder=3)
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(t, fontsize=11)
fig.suptitle("The Jacobian, measured along the paper, says what a tiny square of paper becomes",
             fontsize=13, fontweight="bold")
fig.subplots_adjust(0.01, 0.02, 0.99, 0.78, wspace=0.05)
fig.savefig(os.path.join(OUT, "16_jacobian_rank.png"), dpi=160)
plt.close(fig)
print("concepts done")
