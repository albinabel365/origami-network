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
# A flat fold of A B C A B C reverses the top half (C B A over A B C): only B
# meets its twin. On a line no folding can sort it: each colour would have to
# touch the other two. In 2D it works: wind the strip twice round a point and
# three straight cuts from that point (a 3-class output's boundaries) sort it.
from matplotlib.patches import Wedge  # noqa: E402

fig = plt.figure(figsize=(10, 9.4))
gs = fig.add_gridspec(3, 1, height_ratios=[0.75, 1.25, 2.9], hspace=0.28)
seq = [0, 1, 2, 0, 1, 2]


def cell(ax, x, y, k, h, label=None, alpha=1.0):
    ax.add_patch(plt.Rectangle((x, y), 0.96, h, color=R.CLS[k], alpha=alpha))
    ax.text(x + 0.48, y + h / 2, label or "ABC"[k], ha="center", va="center",
            color="white", fontsize=12, fontweight="bold")


ax = fig.add_subplot(gs[0]); ax.set_xlim(-0.5, 6.5); ax.set_ylim(-0.2, 1.05); ax.axis("off")
for i, k in enumerate(seq):
    cell(ax, i, 0, k, 0.55)
ax.text(-0.45, 0.85, "1. A strip painted A B C A B C. No single cut puts both A's alone on one side.",
        fontsize=11, color=R.INK)

ax = fig.add_subplot(gs[1]); ax.set_xlim(-0.5, 6.5); ax.set_ylim(-0.3, 1.45); ax.axis("off")
for i, k in enumerate(seq[:3]):
    cell(ax, i + 1.5, 0, k, 0.42)
top = seq[3:][::-1]                       # folding reverses the second half
for i, k in enumerate(top):
    cell(ax, i + 1.5, 0.55, k, 0.42, alpha=0.85)
    ok = k == seq[i]
    ax.text(i + 1.98, 1.06, "\u2713" if ok else "\u2717", ha="center", fontsize=14,
            color=R.CLS[2] if ok else "#B23A3A", fontweight="bold")
ax.annotate("", xy=(4.6, 0.8), xytext=(4.6, 0.2),
            arrowprops=dict(arrowstyle="->", color=R.INK, lw=1.5, connectionstyle="arc3,rad=-0.8"))
ax.text(5.05, 0.5, "a fold turns the\nsecond half round:\nC B A over A B C", fontsize=10,
        color=R.MUTED, va="center")
ax.text(-0.45, 1.3, "2. Fold it flat in the middle: only B lands on B. On a line, no folding fixes this.",
        fontsize=11, color=R.INK)

ax = fig.add_subplot(gs[2]); ax.set_aspect("equal"); ax.axis("off")
ax.set_xlim(-4.75, 5.3); ax.set_ylim(-2.05, 2.05)
R0, R1 = 0.25, 1.0                         # the fan's pivot hole and rim, as in the data


def poly(ax, xy, k, alpha=1.0):
    ax.add_patch(plt.Polygon(xy, closed=True, facecolor=R.CLS[k], edgecolor=R.CLS[k],
                             lw=0.6, alpha=alpha))


# (a) the fan, flat: six 30-degree panels from -90 to +90, A B C A B C anticlockwise
FX, FS = -4.45, 1.45                       # pivot x, scale
for p_ in range(6):
    a = np.deg2rad(np.linspace(-90 + 30 * p_, -60 + 30 * p_, 30))
    xy = np.concatenate([np.c_[np.cos(a), np.sin(a)] * R1, (np.c_[np.cos(a), np.sin(a)] * R0)[::-1]])
    poly(ax, FS * xy + [FX, 0], seq[p_])
    m = np.deg2rad(-75 + 30 * p_)
    ax.text(FX + FS * 0.66 * np.cos(m), FS * 0.66 * np.sin(m), "ABC"[seq[p_]], ha="center",
            va="center", color="white", fontsize=10, fontweight="bold")
ax.plot(FX, 0, "o", color=R.INK, ms=5)
ax.text(FX - 0.02, -0.1, "pivot", fontsize=8, color=R.MUTED, va="top")
ax.text(FX + 0.75, -1.75, "the fan, flat", ha="center", fontsize=10, color=R.MUTED)
ax.annotate("", xy=(-1.95, 0.0), xytext=(-2.75, 0.0),
            arrowprops=dict(arrowstyle="-|>", color=R.INK, lw=1.6))
ax.text(-2.35, 0.22, "wind it\nround twice", ha="center", va="bottom", fontsize=9.5, color=R.MUTED)

# (b) the same paper wound twice round the pivot: angle x4, radius creeping outward
# so the second lap sits outside the first. Continuous: stretched, never torn.
def wind(phi_deg, rr):
    psi = 4 * (phi_deg + 90)               # 0..720 degrees: two laps, 120 degrees per panel
    lift = 0.42 * psi / 360                # each lap one ribbon-width further out
    rad = 0.42 + lift + 0.34 * (rr - R0) / (R1 - R0)
    t = np.deg2rad(90 + psi)
    return np.c_[rad * np.cos(t), rad * np.sin(t)]


for p_ in range(6):
    ph = np.linspace(-90 + 30 * p_, -60 + 30 * p_, 80)
    xy = np.concatenate([wind(ph, R1), wind(ph[::-1], R0)])
    poly(ax, xy, seq[p_], alpha=1.0 if p_ < 3 else 0.88)
    c = wind(np.array([-75 + 30 * p_]), (R0 + R1) / 2)[0]
    ax.text(c[0], c[1], "ABC"[seq[p_]], ha="center", va="center", color="white",
            fontsize=10, fontweight="bold")
for ang in (90, 210, 330):
    t = np.deg2rad(ang)
    ax.plot([0, 1.95 * np.cos(t)], [0, 1.95 * np.sin(t)], color=R.INK, lw=2.2, ls="--")
ax.plot(0, 0, "o", color=R.INK, ms=5)
ax.text(2.2, 0.0, "Same paper, bent round the pivot\ntwice. Each panel is stretched to a\n"
        "third of a turn; nothing is torn.\nNow both A panels sit in one slice,\n"
        "both B in another, both C in the\nthird.\n\nThree straight cuts from the centre\n"
        "sort it. A network with three\noutputs cuts space exactly like this.",
        fontsize=10, color=R.INK, va="center")
fig.text(0.0365, 0.46, "3. Do it with the fan itself: bend it round in two dimensions, then cut.", fontsize=11, color=R.INK)
fig.suptitle("The whole trick on a strip: rearrange first, then cut", fontsize=14, fontweight="bold")
fig.subplots_adjust(0.03, 0.01, 0.98, 0.93)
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
