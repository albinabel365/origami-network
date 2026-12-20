"""Static figures and GIFs. One palette across the whole article series."""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

BG, INK, MUTED, GRID = "#FBF7EE", "#1F2A44", "#5B6478", "#E6DECD"
CLS = ["#2B5C9E", "#B7791F", "#1E8F6E"]  # validated categorical trio on BG
MARK = ["o", "^", "s"]                     # secondary encoding for colour-blind readers
NAMES = ["A (blue)", "B (amber)", "C (green)"]

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 12,
})


# ------------------------------------------------------------------ helpers
def to3(H, basis=None):
    """Bring a layer to 3 coordinates. Exact for width 3, zero-pad below 3,
    PCA above 3 (flagged). Pass `basis` to reuse a fixed PCA across frames."""
    w = H.shape[1]
    if w == 3:
        return H, "exact"
    if w < 3:
        return np.pad(H, ((0, 0), (0, 3 - w))), "exact"
    if basis is None:
        mu = H.mean(0)
        _, _, Vt = np.linalg.svd(H - mu, full_matrices=False)
        basis = (mu, Vt[:3].T)
    mu, V = basis
    return (H - mu) @ V, "PCA"


def limits(P, q=1.0, pad=0.12):
    lo = np.percentile(P, q, axis=0)
    hi = np.percentile(P, 100 - q, axis=0)
    span = np.maximum(hi - lo, 1e-6)
    span = np.maximum(span, 0.15 * span.max())  # keep a pressed-flat axis visible
    return lo - pad * span, hi + pad * span


def clip_line(L, lo, hi):
    L = L.astype(float).copy()
    out = np.any((L < lo) | (L > hi), axis=1)
    L[out] = np.nan
    return L


def style3d(ax, title=None, sub=None):
    ax.set_facecolor(BG)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((1, 1, 1, 0))
        a.line.set_color(GRID)
        a.set_ticklabels([])
        a._axinfo["grid"]["color"] = GRID
        a._axinfo["grid"]["linewidth"] = 0.5
    ax.tick_params(length=0)
    if title:
        ax.set_title(title, pad=0, fontsize=12, fontweight="bold", color=INK)
    if sub:
        ax.text2D(0.5, -0.02, sub, transform=ax.transAxes, ha="center",
                  va="top", fontsize=9.5, color=MUTED)


def draw_layer(ax, pts, y, outline=None, lattice=None, s=7, elev=24, azim=-58,
               title=None, sub=None, alpha=0.85, lim=None):
    lo, hi = lim if lim is not None else limits(pts)
    if lattice is not None:
        for L in lattice:
            C = clip_line(L, lo, hi)
            ax.plot(C[:, 0], C[:, 1], C[:, 2], color=MUTED, lw=0.4, alpha=0.25)
    for k in range(int(y.max()) + 1):
        m = y == k
        ax.scatter(pts[m, 0], pts[m, 1], pts[m, 2], s=s, c=CLS[k], marker=MARK[k],
                   alpha=alpha, linewidths=0, depthshade=False)
    if outline is not None:
        for L in outline:
            C = clip_line(L, lo, hi)
            ax.plot(C[:, 0], C[:, 1], C[:, 2], color=INK, lw=0.8, alpha=0.8)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.view_init(elev=elev, azim=azim)
    style3d(ax, title, sub)


def legend_row(fig, y=0.02, extra=None):
    hs = [plt.Line2D([], [], ls="", marker=MARK[k], color=CLS[k], ms=8, label=NAMES[k])
          for k in range(3)]
    if extra:
        hs += extra
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), frameon=False,
               bbox_to_anchor=(0.5, y), fontsize=10)


def layer_names(n_hidden):
    return ["The open fan\n(input)"] + [f"After fold {i + 1}" for i in range(n_hidden)]


# --------------------------------------------------------- figure builders
def fold_sequence(snap, y, path, title, layers=None, sub_note=None, first_name=None):
    """Input -> every hidden layer, at one training moment."""
    shows, outs, lats = snap["show"][:-1], snap["outline"], snap["lattice"]
    idx = layers or list(range(len(shows)))
    names = layer_names(len(shows) - 1)
    if first_name:
        names[0] = first_name
    fig = plt.figure(figsize=(3.2 * len(idx), 4.0))
    for j, i in enumerate(idx):
        ax = fig.add_subplot(1, len(idx), j + 1, projection="3d")
        P, how = to3(shows[i])
        tag = "" if how == "exact" else " (PCA view)"
        draw_layer(ax, P, y, [to3(o)[0] for o in outs[i]],
                   [to3(l)[0] for l in lats[i]], title=names[i] + tag)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.99)
    if sub_note:
        fig.text(0.5, 0.075, sub_note, ha="center", fontsize=10, color=MUTED)
    legend_row(fig, 0.0)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.12, wspace=0.02)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def training_film(snaps, y, path, layer=-2, picks=None, title=""):
    """One layer (default: the last hidden layer) across training time,
    with the accuracy curve underneath."""
    picks = picks or [0, len(snaps) // 4, len(snaps) // 2, 3 * len(snaps) // 4, len(snaps) - 1]
    fig = plt.figure(figsize=(3.1 * len(picks), 6.2))
    gs = fig.add_gridspec(2, len(picks), height_ratios=[2.2, 1])
    for j, k in enumerate(picks):
        s = snaps[k]
        ax = fig.add_subplot(gs[0, j], projection="3d")
        P, _ = to3(s["show"][layer])
        draw_layer(ax, P, y, [to3(o)[0] for o in s["outline"][layer]], None,
                   title=f"step {s['step']}", sub=f"test accuracy {s['test_acc']:.0%}")
    ax = fig.add_subplot(gs[1, :])
    st = np.array([max(s["step"], 1) for s in snaps])
    ax.plot(st, [s["test_acc"] for s in snaps], color=INK, lw=2, label="test accuracy")
    ax.plot(st, [s["precision"] for s in snaps], color=CLS[0], lw=2, ls="--",
            label="macro precision")
    for k in picks:
        ax.axvline(max(snaps[k]["step"], 1), color=GRID, lw=1, zorder=0)
    ax.set_xscale("log"); ax.set_ylim(0, 1.02)
    ax.set_xlabel("training step (log scale)"); ax.set_ylabel("score")
    ax.axhline(1 / 3, color=MUTED, lw=0.8, ls=":")
    ax.text(st[0], 1 / 3 + 0.02, "chance", color=MUTED, fontsize=9)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", color=GRID, lw=0.6)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.9, bottom=0.09, hspace=0.25, wspace=0.02)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fold_gif(snaps, y, path, fps=4, hold=8, dpi=80):
    """Every layer side by side, animated over training snapshots."""
    nL = len(snaps[0]["show"]) - 1
    names = layer_names(nL - 1)
    fig = plt.figure(figsize=(2.9 * nL, 3.9))
    axes = [fig.add_subplot(1, nL, i + 1, projection="3d") for i in range(nL)]
    txt = fig.text(0.5, 0.04, "", ha="center", fontsize=13, color=INK, fontweight="bold")
    fig.subplots_adjust(left=0, right=1, top=0.9, bottom=0.1, wspace=0)
    frames = list(range(len(snaps))) + [len(snaps) - 1] * hold

    def update(f):
        s = snaps[f]
        for i, ax in enumerate(axes):
            ax.cla()
            P, how = to3(s["show"][i])
            draw_layer(ax, P, y, [to3(o)[0] for o in s["outline"][i]], None, s=5,
                       title=names[i] + ("" if how == "exact" else " (PCA)"))
        txt.set_text(f"step {s['step']:>4}   ·   test accuracy {s['test_acc']:.0%}"
                     f"   ·   macro precision {s['precision']:.0%}")
        return axes

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)


def spin_gif(P, y, outline, path, n=36, dpi=80, title=""):
    fig = plt.figure(figsize=(4.6, 4.6))
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(0, 0, 1, 0.92)

    def update(f):
        ax.cla()
        draw_layer(ax, P, y, outline, None, s=6, azim=-58 + 360 * f / n, title=title)
        return [ax]

    FuncAnimation(fig, update, frames=n).save(path, writer=PillowWriter(fps=12), dpi=dpi)
    plt.close(fig)


def flat_sheet(ax, R, T, P, values, cmap=None, colors=None, title="", panels=6,
               open_deg=180.0, s=3):
    """Draw the paper flattened (seen from above, pleats pressed out)."""
    th = np.deg2rad(-open_deg / 2 + (P + T) * open_deg / panels)
    x, yy = R * np.cos(th), R * np.sin(th)
    if colors is not None:
        ax.scatter(x, yy, c=colors, s=s, linewidths=0)
    else:
        sc = ax.scatter(x, yy, c=values, cmap=cmap, s=s, linewidths=0)
        return sc
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title)


def crease_lines(ax, panels=6, open_deg=180.0, r0=0.25, colour_edges=True):
    for i in range(panels + 1):
        a = np.deg2rad(-open_deg / 2 + i * open_deg / panels)
        ax.plot([r0 * np.cos(a), np.cos(a)], [r0 * np.sin(a), np.sin(a)],
                color=INK, lw=0.9, ls="--" if 0 < i < panels else "-", alpha=0.7)
    tt = np.deg2rad(np.linspace(-open_deg / 2, open_deg / 2, 200))
    for r in (r0, 1.0):
        ax.plot(r * np.cos(tt), r * np.sin(tt), color=INK, lw=0.9, alpha=0.7)
