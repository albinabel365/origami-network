"""Main run, part 2: the shown seed, recorded frame by frame, plus every figure.

python main.py   (needs results/sweep.json from sweep.py)
"""
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from origami_nn import render as R  # noqa: E402
from origami_nn.data import (fan_points, fan_sheet_grid, fan_outline, lattice_lines,  # noqa: E402
                             wine_pca3, Standardizer)
from origami_nn.mlp import MLP  # noqa: E402
from origami_nn.recorder import train_and_record, loss_landscape, log_schedule, map_lines  # noqa: E402
from origami_nn.viewer import write_viewer  # noqa: E402
from sweep import FAMILIES, STEPS, LR  # noqa: E402

plt = R.plt
OUT = os.path.join(HERE, "..", "diagrams")
RES = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
KEPT, FLIP, PRESS = "#7F9CC6", "#C65D3B", "#D9D2C3"
EDGES = np.array([-60, -30, 0, 30, 60.0])  # colour edges in degrees (every crease changes colour)


def fig_path(n):
    return os.path.join(OUT, n)


# ----------------------------------------------------------------- data
Xtr0, ytr, Ptr, _ = fan_points(1500, seed=11)
Xte0, yte, Pte, _ = fan_points(1500, seed=12)
sd = Standardizer(Xtr0)
Xtr, Xte = sd(Xtr0), sd(Xte0)
rng = np.random.default_rng(0)
show_idx = rng.choice(len(Xte), 700, replace=False)
Xshow, yshow = Xte[show_idx], yte[show_idx]
outline = [sd(l) for l in fan_outline()]
lo, hi = Xtr.min(0), Xtr.max(0)
pad = 0.1 * (hi - lo)
lattice = lattice_lines(lo - pad, hi + pad, k=4)
Xs0, ys, Ps, RT = fan_sheet_grid()
Xsheet = sd(Xs0)
data = dict(Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
extras = dict(Xshow=Xshow, outline=outline, lattice=lattice, Xsheet=Xsheet)

sweep = json.load(open(os.path.join(RES, "sweep.json")))
fam = {}
for r in sweep:
    fam.setdefault(r["family"], []).append(r)
for f in fam:
    fam[f].sort(key=lambda r: r["seed"])
succ = lambda r: r["test_acc"] >= 0.95

# pre-registered rule: lowest-numbered narrow seed that succeeds
shown_seed = next(r["seed"] for r in fam["narrow"] if succ(r))
print("shown seed", shown_seed)

dims = [3, 3, 3, 3, 3, 3]
sched = sorted(set(log_schedule(STEPS, 45)))
model, snaps, params = train_and_record(dims, data, steps=STEPS, lr=LR, seed=shown_seed,
                                        extras=extras, schedule=sched, keep_params_every=10)
final = snaps[-1]
print("final test acc", final["test_acc"], "precision", final["precision"])

# --------------------------------------------------- R1 hero: the open fan
fig = plt.figure(figsize=(7.5, 5.6))
ax = fig.add_subplot(111, projection="3d")
R.draw_layer(ax, Xshow, yshow, outline, None, s=12, elev=28, azim=-62)
fig.suptitle("The paper: an opened hand fan, six pleats, three colours repeating",
             fontsize=13, fontweight="bold")
R.legend_row(fig, 0.01)
fig.subplots_adjust(0, 0.06, 1, 0.93)
fig.savefig(fig_path("02_open_fan.png"), dpi=160)
plt.close(fig)
R.spin_gif(Xshow, yshow, outline, fig_path("03_open_fan_spin.gif"), title="The open fan")

# --------------------------------------------- R2 linear: one cut can't do it
lin = MLP(dims, act="linear", seed=100)
for _ in range(STEPS):
    lin.adam_step(Xtr, ytr, LR)
pl = lin.predict(Xsheet)
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
cols = np.array(R.CLS)
R.flat_sheet(axs[0], RT[:, 0], RT[:, 1], Ps, None, colors=cols[ys], title="What the colours really are")
R.flat_sheet(axs[1], RT[:, 0], RT[:, 1], Ps, None, colors=cols[pl],
             title=f"What a no-fold network says ({(lin.predict(Xte) == yte).mean():.0%} correct)")
for a in axs:
    R.crease_lines(a)
fig.suptitle("Without a bend, four layers are still one straight cut", fontsize=13, fontweight="bold")
fig.text(0.5, 0.02, "The paper seen from above, pleats pressed flat. Dashed lines are the pleat creases.",
         ha="center", color=R.MUTED, fontsize=10)
fig.subplots_adjust(0.01, 0.07, 0.99, 0.86, wspace=0.05)
fig.savefig(fig_path("04_one_cut_fails.png"), dpi=160)
plt.close(fig)

# --------------------------------------------------- R3 the fold sequence
R.fold_sequence(final, yshow, fig_path("14_fold_sequence.png"),
                "The finished origami: the open fan after each of the four folds",
                sub_note="Black lines: the fan's creases and edges. Grey lines: a straight lattice of empty space, bent along with the paper.")
R.fold_sequence(snaps[0], yshow, fig_path("09_fold_sequence_step0.png"),
                "Before training: random folds that sort nothing")

# --------------------------------------------------- R4 training film + metrics
pick_steps = [0, 20, 80, 300, 1000, STEPS]
picks = [int(np.argmin([abs(s["step"] - p) for s in snaps])) for p in pick_steps]
R.training_film(snaps, yshow, fig_path("10_training_film.png"), layer=-2, picks=picks,
                title="Watching the last fold form while the network trains")
R.fold_gif(snaps, yshow, fig_path("11_folding.gif"))
write_viewer(snaps, yshow, os.path.join(HERE, "..", "viewer.html"))

# ------------------------------------------------ R5 metrics + confusion matrix
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.7, 1]))
st = np.array([max(s["step"], 1) for s in snaps])
ax = axs[0]
ax.plot(st, [s["test_acc"] for s in snaps], color=R.INK, lw=2, label="accuracy")
for k in range(3):
    ax.plot(st, [s["per_class_precision"][k] for s in snaps], color=R.CLS[k], lw=1.6,
            ls="--", label=f"precision, colour {'ABC'[k]}")
ax.set_xscale("log"); ax.set_ylim(0, 1.02); ax.grid(axis="y", color=R.GRID, lw=0.6)
ax.set_xlabel("training step (log scale)"); ax.set_ylabel("score (test set)")
ax.legend(frameon=False, loc="lower right", fontsize=9)
ax.set_title("Accuracy and per-colour precision")
cm = np.array(final["confusion"])
ax = axs[1]
ax.imshow(cm, cmap=R.matplotlib.colors.LinearSegmentedColormap.from_list(
    "s", ["#F4EFE3", "#9DB3D6", R.CLS[0], "#14305A"]))
for i in range(3):
    for j in range(3):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else R.INK, fontsize=12)
ax.set_xticks(range(3), ["A", "B", "C"]); ax.set_yticks(range(3), ["A", "B", "C"])
ax.set_xlabel("predicted colour"); ax.set_ylabel("true colour")
ax.set_title(f"Final confusion matrix (test, n={len(yte)})")
for s_ in ax.spines.values():
    s_.set_visible(False)
fig.tight_layout()
fig.savefig(fig_path("13_metrics.png"), dpi=160)
plt.close(fig)

# ----------------------------------------- R6 crease pattern + fold states
nr, nt = 60, 40
pat = [np.concatenate([z > 0 for z in model.forward(Xsheet)[1][:k + 1]], 1)
       for k in range(len(dims) - 2)]
shape = (6, nr, nt)
first_layer = np.full(len(Xsheet), -1)
for k in reversed(range(len(pat))):
    p = pat[k].reshape(*shape, -1)
    b = np.zeros(shape, bool)
    b[:, 1:, :] |= np.any(p[:, 1:, :] != p[:, :-1, :], -1)
    b[:, :, 1:] |= np.any(p[:, :, 1:] != p[:, :, :-1], -1)
    first_layer[b.ravel()] = k
layer_cols = ["#14305A", "#2B5C9E", "#6F93C6", "#AFC3E0"]
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
light = np.array(["#C7D3E6", "#EBD7B0", "#BFDDD1"])
R.flat_sheet(axs[0], RT[:, 0], RT[:, 1], Ps, None, colors=light[ys],
             title=f"The crease pattern the network drew ({final['regions']} flat pieces)")
for k in range(len(pat)):
    m = first_layer == k
    th = np.deg2rad(-90 + (Ps[m] + RT[m, 1]) * 30)
    axs[0].scatter(RT[m, 0] * np.cos(th), RT[m, 0] * np.sin(th), s=2.2, c=layer_cols[k],
                   linewidths=0, label=f"crease from fold {k + 1}")

# Post-hoc (P7's det test was the wrong instrument for a 2-D sheet): the Jacobian
# measured *along the paper*. Tangent vectors dX/dr, dX/dt -> J @ T is (width x 2).
# rank 2: still a sheet; rank 1: pressed into a line; rank 0: crushed to a point.
from origami_nn.data import crease_rays
U = crease_rays()
Tr = ((1 - RT[:, 1])[:, None] * U[Ps] + RT[:, 1][:, None] * U[Ps + 1]) / sd.sd
Tt = (RT[:, 0][:, None] * (U[Ps + 1] - U[Ps])) / sd.sd
T = np.stack([Tr, Tt], 2)
SHEET, LINE, POINT = "#7F9CC6", "#C65D3B", "#D9D2C3"
rank_by_layer = []
for Jl in model.layer_jacobians(Xsheet):
    sv = np.linalg.svd(np.einsum("nwd,ndk->nwk", Jl, T), compute_uv=False)
    rank_by_layer.append((sv > 1e-9).sum(1))
rk = rank_by_layer[-1]
axs[0].legend(frameon=False, loc="upper left", fontsize=8.5, markerscale=4, bbox_to_anchor=(0.7, 0.3))
R.flat_sheet(axs[1], RT[:, 0], RT[:, 1], Ps, None,
             colors=np.array([POINT, LINE, SHEET])[rk],
             title="After the last fold: what each bit of paper became")
for a in axs:
    R.crease_lines(a)
hs = [plt.Line2D([], [], ls="", marker="s", ms=9, color=c, label=l) for c, l in
      [(SHEET, f"still a sheet (rank 2): {np.mean(rk == 2):.0%}"),
       (LINE, f"pressed into a line (rank 1): {np.mean(rk == 1):.0%}"),
       (POINT, f"crushed to a point (rank 0): {np.mean(rk == 0):.0%}")]]
axs[1].legend(handles=hs, frameon=False, loc="upper left", fontsize=8.5, bbox_to_anchor=(0.7, 0.3))
fig.suptitle("Unfold the finished origami and look at the paper", fontsize=13, fontweight="bold")
fig.subplots_adjust(0.01, 0.02, 0.99, 0.88, wspace=0.05)
fig.savefig(fig_path("15_crease_pattern.png"), dpi=160)
plt.close(fig)

# per-layer: what the paper becomes, fold by fold
fig, ax = plt.subplots(figsize=(7.5, 3.4))
rank_frac = []
for i, rkl in enumerate(rank_by_layer):
    left = 0
    fr = {k: float(np.mean(rkl == v)) for k, v in (("sheet", 2), ("line", 1), ("point", 0))}
    rank_frac.append(fr)
    for key, c in (("sheet", SHEET), ("line", LINE), ("point", POINT)):
        ax.barh(i, fr[key], left=left, color=c, edgecolor=R.BG, linewidth=2, height=0.6)
        if fr[key] > 0.06:
            ax.text(left + fr[key] / 2, i, f"{fr[key]:.0%}", ha="center", va="center",
                    fontsize=9.5, color=R.INK)
        left += fr[key]
ax.set_yticks(range(len(rank_by_layer)), [f"after fold {i + 1}" for i in range(len(rank_by_layer))])
ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xticks([])
ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
ax.legend(handles=[plt.Line2D([], [], ls="", marker="s", ms=9, color=c, label=l) for c, l in
                   [(SHEET, "still a sheet"), (LINE, "pressed into a line"), (POINT, "crushed to a point")]],
          frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.02))
ax.set_title("Share of the paper in each state, fold by fold\n(rank of the Jacobian measured along the paper)")
fig.tight_layout()
fig.savefig(fig_path("17_fold_states.png"), dpi=160)
plt.close(fig)

# --------------------------------------------- R7 cliffs: gradient + Jacobian
def sens(m, X):
    return np.linalg.norm(m.output_jacobian(X), axis=(1, 2))

FLOOR = 1e-6
S_sheet = sens(model, Xsheet)
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw=dict(width_ratios=[1.2, 1]))
seq = R.matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#F4EFE3", "#9DB3D6", R.CLS[0], "#0E2546"])
sc = R.flat_sheet(axs[0], RT[:, 0], RT[:, 1], Ps, np.log10(np.maximum(S_sheet, FLOOR)), cmap=seq)
R.crease_lines(axs[0]); axs[0].set_aspect("equal"); axs[0].axis("off")
axs[0].set_title("Sensitivity on the paper\n(darker = a tiny push changes the answer more)")
cb = fig.colorbar(sc, ax=axs[0], shrink=0.7, pad=0.01)
cb.set_label("log10 ‖∂p/∂x‖  (−6 = flat)"); cb.outline.set_visible(False)
ang = np.degrees(np.arctan2(Xte0[:, 1], Xte0[:, 0]))
dist = np.min(np.abs(ang[:, None] - EDGES[None]), 1)
S_te = sens(model, Xte)
ax = axs[1]
ax.scatter(dist, np.maximum(S_te, FLOOR), s=7, color=R.INK, alpha=0.35, linewidths=0)
ax.set_yscale("log"); ax.set_ylim(FLOOR / 3, S_te.max() * 3)
ax.set_xlabel("distance to nearest colour edge (degrees)")
ax.set_ylabel("sensitivity ‖∂p/∂x‖ (log)")
near, far = np.median(S_te[dist <= 3]), np.median(S_te[dist > 10])
flat_far = float(np.mean(S_te[dist > 10] < FLOOR)); flat_near = float(np.mean(S_te[dist <= 3] < FLOOR))
ax.text(29, FLOOR * 1.6, "flat (≈ 0)", ha="right", color=R.MUTED, fontsize=9)
ax.axvspan(0, 3, color=R.GRID, alpha=0.6, lw=0)
ax.set_title(f"Within 3° of an edge: median {near:.2f}\nMore than 10° away: {flat_far:.0%} of points are exactly flat")
ax.grid(axis="y", color=R.GRID, lw=0.5)
fig.suptitle("Where the folds meet the colour edges, the landscape becomes a cliff",
             fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(fig_path("18_cliffs.png"), dpi=160)
plt.close(fig)

# --------------------------------------------------- R8 loss landscape
L = loss_landscape(model, params, Xtr, ytr, res=41)
fig, ax = plt.subplots(figsize=(7, 5.4))
cs = ax.contourf(L["a"], L["b"], np.log10(L["Z"]), levels=20, cmap=seq.reversed())
ax.contour(L["a"], L["b"], np.log10(L["Z"]), levels=20, colors=R.BG, linewidths=0.4)
ax.plot(L["path"][:, 0], L["path"][:, 1], color=R.CLS[1], lw=2)
ax.scatter(*L["path"][0], color=R.CLS[1], s=60, zorder=5, edgecolor=R.INK)
ax.scatter(*L["path"][-1], color="white", marker="*", s=180, zorder=5, edgecolor=R.INK)
ax.annotate("start (random folds)", L["path"][0], xytext=(-150, 6), textcoords="offset points", fontsize=10,
            bbox=dict(boxstyle="round", fc=R.BG, ec="none", alpha=0.85))
ax.annotate("finished origami", L["path"][-1], xytext=(-40, 22), textcoords="offset points", fontsize=10,
            bbox=dict(boxstyle="round", fc=R.BG, ec="none", alpha=0.85))
cb = fig.colorbar(cs, ax=ax, shrink=0.8); cb.set_label("log10 training loss"); cb.outline.set_visible(False)
ax.set_xlabel(f"weight direction 1 ({L['var'][0]:.0%} of the path's movement)")
ax.set_ylabel(f"weight direction 2 ({L['var'][1]:.0%})")
ax.set_title("The loss landscape the apprentice walked down")
fig.tight_layout()
fig.savefig(fig_path("19_loss_landscape.png"), dpi=160)
plt.close(fig)

# ------------------------------------------------- R9 gallery of all 20 seeds
fig = plt.figure(figsize=(15, 12.5))
for j, r in enumerate(fam["narrow"]):
    m = MLP(dims, seed=r["seed"]); m.set_flat(np.array(r["params"]))
    hs = m.forward(Xshow)[0]
    ax = fig.add_subplot(4, 5, j + 1, projection="3d")
    dead = sum(r["dead"])
    tag = f"✓ {r['test_acc']:.1%}" if succ(r) else f"✗ {r['test_acc']:.1%}" + (f" · {dead} dead" if dead else "")
    R.draw_layer(ax, hs[-2], yshow, map_lines(m, outline)[-1],
                 None, s=3, title=f"seed {r['seed']}", sub=tag)
n_ok = sum(succ(r) for r in fam["narrow"])
fig.suptitle(f"Twenty apprentices, same paper, different random starts: {n_ok} of 20 fold it (✓ = test accuracy ≥ 95%)",
             fontsize=14, fontweight="bold")
R.legend_row(fig, 0.0)
fig.subplots_adjust(0, 0.04, 1, 0.94, wspace=0, hspace=0.28)
fig.savefig(fig_path("21_seed_gallery.png"), dpi=130)
plt.close(fig)

# ----------------------------------------- R10 width/depth/linear comparison
order = [("linear", "no bends\n3-3-3-3 linear"), ("deep", "deep & narrow\n3×8 ReLU"),
         ("narrow", "apprentice\n3-3-3-3 ReLU"), ("wide", "master\n16-16-3 ReLU")]
fig, ax = plt.subplots(figsize=(8.5, 4.4))
for i, (f, lab) in enumerate(order):
    a = np.array([r["test_acc"] for r in fam[f]])
    x = i + (np.random.default_rng(i).random(len(a)) - 0.5) * 0.3
    ax.scatter(x, a, s=40, color=R.INK, alpha=0.75, edgecolor=R.BG, linewidth=1)
    ax.text(i, 1.035, f"{(a >= 0.95).sum()}/{len(a)} succeed", ha="center", fontsize=10, color=R.INK)
ax.axhline(0.95, color=R.MUTED, ls="--", lw=1); ax.text(3.45, 0.955, "95%", color=R.MUTED, fontsize=9)
ax.axhline(1 / 3, color=R.MUTED, ls=":", lw=1); ax.text(3.45, 0.343, "chance", color=R.MUTED, fontsize=9)
ax.set_xticks(range(4), [l for _, l in order]); ax.set_ylim(0.25, 1.08)
ax.set_ylabel("test accuracy (one dot per seed)")
ax.set_title("Bends are essential, width makes them reliable, depth alone hurts")
ax.grid(axis="y", color=R.GRID, lw=0.5)
fig.tight_layout()
fig.savefig(fig_path("22_families.png"), dpi=160)
plt.close(fig)

# ------------------------------------------------- R11 real data: wine
wXtr, wytr, wXte, wyte, evr = wine_pca3(seed=0)
wsd = Standardizer(wXtr)
wdata = dict(Xtr=wsd(wXtr), ytr=wytr, Xte=wsd(wXte), yte=wyte)
# display rule (not pre-registered; no wine seed reached 95%): lowest seed at or above the family median
wmed = np.median([r["test_acc"] for r in fam["wine_narrow"]])
wseed = next(r["seed"] for r in fam["wine_narrow"] if r["test_acc"] >= wmed)
wall = np.concatenate([wdata["Xtr"], wdata["Xte"]]); wy = np.concatenate([wytr, wyte])
wlo, whi = wall.min(0), wall.max(0)
wm, wsnaps, _ = train_and_record(dims, wdata, steps=STEPS, lr=LR, seed=wseed,
                                 extras=dict(Xshow=wall, outline=[], lattice=lattice_lines(wlo, whi, k=4)),
                                 schedule=[0, STEPS], keep_params_every=0)
R.fold_sequence(wsnaps[-1], wy, fig_path("23_wine_folds.png"),
                f"Real data: wine chemistry (3 principal components, {evr.sum():.0%} of variance) after each fold",
                sub_note=f"Colours are the three grape cultivars. Test accuracy {wsnaps[-1]['test_acc']:.0%}. The cultivars were already nearly apart, so the folds barely work.",
                first_name="Wine samples\n(input)")

# ------------------------------------------------- summary + predictions
def ratio(H, y):
    cents = np.array([H[y == k].mean(0) for k in range(3)])
    within = np.mean([np.linalg.norm(H[y == k] - cents[k], axis=1).mean() for k in range(3)])
    between = np.mean([np.linalg.norm(cents[i] - cents[j]) for i in range(3) for j in range(i + 1, 3)])
    return within / between

hs_te = model.forward(Xte)[0]
r_in, r_out = ratio(Xte, yte), ratio(hs_te[-2], yte)
acc = lambda f: np.array([r["test_acc"] for r in fam[f]])
ok = lambda f: int((acc(f) >= 0.95).sum())
dead_fail = [sum(r["dead"]) for r in fam["narrow"] if not succ(r)]
dead_ok = [sum(r["dead"]) for r in fam["narrow"] if succ(r)]
lastdet = final["det"][-1]
summary = dict(
    shown_seed=shown_seed, final_test_acc=final["test_acc"], final_precision=final["precision"],
    final_recall=final["recall"], per_class_precision=final["per_class_precision"],
    regions_initial=snaps[0]["regions"], regions_final=final["regions"],
    det_by_layer=final["det"], stack_ratio_input=r_in, stack_ratio_last=r_out,
    cliff_near_median=float(near), cliff_far_median=float(far), flat_far=flat_far, flat_near=flat_near,
    tangent_rank_by_layer=rank_frac,
    families={f: dict(acc=acc(f).round(4).tolist(), succeed=ok(f), n=len(fam[f]))
              for f in fam},
    dead_units_fail=dead_fail, dead_units_ok=dead_ok,
    wine_explained_variance=evr.tolist(), wine_shown_seed=wseed,
    landscape_var=L["var"].tolist(),
)
P = {
    "P1 linear <= 40% every seed": bool(acc("linear").max() <= 0.40),
    "P2 >= 12/20 narrow succeed": ok("narrow") >= 12,
    "P3 >= 17/20 wide succeed": ok("wide") >= 17,
    "P4 deep < narrow successes": ok("deep") < ok("narrow"),
    "P5 more dead units in failures": bool(len(dead_fail) > 0 and np.mean(dead_fail) > (np.mean(dead_ok) if dead_ok else 0)),
    "P6 stack ratio <= 50% of input": bool(r_out <= 0.5 * r_in),
    "P7 >=2% kept and >=2% flipped": bool(lastdet["kept"] >= 0.02 and lastdet["flipped"] >= 0.02),
    "P8 regions final > initial": final["regions"] > snaps[0]["regions"],
    "P9 near/far >= 5": bool(near / far >= 5),
    "P10 wine narrow >=93% and gain <=3pts": bool(np.median(acc("wine_narrow")) >= 0.93 and
                                              np.median(acc("wine_narrow")) - np.median(acc("wine_linear")) <= 0.03),
}
summary["predictions"] = P
json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=1, default=float)
print(json.dumps(summary, indent=1, default=float))
