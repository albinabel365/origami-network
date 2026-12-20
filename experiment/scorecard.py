"""Render the prediction scorecard as a PNG (Medium does not render tables)."""
import json
import numpy as np
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from origami_nn import render as R  # noqa: E402

plt = R.plt
s = json.load(open(os.path.join(HERE, "results", "summary.json")))
F = s["families"]
P = s["predictions"]
rows = [
    ("P1", "One straight cut cannot do it", "linear ≤ 40%", f"{max(F['linear']['acc']):.1%}", P["P1 linear <= 40% every seed"]),
    ("P2", "The apprentice usually learns to fold", "≥ 12/20 succeed", f"{F['narrow']['succeed']}/20", P["P2 >= 12/20 narrow succeed"]),
    ("P3", "Spare paper (width) makes it reliable", "≥ 17/20 succeed", f"{F['wide']['succeed']}/20", P["P3 >= 17/20 wide succeed"]),
    ("P4", "Depth alone hits a wall", "deep < narrow", f"{F['deep']['succeed']} vs {F['narrow']['succeed']}", P["P4 deep < narrow successes"]),
    ("P5", "Failures are dead creases", "more dead units in failures",
     f"{sum(s['dead_units_fail']) / len(s['dead_units_fail']):.1f} vs {sum(s['dead_units_ok']) / len(s['dead_units_ok']):.1f}",
     P["P5 more dead units in failures"]),
    ("P6", "Folding stacks same colours", "ratio ≤ 50% of input",
     f"{s['stack_ratio_last'] / s['stack_ratio_input']:.0%}", P["P6 stack ratio <= 50% of input"]),
    ("P7", "Paper is turned over (det J < 0)", "≥ 2% kept and ≥ 2% flipped",
     f"{s['det_by_layer'][-1]['pressed']:.0%} pressed flat", P["P7 >=2% kept and >=2% flipped"]),
    ("P8", "Training adds creases", "final > initial pieces",
     f"{s['regions_initial']} → {s['regions_final']}", P["P8 regions final > initial"]),
    ("P9", "Cliffs sit on colour edges", "near ≥ 5× far",
     f"far: {s['flat_far']:.0%} exactly flat", P["P9 near/far >= 5"]),
    ("P10", "Real data needs few folds", "median ≥ 93%, gain ≤ 3 pts",
     f"{np.median(F['wine_narrow']['acc']):.1%} (linear {np.median(F['wine_linear']['acc']):.1%})",
     P["P10 wine narrow >=93% and gain <=3pts"]),
]
fig, ax = plt.subplots(figsize=(11, 5.4))
ax.axis("off")
cols = [0.0, 0.07, 0.43, 0.68, 0.88]
heads = ["#", "Prediction (written before the run)", "Pass if", "Result", "Verdict"]
y = 0.95
for x, h in zip(cols, heads):
    ax.text(x, y, h, fontsize=11, fontweight="bold", color=R.INK, transform=ax.transAxes)
ax.plot([0, 1], [y - 0.025, y - 0.025], color=R.MUTED, lw=1, transform=ax.transAxes)
for i, (pid, txt, rule, res, ok) in enumerate(rows):
    yy = y - 0.085 * (i + 1)
    if i % 2 == 0:
        ax.add_patch(plt.Rectangle((0, yy - 0.025), 1, 0.08, color="#F3EEE2", transform=ax.transAxes, zorder=0))
    for x, t in zip(cols[:4], (pid, txt, rule, res)):
        ax.text(x, yy, t, fontsize=10.5, color=R.INK, transform=ax.transAxes)
    ax.text(cols[4], yy, "✓ held" if ok else "✗ failed", fontsize=10.5, fontweight="bold",
            color=R.CLS[2] if ok else "#B5472B", transform=ax.transAxes)
ax.set_title(f"Scorecard: {sum(r[4] for r in rows)} of {len(rows)} pre-registered predictions held",
             fontsize=13, fontweight="bold", loc="left")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "..", "diagrams", "24_scorecard.png"), dpi=160)
print("scorecard done")
