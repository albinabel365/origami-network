"""Train a network and record how it bends space along the way.

A *snapshot* holds everything needed to draw one frame:
  * the display points, paper outline and lattice pushed through every layer
  * test accuracy, macro precision and recall, and the per-class confusion matrix
  * the number of linear pieces (creases) on the paper
  * the fraction of paper that is kept / flipped / pressed flat at each layer
  * dead-unit counts, which is our health check
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score

from .mlp import MLP


def log_schedule(steps, n=40):
    s = np.unique(np.round(np.geomspace(1, steps, n)).astype(int))
    return [0] + [int(v) for v in s]


def map_lines(model, lines):
    """Push polylines through the network. Returns [layer][line] -> (m, width)."""
    if len(lines) == 0:
        return [[] for _ in range(len(model.dims) - 1)]
    flat = np.concatenate(lines, 0)
    hs, _ = model.forward(flat)
    idx = np.cumsum([0] + [len(l) for l in lines])
    return [[h[idx[i]:idx[i + 1]] for i in range(len(lines))] for h in hs[:-1]]


def det_states(model, X, tol=1e-9):
    """For each hidden layer with width == input dim: fraction of points where
    the input->layer map keeps orientation (det>0), mirrors it (det<0) or
    presses the paper flat (det≈0). Wider/narrower layers get None."""
    out = []
    for J in model.layer_jacobians(X):
        if J.shape[1] != J.shape[2]:
            out.append(None)
            continue
        d = np.linalg.det(J)
        scale = np.abs(d).max() + 1e-30
        flat = np.abs(d) <= tol * max(scale, 1.0)
        out.append(dict(kept=float(((d > 0) & ~flat).mean()),
                        flipped=float(((d < 0) & ~flat).mean()),
                        pressed=float(flat.mean())))
    return out


def n_regions(model, X):
    return int(len(np.unique(np.packbits(model.patterns(X), axis=1), axis=0)))


def snapshot(model, step, loss, data, extras):
    Xte, yte = data["Xte"], data["yte"]
    pred = model.predict(Xte)
    K = model.dims[-1]
    snap = dict(
        step=step, loss=loss,
        test_loss=model.loss(Xte, yte),
        train_acc=float((model.predict(data["Xtr"]) == data["ytr"]).mean()),
        test_acc=float((pred == yte).mean()),
        precision=float(precision_score(yte, pred, average="macro", zero_division=0)),
        recall=float(recall_score(yte, pred, average="macro", zero_division=0)),
        per_class_precision=precision_score(yte, pred, average=None, labels=range(K),
                                            zero_division=0).tolist(),
        confusion=confusion_matrix(yte, pred, labels=range(K)).tolist(),
        dead=model.dead_units(data["Xtr"]),
    )
    if "Xshow" in extras:
        snap["show"] = [h.copy() for h in model.forward(extras["Xshow"])[0]]
    if "outline" in extras:
        snap["outline"] = map_lines(model, extras["outline"])
    if "lattice" in extras:
        snap["lattice"] = map_lines(model, extras["lattice"])
    if "Xsheet" in extras:
        snap["regions"] = n_regions(model, extras["Xsheet"])
        snap["det"] = det_states(model, extras["Xsheet"])
    return snap


def train_and_record(dims, data, steps=3000, lr=0.01, act="relu", seed=0,
                     extras=None, schedule=None, keep_params_every=10, model=None):
    """Full-batch Adam training with snapshots on a log schedule.

    data: dict with Xtr, ytr, Xte, yte (already standardised).
    extras: optional Xshow (display points), outline / lattice (polylines),
            Xsheet (dense paper grid for crease and fold statistics).
    """
    extras = extras or {}
    model = model or MLP(dims, act=act, seed=seed)
    schedule = set(schedule or log_schedule(steps))
    snaps, params = [], []
    loss = model.loss(data["Xtr"], data["ytr"])
    for t in range(steps + 1):
        if t in schedule:
            snaps.append(snapshot(model, t, loss, data, extras))
        if keep_params_every and t % keep_params_every == 0:
            params.append(model.get_flat().copy())
        if t < steps:
            loss, _ = model.adam_step(data["Xtr"], data["ytr"], lr=lr)
    return model, snaps, np.array(params)


def loss_landscape(model, params, X, y, res=31, pad=0.25):
    """A 2D slice of the loss surface in weight space, through the final
    weights, along the two main directions the training path moved in
    (PCA of the trajectory). The path is projected onto the same plane.
    This follows Li et al., 2018, 'Visualizing the Loss Landscape of Neural Nets'.
    """
    final = params[-1]
    D = params - final
    _, S, Vt = np.linalg.svd(D, full_matrices=False)
    d1, d2 = Vt[0], Vt[1]
    path = np.stack([D @ d1, D @ d2], 1)
    lo, hi = path.min(0), path.max(0)
    span = hi - lo
    lo, hi = lo - pad * span, hi + pad * span
    a = np.linspace(lo[0], hi[0], res)
    b = np.linspace(lo[1], hi[1], res)
    Z = np.zeros((res, res))
    keep = model.get_flat().copy()
    for i, u in enumerate(a):
        for j, v in enumerate(b):
            model.set_flat(final + u * d1 + v * d2)
            Z[j, i] = model.loss(X, y)
    model.set_flat(keep)
    var = (S ** 2) / (S ** 2).sum()
    return dict(a=a, b=b, Z=Z, path=path, var=var[:2])
