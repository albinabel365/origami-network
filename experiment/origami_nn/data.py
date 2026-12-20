"""Datasets for the origami network.

The main dataset is an opened paper hand fan. It has P flat pleated panels that
radiate from a pivot and alternate up and down like an accordion. The panels are
painted in K colours that repeat, so each colour appears on panels far apart
from each other. The colour is the class.

Each panel is a planar triangle-like strip between two crease rays that leave
the pivot, so the object really is a folded flat sheet in 3D.
"""
from __future__ import annotations

import numpy as np


def crease_rays(panels: int = 6, open_deg: float = 180.0, pleat: float = 0.35) -> np.ndarray:
    """Unit-length crease directions (panels+1, 3), alternating up/down in z."""
    th = np.deg2rad(np.linspace(-open_deg / 2, open_deg / 2, panels + 1))
    z = np.where(np.arange(panels + 1) % 2 == 0, pleat, -pleat)
    return np.stack([np.cos(th), np.sin(th), z], axis=1)


def fan_points(n: int, panels: int = 6, colours: int = 3, open_deg: float = 180.0,
               pleat: float = 0.35, r0: float = 0.25, noise: float = 0.01,
               seed: int = 0):
    """Sample n points on the fan surface.

    Returns X (n,3), y (n,) colour class = panel % colours, panel (n,), and
    the sheet coordinates (r, t), where t in [0,1] is the position across the
    panel. These are handy for drawing the paper later.
    """
    rng = np.random.default_rng(seed)
    U = crease_rays(panels, open_deg, pleat)
    p = rng.integers(0, panels, n)
    t = rng.random(n)
    r = np.sqrt(rng.uniform(r0 ** 2, 1.0, n))  # uniform density over area
    X = r[:, None] * ((1 - t)[:, None] * U[p] + t[:, None] * U[p + 1])
    X = X + noise * rng.standard_normal(X.shape)
    return X, p % colours, p, np.stack([r, t], 1)


def fan_sheet_grid(panels: int = 6, colours: int = 3, open_deg: float = 180.0,
                   pleat: float = 0.35, r0: float = 0.25, nr: int = 60, nt: int = 40):
    """A dense, regular, noise-free grid over the paper, for maps on the sheet."""
    U = crease_rays(panels, open_deg, pleat)
    rs = np.linspace(r0, 1.0, nr)
    ts = (np.arange(nt) + 0.5) / nt
    P, R, T = np.meshgrid(np.arange(panels), rs, ts, indexing="ij")
    P, R, T = P.ravel(), R.ravel(), T.ravel()
    X = R[:, None] * ((1 - T)[:, None] * U[P] + T[:, None] * U[P + 1])
    return X, P % colours, P, np.stack([R, T], 1)


def fan_outline(panels: int = 6, open_deg: float = 180.0, pleat: float = 0.35,
                r0: float = 0.25, m: int = 30):
    """Polylines that draw the paper: crease rays plus inner and outer edges.

    Returns a list of (k,3) arrays. Mapping them through the network shows
    the paper being folded.
    """
    U = crease_rays(panels, open_deg, pleat)
    lines = []
    rr = np.linspace(r0, 1.0, m)
    for i in range(panels + 1):
        lines.append(rr[:, None] * U[i])
    tt = np.linspace(0, 1, m)
    for i in range(panels):
        for r in (r0, 1.0):
            lines.append(r * ((1 - tt)[:, None] * U[i] + tt[:, None] * U[i + 1]))
    return lines


def lattice_lines(lo: np.ndarray, hi: np.ndarray, k: int = 5, m: int = 40):
    """A k x k x k lattice of straight lines filling the box [lo, hi].

    These stand for 'space itself'. They are not data. Pushing them through
    the layers shows how the network bends the whole room, not only the paper.
    """
    lines = []
    g = [np.linspace(lo[d], hi[d], k) for d in range(3)]
    s = [np.linspace(lo[d], hi[d], m) for d in range(3)]
    for a in g[1]:
        for b in g[2]:
            lines.append(np.stack([s[0], np.full(m, a), np.full(m, b)], 1))
    for a in g[0]:
        for b in g[2]:
            lines.append(np.stack([np.full(m, a), s[1], np.full(m, b)], 1))
    for a in g[0]:
        for b in g[1]:
            lines.append(np.stack([np.full(m, a), np.full(m, b), s[2]], 1))
    return lines


def wine_pca3(seed: int = 0, test_frac: float = 0.3):
    """Real data check: the UCI Wine data (13 chemical measurements, 3 cultivars),
    reduced to 3 principal components so the space can be drawn."""
    from sklearn.datasets import load_wine
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split

    d = load_wine()
    Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, test_size=test_frac,
                                          random_state=seed, stratify=d.target)
    sc = StandardScaler().fit(Xtr)
    pca = PCA(3, random_state=seed).fit(sc.transform(Xtr))
    f = lambda A: pca.transform(sc.transform(A))
    return f(Xtr), ytr, f(Xte), yte, pca.explained_variance_ratio_


class Standardizer:
    def __init__(self, X):
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-12

    def __call__(self, X):
        return (X - self.mu) / self.sd
