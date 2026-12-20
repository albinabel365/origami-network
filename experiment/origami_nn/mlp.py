"""A small, fully transparent multilayer perceptron in NumPy.

It has manual backprop, Adam, exact per-point Jacobians and ReLU activation
patterns. Everything the article measures is computed here, in plain sight.
"""
from __future__ import annotations

import numpy as np


def _act(z, kind, leak):
    if kind == "relu":
        return np.maximum(z, 0.0)
    if kind == "leaky":
        return np.where(z > 0, z, leak * z)
    if kind == "tanh":
        return np.tanh(z)
    if kind == "linear":
        return z
    raise ValueError(kind)


def _dact(z, kind, leak):
    if kind == "relu":
        return (z > 0).astype(z.dtype)
    if kind == "leaky":
        return np.where(z > 0, 1.0, leak)
    if kind == "tanh":
        return 1.0 - np.tanh(z) ** 2
    if kind == "linear":
        return np.ones_like(z)
    raise ValueError(kind)


class MLP:
    """dims = [in, h1, ..., hL, n_classes]. Hidden layers use `act`.

    The layer outputs we visualise are the post-activation hidden vectors
    h1..hL ("the paper after each fold").
    """

    def __init__(self, dims, act="relu", seed=0, leak=0.01):
        self.dims, self.act, self.leak = list(dims), act, leak
        rng = np.random.default_rng(seed)
        gain = 2.0 if act in ("relu", "leaky") else 1.0  # He / LeCun init
        self.W = [rng.standard_normal((a, b)) * np.sqrt(gain / a)
                  for a, b in zip(dims[:-1], dims[1:])]
        self.b = [np.zeros(b) for b in dims[1:]]
        # Small positive bias on hidden layers lowers the chance that a
        # 3-wide ReLU layer starts with a unit that is off for every point
        # (a "dead" crease).
        if act == "relu":
            for i in range(len(self.b) - 1):
                self.b[i] += 0.1
        self._m = [np.zeros_like(p) for p in self.params]
        self._v = [np.zeros_like(p) for p in self.params]
        self._t = 0

    # ---------------------------------------------------------------- params
    @property
    def params(self):
        return self.W + self.b

    def get_flat(self):
        return np.concatenate([p.ravel() for p in self.params])

    def set_flat(self, v):
        i = 0
        for p in self.params:
            p[...] = v[i:i + p.size].reshape(p.shape)
            i += p.size

    # --------------------------------------------------------------- forward
    def forward(self, X):
        """Returns (hs, zs): hs = [X, h1, ..., hL, logits], zs = pre-activations."""
        hs, zs = [X], []
        L = len(self.W)
        for i in range(L):
            z = hs[-1] @ self.W[i] + self.b[i]
            zs.append(z)
            hs.append(z if i == L - 1 else _act(z, self.act, self.leak))
        return hs, zs

    def logits(self, X):
        return self.forward(X)[0][-1]

    def predict(self, X):
        return self.logits(X).argmax(1)

    @staticmethod
    def softmax(z):
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def loss(self, X, y):
        p = self.softmax(self.logits(X))
        return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())

    # -------------------------------------------------------------- training
    def grads(self, X, y):
        hs, zs = self.forward(X)
        K = self.dims[-1]
        p = self.softmax(hs[-1])
        g = (p - np.eye(K)[y]) / len(X)
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i] = hs[i].T @ g
            gb[i] = g.sum(0)
            if i > 0:
                g = (g @ self.W[i].T) * _dact(zs[i - 1], self.act, self.leak)
        loss = float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())
        return gW + gb, loss

    def adam_step(self, X, y, lr=0.01, b1=0.9, b2=0.999, eps=1e-8):
        G, loss = self.grads(X, y)
        self._t += 1
        for j, (p, g) in enumerate(zip(self.params, G)):
            self._m[j] = b1 * self._m[j] + (1 - b1) * g
            self._v[j] = b2 * self._v[j] + (1 - b2) * g * g
            mh = self._m[j] / (1 - b1 ** self._t)
            vh = self._v[j] / (1 - b2 ** self._t)
            p -= lr * mh / (np.sqrt(vh) + eps)
        return loss, G

    # -------------------------------------------------------------- geometry
    def patterns(self, X):
        """Boolean ReLU on/off pattern of every hidden unit, (n, sum hidden)."""
        _, zs = self.forward(X)
        return np.concatenate([z > 0 for z in zs[:-1]], axis=1)

    def layer_jacobians(self, X):
        """Per-point Jacobian of each hidden layer w.r.t. the *input*.

        Returns a list over hidden layers of arrays (n, width, in_dim). For
        ReLU these are piecewise constant: within one region of the crease
        pattern the network is exactly a linear map.
        """
        _, zs = self.forward(X)
        n, d = X.shape
        J = np.broadcast_to(np.eye(d), (n, d, d)).copy()  # dX/dX
        out = []
        for i in range(len(self.W) - 1):
            J = np.einsum("kj,nkd->njd", self.W[i], J)  # dz_i/dX
            J = J * _dact(zs[i], self.act, self.leak)[:, :, None]  # dh_i/dX
            out.append(J)
        return out

    def step_jacobians(self, X):
        """Per-point Jacobian of each single layer map h_{i-1} -> h_i."""
        _, zs = self.forward(X)
        return [self.W[i].T[None] * _dact(zs[i], self.act, self.leak)[:, :, None]
                for i in range(len(self.W) - 1)]

    def input_gradient(self, X, y):
        """d(loss)/dX per point: how hard a small push on the paper moves the loss."""
        hs, zs = self.forward(X)
        K = self.dims[-1]
        g = self.softmax(hs[-1]) - np.eye(K)[y]
        for i in reversed(range(len(self.W))):
            g = g @ self.W[i].T
            if i > 0:
                g = g * _dact(zs[i - 1], self.act, self.leak)
        return g

    def output_jacobian(self, X):
        """d(softmax probabilities)/dX, (n, K, in_dim): the sensitivity map."""
        hs, zs = self.forward(X)
        p = self.softmax(hs[-1])
        Jz = self.layer_jacobians(X)[-1] if len(self.W) > 1 else None
        Jlog = np.einsum("kc,nkd->ncd", self.W[-1], Jz)
        # dp/dz = diag(p) - p p^T
        dpdz = p[:, :, None] * (np.eye(p.shape[1])[None] - p[:, None, :])
        return np.einsum("nck,nkd->ncd", dpdz, Jlog)

    def dead_units(self, X):
        """Count of hidden units that are off for every point (per layer)."""
        _, zs = self.forward(X)
        return [int(((z > 0).sum(0) == 0).sum()) for z in zs[:-1]]
