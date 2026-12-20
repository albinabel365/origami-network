"""Use the same recorder and renderers with any PyTorch nn.Sequential.

    import torch.nn as nn
    from origami_nn.torch_adapter import TorchNet
    net = TorchNet(nn.Sequential(nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, 3), nn.ReLU(),
                                 nn.Linear(3, 3)), lr=0.01)
    model, snaps, params = train_and_record(None, data, model=net, ...)

The output of every activation module counts as a "layer" to draw. Layers
wider than 3 are drawn through a PCA projection, and the renderer labels
them as such.
"""
from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:  # the NumPy core does not need torch
    torch = None

_ACTS = ("ReLU", "LeakyReLU", "GELU", "Tanh", "Sigmoid", "ELU", "SiLU", "Softplus")


class TorchNet:
    def __init__(self, seq: "nn.Sequential", lr: float = 0.01):
        assert torch is not None, "pip install torch"
        self.net = seq.double()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        lin = [m for m in seq if isinstance(m, nn.Linear)]
        self.dims = [lin[0].in_features] + [m.out_features for m in lin]
        self.act = "torch"

    # forward returning the same structure as MLP.forward
    def _run(self, X):
        h = torch.as_tensor(X, dtype=torch.float64)
        hs, zs = [h], []
        for m in self.net:
            if type(m).__name__ in _ACTS:
                zs.append(h)
                h = m(h)
                hs.append(h)
            else:
                h = m(h)
        hs.append(h)
        return hs, zs

    def forward(self, X):
        with torch.no_grad():
            hs, zs = self._run(X)
        hs = [h.numpy() for h in hs]
        zs = [z.numpy() for z in zs] + [hs[-1]]
        return hs, zs

    def logits(self, X):
        return self.forward(X)[0][-1]

    def predict(self, X):
        return self.logits(X).argmax(1)

    def loss(self, X, y):
        with torch.no_grad():
            out = self.net(torch.as_tensor(X, dtype=torch.float64))
            return float(nn.functional.cross_entropy(out, torch.as_tensor(y)))

    def adam_step(self, X, y, lr=None):
        self.opt.zero_grad()
        out = self.net(torch.as_tensor(X, dtype=torch.float64))
        l = nn.functional.cross_entropy(out, torch.as_tensor(y))
        l.backward()
        self.opt.step()
        return float(l), None

    def patterns(self, X):
        _, zs = self.forward(X)
        return np.concatenate([z > 0 for z in zs[:-1]], axis=1)

    def dead_units(self, X):
        _, zs = self.forward(X)
        return [int(((z > 0).sum(0) == 0).sum()) for z in zs[:-1]]

    def layer_jacobians(self, X):
        from torch.func import jacrev, vmap
        Xt = torch.as_tensor(X, dtype=torch.float64)
        n_layers = len(self.forward(X[:1])[1]) - 1
        out = []
        for k in range(n_layers):
            f = lambda x, k=k: self._run(x[None])[0][k + 1][0]
            out.append(vmap(jacrev(f))(Xt).detach().numpy())
        return out

    def get_flat(self):
        return torch.cat([p.detach().flatten() for p in self.net.parameters()]).numpy()

    def set_flat(self, v):
        i = 0
        with torch.no_grad():
            for p in self.net.parameters():
                p.copy_(torch.as_tensor(v[i:i + p.numel()]).view_as(p))
                i += p.numel()
