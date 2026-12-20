# The Origami Network

Watch a small ReLU network fold space until a folded paper fan can be sorted by flat cuts.
This is the code behind the Medium article *"The Network That Learned Origami: Visualizing How ReLU Layers Fold Space"*.

![folding](diagrams/11_folding.gif)

## What is here

| Path | What it does |
|---|---|
| `experiment/origami_nn/` | The tool. It records how **any MLP** bends space while it trains. |
| `experiment/PROTOCOL.md` | Predictions written before the main run, with notes on what changed afterwards |
| `experiment/sweep.py` | 6 model families × up to 20 seeds, final metrics (about 5 min on 8 CPU cores) |
| `experiment/main.py` | Records the displayed seed frame by frame and draws every figure (about 5 min) |
| `experiment/concepts.py` | The 2D concept diagrams (ReLU presses, two ReLUs fold, fold-then-cut) |
| `experiment/fig_one_cut.py` | Figure 04: the no-bend network's three flat cuts on the fan, and where they are right or wrong (also run by main.py) |
| `experiment/results/` | `sweep.json` (every seed, with final weights) and `summary.json` (all reported numbers and the prediction verdicts) |
| `viewer.html` | Interactive: rotate every layer in 3D and scrub through training |

## Run it

```bash
pip install numpy matplotlib scikit-learn plotly pillow
cd experiment
python sweep.py 8        # 8 worker processes
python main.py
python concepts.py
```

## Use the tool on your own network

```python
from origami_nn.mlp import MLP
from origami_nn.recorder import train_and_record
from origami_nn import render
from origami_nn.viewer import write_viewer

data = dict(Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)   # standardised, 2D or 3D inputs
model, snaps, params = train_and_record([3, 8, 8, 3, n_classes], data, steps=3000,
                                        extras=dict(Xshow=Xte[:600]))
render.training_film(snaps, yte[:600], "film.png")        # last hidden layer across training
render.fold_gif(snaps, yte[:600], "folding.gif")          # every layer, animated
write_viewer(snaps, yte[:600], "viewer.html")             # rotate and scrub
```

Hidden layers that are 3 units wide are drawn exactly. Wider layers are drawn through PCA and labelled "(PCA view)".
For PyTorch, wrap any `nn.Sequential` in `origami_nn.torch_adapter.TorchNet` and pass it as `model=`.

Each snapshot records test accuracy, macro and per-class precision and recall, the confusion matrix, dead-unit counts, the number of flat pieces (linear regions) on a probe set, and Jacobian statistics.

## Honest limits
- The fan is synthetic. The real-data check (UCI Wine, reduced to 3 principal components) is small: 54 test samples.
- The pure 3-wide network folds the fan in only 12 of 20 random starts. The figures show the lowest-numbered seed that succeeded, a rule fixed before any picture was drawn, and a gallery shows all 20.
- Two predictions (P7, P8) and half of P10 failed. See `experiment/PROTOCOL.md` and `results/summary.json`.

## References
- Montúfar, Pascanu, Cho, Bengio (2014). *On the Number of Linear Regions of Deep Neural Networks.* NeurIPS. arXiv:1402.1869
- Raghu, Poole, Kleinberg, Ganguli, Sohl-Dickstein (2017). *On the Expressive Power of Deep Neural Networks.* ICML. arXiv:1606.05336
- Hanin & Rolnick (2019). *Complexity of Linear Regions in Deep Networks.* ICML. arXiv:1901.09983
- Lewandowski, Eghbalzadeh, Heinzl, Pisoni, Moser (2025). *On Space Folds of ReLU Neural Networks.* arXiv:2502.09954
- Liu, Caglar, Peterson, Kirby (2023). *Integrating geometries of ReLU feedforward neural networks.* Frontiers in Big Data 6. doi:10.3389/fdata.2023.1274831
- Li, Xu, Taylor, Studer, Goldstein (2018). *Visualizing the Loss Landscape of Neural Nets.* NeurIPS. arXiv:1712.09913
- Olah (2014). *Neural Networks, Manifolds, and Topology.* colah.github.io
- He, Zhang, Ren, Sun (2016). *Deep Residual Learning for Image Recognition.* CVPR. arXiv:1512.03385
- Dua & Graff. *UCI Machine Learning Repository: Wine data set.*
