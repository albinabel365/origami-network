"""origami_nn: watch a neural network fold space while it learns.

data.py           datasets (paper hand fan, UCI Wine PCA-3, lattice lines)
mlp.py            transparent NumPy MLP: backprop, Adam, Jacobians, ReLU patterns
recorder.py       training with snapshots, crease and fold statistics, loss landscape
render.py         film strips, GIFs, crease maps, cliff maps, metric curves
viewer.py         interactive HTML viewer (plotly) to rotate and scrub through training
torch_adapter.py  plug in any torch nn.Sequential
"""
