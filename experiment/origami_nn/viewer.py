"""Interactive HTML viewer: rotate every layer in 3D and scrub through training.

    from origami_nn.viewer import write_viewer
    write_viewer(snaps, y_show, "viewer.html")
"""
from __future__ import annotations

import numpy as np

from .render import CLS, INK, BG, to3, layer_names

SYMBOLS = ["circle", "diamond", "square"]


def write_viewer(snaps, y, path, title="The origami network: scrub through training"):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    nL = len(snaps[0]["show"]) - 1
    names = layer_names(nL - 1)
    fig = make_subplots(rows=1, cols=nL, specs=[[{"type": "scene"}] * nL],
                        subplot_titles=[n.replace("\n", " ") for n in names],
                        horizontal_spacing=0.0)
    K = int(y.max()) + 1

    def traces(s):
        out = []
        for i in range(nL):
            P, _ = to3(s["show"][i])
            for k in range(K):
                m = y == k
                out.append(go.Scatter3d(
                    x=P[m, 0], y=P[m, 1], z=P[m, 2], mode="markers",
                    marker=dict(size=2.5, color=CLS[k], symbol=SYMBOLS[k]),
                    name=f"colour {'ABC'[k]}", showlegend=(i == 0), legendgroup=str(k)))
            seg = []
            for o in s["outline"][i]:
                Q = to3(o)[0]
                seg.append(Q)
                seg.append(np.full((1, 3), np.nan))
            Q = np.concatenate(seg)
            out.append(go.Scatter3d(x=Q[:, 0], y=Q[:, 1], z=Q[:, 2], mode="lines",
                                    line=dict(color=INK, width=2), showlegend=False,
                                    hoverinfo="skip"))
        return out

    per = K + 1
    for j, t in enumerate(traces(snaps[0])):
        fig.add_trace(t, row=1, col=j // per + 1)
    frames = [go.Frame(data=traces(s), name=str(s["step"])) for s in snaps]
    fig.frames = frames
    steps = [dict(method="animate", label=str(s["step"]),
                  args=[[str(s["step"])], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
             for s in snaps]
    fig.update_layout(
        title=title, paper_bgcolor=BG, font=dict(color=INK), height=520,
        sliders=[dict(steps=steps, currentvalue=dict(prefix="training step "), pad=dict(t=30))],
        updatemenus=[dict(type="buttons", x=0.0, y=0.0, buttons=[
            dict(label="▶ play", method="animate",
                 args=[None, dict(frame=dict(duration=250, redraw=True), fromcurrent=True)])])],
    )
    for i in range(nL):
        key = "scene" if i == 0 else f"scene{i + 1}"
        fig.layout[key].update(aspectmode="data", xaxis=dict(showticklabels=False, title=""),
                               yaxis=dict(showticklabels=False, title=""),
                               zaxis=dict(showticklabels=False, title=""))
    fig.write_html(path, include_plotlyjs="cdn", auto_play=False)
