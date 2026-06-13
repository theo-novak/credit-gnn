"""Plotly (template='plotly_dark') figures for the credit-GNN project."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from ..analysis.centrality import eigenvector_centrality

PALETTE = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3"]


def spring_layout(A: np.ndarray, iters: int = 80, seed: int = 42) -> np.ndarray:
    """Tiny Fruchterman-Reingold force-directed layout (pure numpy)."""
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    pos = rng.normal(0.0, 1.0, size=(n, 2))
    k = 1.0 / np.sqrt(n)
    edges = np.argwhere(np.triu(A, 1) > 0)
    for it in range(iters):
        disp = np.zeros((n, 2))
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(diff, axis=2) + 1e-6
        rep = (k * k) / dist
        np.fill_diagonal(rep, 0.0)
        disp += (diff / dist[:, :, None] * rep[:, :, None]).sum(axis=1)
        for i, j in edges:
            d = pos[i] - pos[j]
            dd = np.linalg.norm(d) + 1e-6
            f = (dd * dd) / k * (d / dd)
            disp[i] -= f
            disp[j] += f
        t = 0.1 * (1 - it / iters)
        ln = np.linalg.norm(disp, axis=1, keepdims=True) + 1e-9
        pos += disp / ln * np.minimum(ln, t)
    return pos


def network_figure(A, sector, pd_pred, title="Corporate credit network") -> go.Figure:
    """Force-directed firm graph: node size = eigenvector centrality, colour = predicted PD."""
    pos = spring_layout(A)
    cent = eigenvector_centrality(A)
    sizes = 6 + 60 * (cent / max(cent.max(), 1e-9))
    edges = np.argwhere(np.triu(A, 1) > 0)
    ex, ey = [], []
    for i, j in edges:
        ex += [pos[i, 0], pos[j, 0], None]
        ey += [pos[i, 1], pos[j, 1], None]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines",
                             line=dict(width=0.4, color="rgba(150,150,160,0.25)"),
                             hoverinfo="none", showlegend=False))
    fig.add_trace(go.Scatter(
        x=pos[:, 0], y=pos[:, 1], mode="markers",
        marker=dict(size=sizes, color=pd_pred, colorscale="Inferno", showscale=True,
                    colorbar=dict(title="pred PD"), line=dict(width=0.5, color="#222")),
        text=[f"sector {s} | PD={p:.2f} | cent={c:.3f}"
              for s, p, c in zip(sector, pd_pred, cent)],
        hoverinfo="text", showlegend=False))
    fig.update_layout(template="plotly_dark", height=520, title=title,
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig


def roc_figure(curves: dict[str, tuple[np.ndarray, np.ndarray, float]]) -> go.Figure:
    """ROC curves for several models: name -> (fpr, tpr, auc)."""
    fig = go.Figure()
    for i, (name, (fpr, tpr, auc)) in enumerate(curves.items()):
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                 name=f"{name} (AUC={auc:.3f})",
                                 line=dict(color=PALETTE[i % len(PALETTE)], width=2)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="chance",
                             line=dict(color="#888", dash="dot", width=1)))
    fig.update_layout(template="plotly_dark", height=420,
                      title="ROC: 12-month credit-distress prediction",
                      xaxis_title="False positive rate", yaxis_title="True positive rate",
                      legend=dict(orientation="h", y=1.15))
    return fig


def metric_bars(scores: dict[str, float], title: str, ytitle: str) -> go.Figure:
    """Generic grouped/simple bar of a metric per model."""
    names = list(scores.keys())
    vals = list(scores.values())
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=PALETTE[: len(names)]))
    fig.update_layout(template="plotly_dark", height=360, title=title, yaxis_title=ytitle)
    return fig
