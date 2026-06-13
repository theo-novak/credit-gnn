"""One-off: render the project thumbnail from a real run (dark theme).

Depicts the credit-contagion network: node size = eigenvector centrality, colour =
predicted default probability (Inferno) — the striking visual of the whole project.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_gnn.analysis.centrality import eigenvector_centrality  # noqa: E402
from credit_gnn.data.synthetic import generate_graph  # noqa: E402
from credit_gnn.eval.train import run_all  # noqa: E402
from credit_gnn.report.plots import spring_layout  # noqa: E402


def main():
    g = generate_graph(n_firms=320, contagion_strength=0.85, seed=42)
    res = run_all(g, epochs=400, hidden=32, seed=42)

    pd_pred = np.full(g.n_firms, float(g.y.mean()))
    pd_pred[res["graphsage"].test_idx] = res["graphsage"].prob
    cent = eigenvector_centrality(g.A)
    pos = spring_layout(g.A, iters=90, seed=42)
    sizes = 8 + 230 * (cent / cent.max())

    plt.rcParams.update({
        "figure.facecolor": "#0e1117", "axes.facecolor": "#0e1117",
        "savefig.facecolor": "#0e1117", "text.color": "#d0d3d9",
        "axes.labelcolor": "#d0d3d9", "xtick.color": "#8b8f98",
        "ytick.color": "#8b8f98", "axes.edgecolor": "#30343c",
    })
    fig, ax = plt.subplots(figsize=(5.0, 3.0), dpi=110)
    # edges
    edges = np.argwhere(np.triu(g.A, 1) > 0)
    for i, j in edges:
        ax.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]],
                color="#3a3f4b", lw=0.25, zorder=1)
    sc = ax.scatter(pos[:, 0], pos[:, 1], s=sizes, c=pd_pred, cmap="inferno",
                    edgecolors="#11141a", linewidths=0.3, zorder=2)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("predicted PD", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    ax.set_title("Credit-contagion network: size = centrality, colour = default risk",
                 color="#d0d3d9", fontsize=8.5)
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    out = Path(__file__).resolve().parents[1] / "thumbnail.jpg"
    fig.savefig(out, pil_kwargs={"quality": 90})
    print("wrote", out, "| GraphSAGE AUC=%.3f tabular AUC=%.3f altman AUC=%.3f" % (
        res["graphsage"].score.auc, res["tabular"].score.auc, res["altman"].score.auc))


if __name__ == "__main__":
    main()
