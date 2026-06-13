"""Network centrality and a graph-permutation significance test.

* :func:`eigenvector_centrality` — power-iteration eigenvector centrality (node influence).
* :func:`degree_centrality`, :func:`pagerank` — supporting measures.
* :func:`edge_permutation_test` — the honest significance check: does GraphSAGE's edge over
  the tabular model survive randomising the graph? We re-train GraphSAGE on DEGREE-PRESERVING
  edge-shuffled graphs (node features and labels fixed). If the real-graph AUC sits in the
  tail of the shuffled-graph AUC distribution, the lift is genuinely from topology, not from
  the GNN's extra parameters.
"""
from __future__ import annotations

import numpy as np

from ..data.synthetic import FirmGraph
from ..eval.metrics import roc_auc
from ..eval.train import stratified_node_split, train_gnn


def eigenvector_centrality(A: np.ndarray, iters: int = 200, tol: float = 1e-9) -> np.ndarray:
    """Power-iteration eigenvector centrality (normalised to sum 1)."""
    n = A.shape[0]
    x = np.ones(n) / n
    for _ in range(iters):
        x_new = A @ x
        norm = np.linalg.norm(x_new)
        if norm < 1e-12:
            break
        x_new = x_new / norm
        if np.linalg.norm(x_new - x) < tol:
            x = x_new
            break
        x = x_new
    x = np.abs(x)
    return x / max(x.sum(), 1e-12)


def degree_centrality(A: np.ndarray) -> np.ndarray:
    deg = (A > 0).sum(axis=1).astype(np.float64)
    return deg / max(deg.sum(), 1.0)


def pagerank(A: np.ndarray, damping: float = 0.85, iters: int = 200) -> np.ndarray:
    """PageRank on the symmetric adjacency (teleport handles dangling nodes)."""
    n = A.shape[0]
    deg = A.sum(axis=1, keepdims=True)
    P = np.where(deg > 0, A / np.where(deg > 0, deg, 1.0), 1.0 / n)
    r = np.ones(n) / n
    for _ in range(iters):
        r = (1 - damping) / n + damping * (P.T @ r)
    return r / r.sum()


def _shuffle_edges(A: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Degree-preserving double-edge swap on the symmetric adjacency."""
    iu = np.triu_indices(A.shape[0], k=1)
    edges = [(i, j, A[i, j]) for i, j in zip(*iu) if A[i, j] > 0]
    n_swaps = len(edges) * 5
    for _ in range(n_swaps):
        if len(edges) < 2:
            break
        a, b = rng.integers(0, len(edges), size=2)
        if a == b:
            continue
        i1, j1, w1 = edges[a]
        i2, j2, w2 = edges[b]
        # swap endpoints: (i1,j2) and (i2,j1) — preserves degree
        if len({i1, j1, i2, j2}) < 4:
            continue
        edges[a] = (i1, j2, w1)
        edges[b] = (i2, j1, w2)
    B = np.zeros_like(A)
    for i, j, w in edges:
        B[i, j] += w
        B[j, i] += w
    return B


def edge_permutation_test(
    g: FirmGraph,
    *,
    n_perm: int = 25,
    epochs: int = 250,
    hidden: int = 32,
    seed: int = 42,
) -> dict[str, float]:
    """Permutation test: is GraphSAGE's real-graph AUC beyond the edge-shuffled null?

    Returns {real_auc, null_mean, null_std, p_value}. ``p_value`` is the fraction of
    shuffled graphs whose AUC >= the real-graph AUC (one-sided).
    """
    tr, te = stratified_node_split(g.y, seed=seed)
    y_te = g.y[te]

    real_prob, _ = train_gnn("graphsage", g, tr, te, epochs=epochs, hidden=hidden, seed=seed)
    real_auc = roc_auc(y_te, real_prob)

    rng = np.random.default_rng(seed)
    null_aucs = []
    for p in range(n_perm):
        A_sh = _shuffle_edges(g.A, rng)
        g_sh = FirmGraph(
            X=g.X, sector=g.sector, A=A_sh, y=g.y, pd_true=g.pd_true,
            latent_distress=g.latent_distress, feat_names=g.feat_names,
            sector_names=g.sector_names,
        )
        prob, _ = train_gnn("graphsage", g_sh, tr, te, epochs=epochs, hidden=hidden,
                            seed=seed + p + 1)
        null_aucs.append(roc_auc(y_te, prob))
    null = np.array(null_aucs)
    p_value = float((null >= real_auc).mean())
    return {
        "real_auc": float(real_auc),
        "null_mean": float(null.mean()),
        "null_std": float(null.std()),
        "p_value": p_value,
    }
