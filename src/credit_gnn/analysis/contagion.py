"""Contagion stress test: shock one firm and propagate distress through the graph.

We model distress propagation with the same linear contagion operator that generates the
labels: a firm's stressed PD is its baseline PD plus a neighbour-weighted sum of its
neighbours' distress, iterated to a fixed point (the Katz / Leontief-style cascade used in
financial-network DebtRank analyses). Seeding a highly-central firm produces large
SECOND-ORDER amplification — risk that a firm-by-firm (graph-blind) view would miss.
"""
from __future__ import annotations

import numpy as np

from ..data.synthetic import FirmGraph
from ..data.schemas import StressResult
from .centrality import eigenvector_centrality


def _row_normalise(A: np.ndarray) -> np.ndarray:
    deg = A.sum(axis=1, keepdims=True)
    return A / np.where(deg > 0, deg, 1.0)


def propagate_distress(
    A: np.ndarray,
    base_pd: np.ndarray,
    seed_firm: int,
    *,
    shock: float = 1.0,
    contagion: float = 0.85,
    max_iter: int = 200,
) -> np.ndarray:
    """Fixed-point distress cascade after fully distressing ``seed_firm``.

    d = clip(base + shock*e_seed + contagion * P d, 0, 1), iterated to convergence,
    where P is the row-normalised adjacency. Returns the stressed PD vector.
    """
    P = _row_normalise(A)
    external = base_pd.copy()
    external[seed_firm] = min(1.0, base_pd[seed_firm] + shock)
    d = external.copy()
    for _ in range(max_iter):
        d_new = np.clip(external + contagion * (P @ (d - base_pd)), 0.0, 1.0)
        d_new[seed_firm] = external[seed_firm]
        if np.max(np.abs(d_new - d)) < 1e-9:
            d = d_new
            break
        d = d_new
    return d


def stress_test(
    g: FirmGraph,
    base_pd: np.ndarray,
    seed_firm: int | None = None,
    *,
    shock: float = 1.0,
    contagion: float = 0.85,
) -> tuple[StressResult, np.ndarray]:
    """Run a contagion stress test; if ``seed_firm`` is None, pick the most central firm.

    Returns (StressResult, stressed_pd_vector). ``second_order_amplification`` sums the PD
    increase across all OTHER firms (the network-borne risk the seed firm exports).
    """
    cent = eigenvector_centrality(g.A)
    if seed_firm is None:
        seed_firm = int(np.argmax(cent))
    stressed = propagate_distress(g.A, base_pd, seed_firm, shock=shock, contagion=contagion)
    delta = stressed - base_pd
    others = np.ones(g.n_firms, dtype=bool)
    others[seed_firm] = False
    amplification = float(delta[others].sum())
    frac_affected = float((delta[others] > 0.01).mean())
    direct = int((g.A[seed_firm] > 0).sum())
    return (
        StressResult(
            seed_firm=seed_firm,
            seed_sector=int(g.sector[seed_firm]),
            direct_neighbours=direct,
            second_order_amplification=amplification,
            fraction_affected=frac_affected,
        ),
        stressed,
    )
