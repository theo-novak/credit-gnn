"""Centrality, contagion stress test, and the edge-permutation significance test."""
import numpy as np

from credit_gnn.analysis.centrality import (
    edge_permutation_test,
    eigenvector_centrality,
    pagerank,
)
from credit_gnn.analysis.contagion import propagate_distress, stress_test


def test_eigenvector_centrality_normalised(graph):
    c = eigenvector_centrality(graph.A)
    assert c.shape == (graph.n_firms,)
    assert np.all(c >= 0)
    assert abs(c.sum() - 1.0) < 1e-6


def test_centrality_tracks_degree(graph):
    # Eigenvector centrality should correlate positively with raw degree.
    c = eigenvector_centrality(graph.A)
    deg = graph.degree()
    assert np.corrcoef(c, deg)[0, 1] > 0.4


def test_pagerank_sums_to_one(graph):
    r = pagerank(graph.A)
    assert abs(r.sum() - 1.0) < 1e-6


def test_stress_central_firm_amplifies(graph):
    # Shocking the most-central firm produces more amplification than a random low-degree
    # firm — second-order contagion is real and central nodes export more risk.
    sr_central, _ = stress_test(graph, graph.pd_true)
    low = int(np.argmin(graph.degree()))
    sr_low, _ = stress_test(graph, graph.pd_true, seed_firm=low)
    assert sr_central.second_order_amplification > sr_low.second_order_amplification
    assert sr_central.second_order_amplification > 0


def test_propagation_monotone_in_contagion(graph):
    base = graph.pd_true
    seed_firm = int(np.argmax(graph.degree()))
    d_low = propagate_distress(graph.A, base, seed_firm, contagion=0.3)
    d_high = propagate_distress(graph.A, base, seed_firm, contagion=0.9)
    others = np.ones(graph.n_firms, bool)
    others[seed_firm] = False
    assert (d_high - base)[others].sum() > (d_low - base)[others].sum()


def test_permutation_test_real_beats_shuffled():
    # The honest significance check: real topology must beat degree-preserving shuffles.
    # Uses a slightly larger graph + more epochs so the (noisy) AUCs are well-separated.
    from credit_gnn.data.synthetic import generate_graph
    g = generate_graph(n_firms=400, contagion_strength=0.9, seed=42)
    r = edge_permutation_test(g, n_perm=8, epochs=250, hidden=32, seed=42)
    assert r["real_auc"] > r["null_mean"]  # real graph carries the signal
    assert 0.0 <= r["p_value"] <= 1.0
