"""Graph generator: shapes, symmetry, genuine contagion structure, determinism."""
import numpy as np

from credit_gnn.data.synthetic import generate_graph, graph_stats


def test_graph_shapes_and_symmetry(graph):
    g = graph
    n = g.n_firms
    assert g.X.shape == (n, len(g.feat_names))
    assert g.A.shape == (n, n)
    # symmetric adjacency, zero diagonal
    assert np.allclose(g.A, g.A.T)
    assert np.allclose(np.diag(g.A), 0.0)
    # labels are binary
    assert set(np.unique(g.y).tolist()) <= {0, 1}


def test_node_matrix_includes_sector_onehot(graph):
    M = graph.node_matrix()
    n_sectors = int(graph.sector.max()) + 1
    assert M.shape[1] == len(graph.feat_names) + n_sectors
    # one-hot block sums to 1 per row
    oh = M[:, len(graph.feat_names):]
    assert np.allclose(oh.sum(axis=1), 1.0)


def test_default_rate_reasonable(graph):
    rate = graph.y.mean()
    assert 0.05 < rate < 0.45


def test_contagion_creates_homophily(graph):
    # The whole thesis: distress must cluster on the graph more than chance. The correct
    # null is the homophily expected if labels were assigned independently of edges:
    # P(same label) = p^2 + (1-p)^2 for default prevalence p.
    s = graph_stats(graph)
    p = graph.y.mean()
    random_homophily = p * p + (1 - p) * (1 - p)
    assert s.edge_homophily > random_homophily  # distress clusters along edges
    assert s.neighbour_distress_corr > 0.1  # neighbour distress predicts own default


def test_zero_contagion_kills_neighbour_signal():
    # With contagion turned off, neighbour distress should NOT predict own default —
    # this proves the homophily above genuinely comes from the contagion mechanism.
    g0 = generate_graph(n_firms=240, contagion_strength=0.0, seed=42)
    g1 = generate_graph(n_firms=240, contagion_strength=0.85, seed=42)
    assert graph_stats(g1).neighbour_distress_corr > graph_stats(g0).neighbour_distress_corr


def test_determinism():
    a = generate_graph(n_firms=120, seed=42)
    b = generate_graph(n_firms=120, seed=42)
    assert np.array_equal(a.y, b.y)
    assert np.allclose(a.A, b.A)
