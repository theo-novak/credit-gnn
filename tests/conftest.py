"""Deterministic seed-42 fixtures; fully offline (no network, no real data)."""
import pytest

from credit_gnn.data.synthetic import generate_graph
from credit_gnn.eval.train import run_all


@pytest.fixture(scope="session")
def graph():
    # Small but enough for genuine contagion structure and fast tests.
    return generate_graph(n_firms=240, contagion_strength=0.85, seed=42)


@pytest.fixture(scope="session")
def results(graph):
    # Few epochs for speed; enough to learn the signal.
    return run_all(graph, epochs=120, hidden=24, seed=42)
