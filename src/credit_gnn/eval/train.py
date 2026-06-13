"""Train the three models on a firm graph with a stratified train/test NODE split.

Node classification here is *transductive*: the GNN sees the whole graph topology and all
node features during message passing, but the loss and all metrics are computed only on
labelled training nodes (loss) and held-out test nodes (metrics). The tabular GBM and the
Altman-Z baseline see node features ONLY (graph-blind), trained/evaluated on the same
node split for a clean head-to-head.

The single entry point ``run_all`` returns OOS probabilities and :class:`ModelScore`s for
the tabular baseline, GraphSAGE, GAT and Altman-Z so the CLI / dashboard can compare them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from ..data.synthetic import FirmGraph
from ..models.gnn import build_gnn, normalise_adj
from ..models.tabular import TabularGBM, altman_distress
from .metrics import ModelScore, score_model


@dataclass
class ModelResult:
    label: str
    score: ModelScore
    prob: np.ndarray  # test-node probabilities
    test_idx: np.ndarray
    loss_curve: list[float]


def stratified_node_split(
    y: np.ndarray, train_frac: float = 0.6, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified train/test node indices (preserve the rare default class)."""
    rng = np.random.default_rng(seed)
    train, test = [], []
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        cut = int(len(idx) * train_frac)
        train.extend(idx[:cut].tolist())
        test.extend(idx[cut:].tolist())
    return np.sort(np.array(train)), np.sort(np.array(test))


def train_gnn(
    kind: str,
    g: FirmGraph,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    epochs: int = 200,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
    hidden: int = 32,
    dropout: float = 0.3,
    seed: int = 42,
) -> tuple[np.ndarray, list[float]]:
    """Train a GNN transductively; return (test_node_probabilities, loss_curve)."""
    torch.manual_seed(seed)
    X = torch.tensor(g.node_matrix(), dtype=torch.float32)
    A = torch.tensor(g.A, dtype=torch.float32)
    y = torch.tensor(g.y, dtype=torch.float32)
    tr = torch.tensor(train_idx, dtype=torch.long)

    model = build_gnn(kind, X.shape[1], hidden=hidden, dropout=dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # class-weighted BCE (defaults are rare)
    pos = float(g.y[train_idx].sum())
    neg = float(len(train_idx) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    if kind.lower() == "gat":
        prop = A  # GAT masks on the raw adjacency
    else:
        prop = normalise_adj(A, add_self_loops=False)
        # row-normalise for the mean aggregator
        deg = prop.sum(1, keepdim=True)
        prop = prop / torch.clamp(deg, min=1e-8)

    losses: list[float] = []
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(X, prop)
        loss = loss_fn(logits[tr], y[tr])
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(X, prop)).numpy()
    return prob[test_idx], losses


def run_all(
    g: FirmGraph,
    *,
    train_frac: float = 0.6,
    epochs: int = 200,
    hidden: int = 32,
    seed: int = 42,
) -> dict[str, ModelResult]:
    """Train tabular GBM, GraphSAGE, GAT and the Altman-Z baseline; return all results."""
    tr, te = stratified_node_split(g.y, train_frac=train_frac, seed=seed)
    y_te = g.y[te]
    Xnode = g.node_matrix()
    results: dict[str, ModelResult] = {}

    # Altman-Z baseline (graph-blind, un-fit closed-form rule).
    z_prob = altman_distress(g.X, g.feat_names)[te]
    results["altman"] = ModelResult(
        "Altman-Z", score_model("Altman-Z", y_te, z_prob), z_prob, te, []
    )

    # Tabular GBM on node features only (graph-blind, strong baseline).
    gbm = TabularGBM(seed=seed).fit(Xnode[tr], g.y[tr])
    gbm_prob = gbm.predict_proba(Xnode[te])
    results["tabular"] = ModelResult(
        f"Tabular GBM ({gbm.backend})",
        score_model("Tabular GBM", y_te, gbm_prob), gbm_prob, te, []
    )

    # GraphSAGE.
    sage_prob, sage_loss = train_gnn("graphsage", g, tr, te, epochs=epochs,
                                     hidden=hidden, lr=0.01, seed=seed)
    results["graphsage"] = ModelResult(
        "GraphSAGE", score_model("GraphSAGE", y_te, sage_prob), sage_prob, te, sage_loss
    )

    # GAT (lower LR + slightly more regularisation: attention is higher-variance).
    gat_prob, gat_loss = train_gnn("gat", g, tr, te, epochs=epochs,
                                   hidden=hidden, lr=0.005, dropout=0.4, seed=seed)
    results["gat"] = ModelResult(
        "GAT", score_model("GAT", y_te, gat_prob), gat_prob, te, gat_loss
    )

    return results
