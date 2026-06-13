"""Metric correctness: AUC, Brier, average precision, ROC curve."""
import numpy as np

from credit_gnn.eval.metrics import (
    average_precision,
    brier_score,
    roc_auc,
    roc_curve,
    score_model,
)


def test_perfect_separation_auc_one():
    y = np.array([0, 0, 1, 1])
    score = np.array([0.1, 0.2, 0.8, 0.9])
    assert roc_auc(y, score) == 1.0


def test_reversed_score_auc_zero():
    y = np.array([0, 0, 1, 1])
    score = np.array([0.9, 0.8, 0.2, 0.1])
    assert roc_auc(y, score) == 0.0


def test_auc_matches_sklearn():
    rng = np.random.default_rng(42)
    y = (rng.random(200) < 0.3).astype(int)
    score = 0.5 * y + rng.random(200)
    from sklearn.metrics import roc_auc_score
    assert abs(roc_auc(y, score) - roc_auc_score(y, score)) < 1e-9


def test_brier_bounds():
    y = np.array([0, 1, 1, 0])
    assert brier_score(y, y.astype(float)) == 0.0
    assert abs(brier_score(y, 1 - y.astype(float)) - 1.0) < 1e-9


def test_average_precision_ranges():
    y = np.array([0, 1, 0, 1, 1])
    score = np.array([0.1, 0.9, 0.2, 0.8, 0.7])
    ap = average_precision(y, score)
    assert 0.0 <= ap <= 1.0
    assert ap > y.mean()  # a good ranking beats the prevalence baseline


def test_roc_curve_monotone():
    rng = np.random.default_rng(0)
    y = (rng.random(100) < 0.4).astype(int)
    score = 0.4 * y + rng.random(100)
    fpr, tpr = roc_curve(y, score)
    assert np.all(np.diff(fpr) >= -1e-9)
    assert np.all(np.diff(tpr) >= -1e-9)


def test_score_model_bundle():
    y = np.array([0, 1, 0, 1])
    prob = np.array([0.2, 0.7, 0.3, 0.9])
    s = score_model("x", y, prob)
    assert s.n_test == 4
    assert 0.0 <= s.auc <= 1.0
