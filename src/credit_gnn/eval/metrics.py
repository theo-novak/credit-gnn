"""Binary-classification metrics for default prediction (no sklearn dependence in core)."""
from __future__ import annotations

import numpy as np

from ..data.schemas import ModelScore


def roc_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    """AUC via the Mann-Whitney U statistic (rank-based, ties handled)."""
    y_true = np.asarray(y_true)
    pos = score[y_true == 1]
    neg = score[y_true == 0]
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(score)
    ranks = np.empty(len(score), dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    rank_pos = ranks[y_true == 1].sum()
    auc = (rank_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def brier_score(y_true: np.ndarray, prob: np.ndarray) -> float:
    """Mean squared error between predicted probability and the 0/1 label."""
    return float(np.mean((prob - y_true) ** 2))


def average_precision(y_true: np.ndarray, score: np.ndarray) -> float:
    """Area under the precision-recall curve (step interpolation)."""
    order = np.argsort(-score)
    y = np.asarray(y_true)[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    n_pos = y.sum()
    if n_pos == 0:
        return 0.0
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    # integrate precision over recall increments
    ap = 0.0
    prev_r = 0.0
    for p, r in zip(precision, recall):
        ap += p * (r - prev_r)
        prev_r = r
    return float(ap)


def score_model(label: str, y_true: np.ndarray, prob: np.ndarray) -> ModelScore:
    """Bundle AUC / Brier / accuracy / average-precision into a :class:`ModelScore`."""
    prob = np.clip(prob, 1e-6, 1 - 1e-6)
    pred = (prob >= 0.5).astype(int)
    acc = float((pred == y_true).mean())
    return ModelScore(
        label=label,
        auc=roc_auc(y_true, prob),
        brier=brier_score(y_true, prob),
        accuracy=acc,
        avg_precision=average_precision(y_true, prob),
        n_test=int(len(y_true)),
    )


def roc_curve(y_true: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (fpr, tpr) arrays for plotting an ROC curve."""
    order = np.argsort(-score)
    y = np.asarray(y_true)[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    n_pos = max(y.sum(), 1)
    n_neg = max((1 - y).sum(), 1)
    tpr = np.concatenate([[0.0], tp / n_pos])
    fpr = np.concatenate([[0.0], fp / n_neg])
    return fpr, tpr
