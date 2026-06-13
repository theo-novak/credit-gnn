"""Tabular baselines: gradient-boosted trees and the Altman Z-score.

* :class:`TabularGBM` wraps XGBoost (falls back to sklearn's GradientBoostingClassifier
  if xgboost is unavailable) on node features ALONE — no graph. This is the strong
  baseline the GNN must beat to justify the edges.
* :func:`altman_z_score` maps the synthetic accounting features onto a classic
  Altman-Z-like distress index (a fixed, un-fit linear rule) — the canonical credit
  benchmark. Lower Z => more distress, so we score distress as ``-Z``.
"""
from __future__ import annotations

import numpy as np


class TabularGBM:
    """Gradient-boosted trees on node features only (graph-blind strong baseline)."""

    def __init__(self, n_estimators: int = 200, max_depth: int = 3, seed: int = 42) -> None:
        self.seed = seed
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self._model = None
        self.backend = "none"

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabularGBM":
        try:
            from xgboost import XGBClassifier

            self._model = XGBClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=0.1,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=1.0,
                eval_metric="logloss",
                random_state=self.seed,
                n_jobs=1,
            )
            self.backend = "xgboost"
        except Exception:  # pragma: no cover - exercised only without xgboost
            from sklearn.ensemble import GradientBoostingClassifier

            self._model = GradientBoostingClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=0.1,
                random_state=self.seed,
            )
            self.backend = "sklearn"
        self._model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self._model is not None, "fit first"
        return self._model.predict_proba(X)[:, 1]


# Altman Z'' (1995) style coefficients adapted to our standardised feature proxies.
# Real Z uses working-capital/TA, retained-earnings/TA, EBIT/TA, equity/liabilities,
# sales/TA. Our standardised proxies map: liquidity~WC/TA, profitability~RE/EBIT,
# (-leverage)~equity/liabilities, coverage~interest cover, size~scale. Higher Z = safer.
_ALTMAN_W = {
    "liquidity": 1.2,
    "profitability": 1.4,
    "coverage": 1.0,
    "leverage": -1.6,
    "size": 0.6,
}


def altman_z_score(X: np.ndarray, feat_names: list[str]) -> np.ndarray:
    """Fixed (un-fit) Altman-Z-like safety index from standardised accounting features.

    Returns a Z array; higher = safer. Distress score is ``-Z``.
    """
    z = np.zeros(X.shape[0])
    for name, w in _ALTMAN_W.items():
        if name in feat_names:
            z = z + w * X[:, feat_names.index(name)]
    return z


def altman_distress(X: np.ndarray, feat_names: list[str]) -> np.ndarray:
    """Distress score (higher = riskier) from the Altman-Z baseline, scaled to [0,1]-ish.

    We pass ``-Z`` through a logistic so it reads like a pseudo-probability for AUC/Brier
    (AUC is invariant to monotone transforms; the squashing only matters for Brier).
    """
    z = altman_z_score(X, feat_names)
    s = -z
    s = (s - s.mean()) / (s.std() + 1e-8)
    return 1.0 / (1.0 + np.exp(-s))
