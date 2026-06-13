"""Back-test a credit-spread-widening signal from model PDs vs the Altman-Z baseline.

Economic test: a higher predicted default probability should forecast a WIDENING credit
spread (the bond/CDS cheapening). We form a cross-sectional long-short book — short
(buy protection on) the top-decile PD names, long (sell protection on) the bottom decile —
and measure how much realised spread-widening it captures over the holding period. The
realised spread change is a noisy monotone function of the firm's ground-truth PD plus
idiosyncratic noise, so a better PD ranking earns more.

We report rank IC (Spearman) of the score vs the realised spread change and the
top-minus-bottom-decile spread capture in basis points, head-to-head: GNN vs Altman-Z.
"""
from __future__ import annotations

import numpy as np

from ..data.schemas import BacktestStats


def realised_spread_change(
    pd_true: np.ndarray, rng: np.random.Generator, *, scale_bps: float = 400.0,
    noise_bps: float = 120.0
) -> np.ndarray:
    """Realised 12-month credit-spread change (bps) — monotone in true PD plus noise."""
    centred = pd_true - pd_true.mean()
    return scale_bps * centred + rng.normal(0.0, noise_bps, size=len(pd_true))


def _spearman_ic(score: np.ndarray, target: np.ndarray) -> float:
    if len(score) < 3:
        return 0.0
    rs = np.argsort(np.argsort(score))
    rt = np.argsort(np.argsort(target))
    if np.std(rs) == 0 or np.std(rt) == 0:
        return 0.0
    return float(np.corrcoef(rs, rt)[0, 1])


def backtest_signal(
    label: str,
    score: np.ndarray,
    realised_change: np.ndarray,
    *,
    decile: float = 0.2,
    baseline_ic: float | None = None,
) -> BacktestStats:
    """Long-short decile book on ``score`` vs the realised spread change.

    Short the top-``decile`` (riskiest) names, long the bottom decile; capture = mean
    realised widening of shorts minus mean widening of longs (positive is good).
    """
    n = len(score)
    order = np.argsort(-score)  # most-risky first
    k = max(1, int(n * decile))
    short_idx = order[:k]
    long_idx = order[-k:]
    capture = float(realised_change[short_idx].mean() - realised_change[long_idx].mean())
    ic = _spearman_ic(score, realised_change)
    # hit rate: fraction of the (short, long) pairs ordered correctly
    pairs = min(k, len(long_idx))
    hits = (realised_change[short_idx[:pairs]] > realised_change[long_idx[:pairs]]).mean()
    beats = bool(ic > baseline_ic) if baseline_ic is not None else False
    return BacktestStats(
        label=label,
        n_positions=2 * k,
        mean_signal_ic=ic,
        long_short_bps=capture,
        hit_rate=float(hits),
        beats_baseline=beats,
    )
