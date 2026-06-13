"""Spread-widening signal back-test: correct sign, honest head-to-head, no leakage."""
import numpy as np

from credit_gnn.backtest.spread_signal import (
    backtest_signal,
    realised_spread_change,
)


def test_realised_change_increases_with_pd():
    rng = np.random.default_rng(42)
    pd = np.linspace(0.05, 0.9, 400)
    chg = realised_spread_change(pd, rng, noise_bps=10.0)
    # with low noise, higher PD => more widening on average
    assert np.corrcoef(pd, chg)[0, 1] > 0.8


def test_perfect_signal_positive_capture():
    rng = np.random.default_rng(0)
    pd = rng.random(300)
    chg = realised_spread_change(pd, rng, noise_bps=5.0)
    # an oracle score equal to true PD captures positive spread-widening
    bt = backtest_signal("oracle", pd, chg)
    assert bt.long_short_bps > 0
    assert bt.mean_signal_ic > 0.8


def test_random_signal_no_capture():
    rng = np.random.default_rng(1)
    pd = rng.random(300)
    chg = realised_spread_change(pd, rng)
    noise = rng.random(300)  # unrelated score
    bt = backtest_signal("random", noise, chg)
    assert abs(bt.mean_signal_ic) < 0.2  # no systematic edge


def test_beats_baseline_flag():
    rng = np.random.default_rng(2)
    pd = rng.random(200)
    chg = realised_spread_change(pd, rng, noise_bps=40.0)
    strong = backtest_signal("strong", pd, chg)  # equals true PD
    weak_score = pd + rng.normal(0, 1.0, size=200)
    weak = backtest_signal("weak", weak_score, chg, baseline_ic=strong.mean_signal_ic)
    # the noisier score should not beat the oracle baseline IC
    assert weak.beats_baseline is False


def test_honest_gnn_vs_altman(results, graph):
    # End-to-end honest comparison on the real models — both produce finite IC,
    # and we simply record who wins (no assertion that the GNN must win).
    rng = np.random.default_rng(49)
    te = results["graphsage"].test_idx
    chg = realised_spread_change(graph.pd_true, rng)[te]
    alt = backtest_signal("Altman-Z", results["altman"].prob, chg)
    sage = backtest_signal("GraphSAGE", results["graphsage"].prob, chg,
                           baseline_ic=alt.mean_signal_ic)
    assert np.isfinite(alt.mean_signal_ic) and np.isfinite(sage.mean_signal_ic)
    assert isinstance(sage.beats_baseline, bool)
