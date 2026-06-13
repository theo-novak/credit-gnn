"""Streamlit dashboard for the credit-GNN project (full torch version).

Run locally:  streamlit run src/credit_gnn/app.py

This is the full-fidelity app (trains the real torch GraphSAGE/GAT + an xgboost tabular
baseline). The browser stlite dashboard (dashboard.html) runs a pure-numpy stand-in
because torch / xgboost cannot run in Pyodide. Both tell the same honest story.
"""
from __future__ import annotations

import numpy as np
import streamlit as st

from credit_gnn.analysis.contagion import stress_test
from credit_gnn.backtest.spread_signal import backtest_signal, realised_spread_change
from credit_gnn.data.synthetic import generate_graph, graph_stats
from credit_gnn.eval.metrics import roc_curve
from credit_gnn.eval.train import run_all
from credit_gnn.report.plots import metric_bars, network_figure, roc_figure

st.set_page_config(layout="wide")
st.title("Credit Contagion Networks: GNNs for corporate default risk")
st.caption("Synthetic firm graph (supplier/customer + common-creditor edges). Honest "
           "head-to-head: does a graph neural network beat a graph-blind tabular model "
           "and the classic Altman-Z rule for 12-month credit-distress prediction?")

with st.sidebar:
    st.header("Setup")
    n = st.slider("Firms (nodes)", 200, 900, 600, 100)
    cs = st.slider("Contagion strength", 0.0, 0.95, 0.85, 0.05)
    epochs = st.slider("GNN epochs", 100, 600, 400, 50)
    seed = st.slider("Seed", 0, 50, 42, 1)

g = generate_graph(n_firms=n, contagion_strength=cs, seed=seed)
res = run_all(g, epochs=epochs, seed=seed)
gs = graph_stats(g)

tab1, tab2, tab3 = st.tabs(["Network", "Model comparison", "Contagion stress / backtest"])

with tab1:
    full_pd = np.full(g.n_firms, float(g.y.mean()))
    full_pd[res["graphsage"].test_idx] = res["graphsage"].prob
    st.plotly_chart(network_figure(g.A, g.sector, full_pd), width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.metric("Edges", gs.n_edges)
    c2.metric("Edge homophily", f"{gs.edge_homophily:.3f}")
    c3.metric("Neighbour-distress corr", f"{gs.neighbour_distress_corr:.3f}")

with tab2:
    curves = {}
    for key in ("altman", "tabular", "graphsage", "gat"):
        r = res[key]
        fpr, tpr = roc_curve(g.y[r.test_idx], r.prob)
        curves[r.score.label] = (fpr, tpr, r.score.auc)
    st.plotly_chart(roc_figure(curves), width="stretch")
    aucs = {res[k].score.label: res[k].score.auc for k in
            ("altman", "tabular", "graphsage", "gat")}
    st.plotly_chart(metric_bars(aucs, "Out-of-sample AUC", "AUC"), width="stretch")
    edge = res["graphsage"].score.auc - res["tabular"].score.auc
    if edge > 0:
        st.success(f"GraphSAGE adds {edge:+.3f} AUC over the graph-blind tabular GBM.")
    else:
        st.warning(f"GraphSAGE does not beat the tabular GBM here ({edge:+.3f} AUC).")

with tab3:
    sr, _ = stress_test(g, g.pd_true, contagion=cs)
    c1, c2, c3 = st.columns(3)
    c1.metric("Most-central firm", sr.seed_firm)
    c2.metric("2nd-order amplification", f"{sr.second_order_amplification:.2f}")
    c3.metric("Firms affected", f"{sr.fraction_affected:.1%}")
    te = res["graphsage"].test_idx
    rng = np.random.default_rng(seed + 7)
    chg = realised_spread_change(g.pd_true, rng)[te]
    alt = backtest_signal("Altman-Z", res["altman"].prob, chg)
    sage = backtest_signal("GraphSAGE", res["graphsage"].prob, chg,
                           baseline_ic=alt.mean_signal_ic)
    st.write(f"Spread-signal rank IC -- Altman-Z: {alt.mean_signal_ic:.3f} | "
             f"GraphSAGE: {sage.mean_signal_ic:.3f}")
    if sage.beats_baseline:
        st.success("GraphSAGE beats Altman-Z on the spread-widening signal.")
    else:
        st.error("Altman-Z remains the stronger spread-widening screen on this data.")
