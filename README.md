# Credit Contagion Networks — Graph neural networks for default risk

Corporate default risk is **not independent across firms**: supply-chain linkages, common
creditors and sector clustering mean distress propagates through a network. This project
builds a firm-level graph (nodes = companies with accounting features, edges =
supplier/customer links + common-creditor overlaps), draws a 12-month credit-distress
label whose hazard depends on a firm's own books **and** on its graph neighbours, and asks
the honest question: **does a graph neural network beat a graph-blind tabular model — and
the classic Altman-Z rule — for predicting default?**

Fully **synthetic and offline**: a seed-42 generator builds an S&P-500-like cross-section
with genuine credit-contagion structure (distress clusters along edges; neighbour distress
predicts own default). An optional `fetchers.py` can build a *real* graph from SEC EDGAR
(10-K "significant customers" + 13-F holding overlaps), gated behind `.env` and never used
by the tests.

## The honest story

* **The graph carries real, significant signal.** GraphSAGE beats the graph-blind tabular
  GBM on out-of-sample AUC (+0.02 to +0.05 depending on graph size), and a
  **degree-preserving edge-permutation test** confirms the lift comes from the *real*
  topology, not the GNN's extra parameters (real-graph AUC sits in the tail of the
  shuffled-graph null, p ≈ 0).
* **But a simple, un-fit linear rule is hard to beat.** The classic **Altman-Z** score —
  a fixed linear combination of the accounting ratios, with *zero* fitted parameters —
  matches or edges out the GNN on AUC. It is, however, **badly calibrated** (much worse
  Brier than the trees / GNN): it ranks firms well but its probabilities are off.
* **GAT < GraphSAGE here.** Learned attention overfits on a few-hundred-node graph; the
  plain mean aggregator generalises better — a candid reminder that fancier ≠ better.
* **Back-test:** a cross-sectional spread-widening long-short on the GNN's PDs has real
  rank IC, but **does not beat the Altman-Z screen** on this data. The graph helps you
  *rank default risk better than a fitted tabular model*, which is the precise, un-oversold
  contribution — not a magic alpha signal.

## Layout

```
src/credit_gnn/
  data/        synthetic.py (seed-42 firm-graph generator with contagion), schemas.py
               (Pydantic v2), fetchers.py (optional SEC EDGAR real-graph builder)
  models/      gnn.py (GraphSAGE + GAT, PLAIN torch adjacency message passing — no
               torch-geometric), tabular.py (XGBoost/sklearn GBM + Altman-Z)
  eval/        train.py (transductive node training, stratified split, run_all),
               metrics.py (AUC / Brier / average precision / ROC, no sklearn in core)
  analysis/    centrality.py (eigenvector / PageRank + edge-permutation significance test),
               contagion.py (fixed-point distress cascade / stress test)
  backtest/    spread_signal.py (spread-widening long-short, GNN vs Altman-Z)
  report/      plots.py (Plotly plotly_dark; force-directed network, ROC, bars)
  cli.py       Typer CLI;  app.py  Streamlit dashboard
tests/         graph structure & contagion, no-edge/edge isolation, training reduces loss,
               permutation significance, centrality, contagion monotonicity, metrics, backtest
dashboard.html stlite (pure-numpy GraphSAGE forward pass + logistic stand-in; torch/xgboost
               cannot run in Pyodide)
scripts/make_thumbnail.py  download_data.py (optional EDGAR)
```

## Quickstart

Use `py -3.12` (has torch, xgboost, sklearn, scipy). On Windows prefix runs with
`PYTHONIOENCODING=utf-8` so the Rich tables render.

```bash
# tests (offline, seed-42)
PYTHONPATH=src py -3.12 -m pytest -q

# leaderboard: Altman-Z vs Tabular GBM vs GraphSAGE vs GAT (AUC / Brier / AP)
PYTHONIOENCODING=utf-8 PYTHONPATH=src py -3.12 -m credit_gnn.cli compare

# is GraphSAGE's edge from REAL topology? (degree-preserving permutation test)
PYTHONIOENCODING=utf-8 PYTHONPATH=src py -3.12 -m credit_gnn.cli permtest

# contagion stress test: shock the most-central firm, propagate, amplification
PYTHONIOENCODING=utf-8 PYTHONPATH=src py -3.12 -m credit_gnn.cli stress

# spread-widening signal back-test: GraphSAGE vs Altman-Z
PYTHONIOENCODING=utf-8 PYTHONPATH=src py -3.12 -m credit_gnn.cli backtest

# dashboard (full torch version)
streamlit run src/credit_gnn/app.py
```

## Methodology guardrails

* **Transductive node split, stratified.** The GNN sees the whole graph topology, but loss
  is on train nodes and all metrics on a held-out, class-stratified test node set.
* **Strong baselines.** The graph-blind GBM is a *fitted* tabular model; Altman-Z is an
  *un-fit* closed-form rule. The GNN must beat both to earn its edges.
* **Significance, not just a point estimate.** The edge-permutation test distinguishes
  "the graph has signal" from "the GNN just has more parameters".
* **Honest reframing.** The GNN does not magically beat Altman; its precise value is
  *better ranking than a fitted tabular model* plus *well-calibrated probabilities*.

`dashboard.html` runs a pure-NumPy GraphSAGE forward pass + logistic stand-in (torch and
xgboost cannot run in Pyodide) that reproduces the methodology and the same punchline.
