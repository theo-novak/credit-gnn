"""Typer CLI for the credit-GNN project.

Commands
--------
* ``creditgnn compare`` — train Altman-Z, tabular GBM, GraphSAGE and GAT; print an
  out-of-sample AUC / Brier / AP leaderboard for 12-month credit-distress prediction.
* ``creditgnn permtest`` — graph-permutation significance test: does GraphSAGE's edge
  over the tabular model survive randomising the edges?
* ``creditgnn stress`` — contagion stress test: shock the most-central firm and report
  second-order risk amplification.
* ``creditgnn backtest`` — spread-widening long-short signal, GNN vs Altman-Z.
* ``creditgnn stats`` — sanity statistics of the synthetic firm graph.

Run with ``PYTHONIOENCODING=utf-8`` on Windows. Tables use ASCII labels only.
"""
from __future__ import annotations

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from .analysis.centrality import edge_permutation_test
from .analysis.contagion import stress_test
from .backtest.spread_signal import backtest_signal, realised_spread_change
from .data.synthetic import generate_graph, graph_stats
from .eval.train import run_all

app = typer.Typer(add_completion=False, help="Graph neural networks for credit contagion.")
console = Console()


def _graph(n: int, cs: float, seed: int):
    return generate_graph(n_firms=n, contagion_strength=cs, seed=seed)


@app.command()
def compare(
    n: int = typer.Option(600, help="Number of firms (nodes)."),
    cs: float = typer.Option(0.85, help="Contagion strength of the generator."),
    epochs: int = typer.Option(400),
    seed: int = typer.Option(42),
):
    """Out-of-sample leaderboard: Altman-Z vs Tabular GBM vs GraphSAGE vs GAT."""
    g = _graph(n, cs, seed)
    res = run_all(g, epochs=epochs, seed=seed)
    t = Table(title="12-month credit-distress prediction (held-out nodes)")
    for c in ("Model", "AUC", "Brier", "Accuracy", "AvgPrec"):
        t.add_column(c)
    for key in ("altman", "tabular", "graphsage", "gat"):
        s = res[key].score
        t.add_row(s.label, f"{s.auc:.3f}", f"{s.brier:.3f}",
                  f"{s.accuracy:.3f}", f"{s.avg_precision:.3f}")
    console.print(t)
    gnn = res["graphsage"].score.auc
    tab = res["tabular"].score.auc
    alt = res["altman"].score.auc
    edge = gnn - tab
    color = "green" if edge > 0 else "red"
    console.print(f"[bold {color}]GraphSAGE AUC edge over tabular GBM: {edge:+.3f}[/]")
    console.print(f"[dim]Honest read: the graph adds {edge:+.3f} AUC over the graph-blind "
                  f"GBM, but the simple un-fit Altman-Z rule (AUC {alt:.3f}) remains a "
                  f"tough, if poorly-calibrated, ranker.[/]")


@app.command()
def permtest(
    n: int = typer.Option(600),
    cs: float = typer.Option(0.85),
    n_perm: int = typer.Option(25),
    epochs: int = typer.Option(250),
    seed: int = typer.Option(42),
):
    """Edge-permutation significance test for GraphSAGE's reliance on real topology."""
    g = _graph(n, cs, seed)
    r = edge_permutation_test(g, n_perm=n_perm, epochs=epochs, seed=seed)
    t = Table(title="Graph-permutation test (degree-preserving edge shuffle)")
    t.add_column("Quantity")
    t.add_column("Value")
    t.add_row("Real-graph AUC", f"{r['real_auc']:.3f}")
    t.add_row("Shuffled-null AUC (mean)", f"{r['null_mean']:.3f}")
    t.add_row("Shuffled-null AUC (std)", f"{r['null_std']:.3f}")
    t.add_row("p-value (one-sided)", f"{r['p_value']:.3f}")
    console.print(t)
    if r["p_value"] < 0.05:
        console.print("[bold green]Edge SIGNIFICANT: the real topology drives the lift, "
                      "not the GNN's extra parameters.[/]")
    else:
        console.print("[bold red]Edge NOT significant vs shuffled graphs.[/]")


@app.command()
def stress(
    n: int = typer.Option(600),
    cs: float = typer.Option(0.85),
    firm: int = typer.Option(-1, help="Seed firm to shock; -1 = most central."),
    seed: int = typer.Option(42),
):
    """Contagion stress test: shock a firm, propagate, report risk amplification."""
    g = _graph(n, cs, seed)
    seed_firm = None if firm < 0 else firm
    sr, _ = stress_test(g, g.pd_true, seed_firm=seed_firm, contagion=cs)
    t = Table(title="Credit-contagion stress test")
    t.add_column("Quantity")
    t.add_column("Value")
    t.add_row("Seed firm", str(sr.seed_firm))
    t.add_row("Seed sector", str(sr.seed_sector))
    t.add_row("Direct neighbours", str(sr.direct_neighbours))
    t.add_row("2nd-order PD amplification (sum)", f"{sr.second_order_amplification:.2f}")
    t.add_row("Fraction of firms affected", f"{sr.fraction_affected:.3f}")
    console.print(t)
    console.print("[dim]Amplification is the summed PD increase across all OTHER firms — "
                  "network-borne risk a firm-by-firm view would miss.[/]")


@app.command()
def backtest(
    n: int = typer.Option(600),
    cs: float = typer.Option(0.85),
    epochs: int = typer.Option(400),
    seed: int = typer.Option(42),
):
    """Spread-widening long-short signal: GraphSAGE PD vs Altman-Z, head to head."""
    g = _graph(n, cs, seed)
    res = run_all(g, epochs=epochs, seed=seed)
    te = res["graphsage"].test_idx
    rng = np.random.default_rng(seed + 7)
    chg = realised_spread_change(g.pd_true, rng)[te]
    alt = backtest_signal("Altman-Z", res["altman"].prob, chg)
    sage = backtest_signal("GraphSAGE", res["graphsage"].prob, chg,
                           baseline_ic=alt.mean_signal_ic)
    t = Table(title="Spread-widening signal back-test (top-vs-bottom decile)")
    for c in ("Signal", "Rank IC", "L/S capture (bps)", "Hit rate"):
        t.add_column(c)
    for bt in (alt, sage):
        t.add_row(bt.label, f"{bt.mean_signal_ic:.3f}",
                  f"{bt.long_short_bps:+.1f}", f"{bt.hit_rate:.3f}")
    console.print(t)
    if sage.beats_baseline:
        console.print("[bold green]GraphSAGE signal beats Altman-Z on rank IC.[/]")
    else:
        console.print("[bold red]GraphSAGE signal does NOT beat Altman-Z on this signal — "
                      "Altman remains a strong, well-ranked credit screen.[/]")


@app.command()
def stats(n: int = typer.Option(600), cs: float = typer.Option(0.85),
          seed: int = typer.Option(42)):
    """Print sanity statistics of the synthetic firm graph."""
    g = _graph(n, cs, seed)
    s = graph_stats(g)
    t = Table(title="Synthetic firm-graph stats")
    t.add_column("Stat")
    t.add_column("Value")
    t.add_row("Firms (nodes)", str(s.n_firms))
    t.add_row("Edges", str(s.n_edges))
    t.add_row("Mean degree", f"{s.mean_degree:.2f}")
    t.add_row("Default rate", f"{s.default_rate:.3f}")
    t.add_row("Edge homophily", f"{s.edge_homophily:.3f}")
    t.add_row("Neighbour-distress / label corr", f"{s.neighbour_distress_corr:.3f}")
    console.print(t)


@app.command()
def dashboard():
    """Hint for launching the Streamlit dashboard."""
    console.print("Run: [bold]streamlit run src/credit_gnn/app.py[/]")


if __name__ == "__main__":
    app()
