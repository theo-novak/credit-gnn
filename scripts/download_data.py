"""OPTIONAL: build a real firm graph from SEC EDGAR (never used by tests/CLI/dashboard).

This is a thin, polite driver around ``credit_gnn.data.fetchers``. It requires a
SEC_USER_AGENT in your environment (see .env.example) and writes ``nodes.csv`` /
``edges.csv`` into EDGAR_DATA_DIR for ``build_graph_from_cache`` to consume. The actual
crawl (XBRL company-facts + 10-K Item 1 customer parsing + 13-F overlaps) is left as a
user exercise — EDGAR asks for rate-limited, identified access, so nothing here runs in CI.

Usage:
    cp .env.example .env   # set SEC_USER_AGENT="Your Name your@email"
    python scripts/download_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dotenv import load_dotenv  # noqa: E402

from credit_gnn.data.fetchers import build_graph_from_cache, company_facts_url  # noqa: E402


def main():
    load_dotenv()
    print("SEC company-facts endpoint example:", company_facts_url(320193))  # Apple
    try:
        g = build_graph_from_cache()
        print(f"Loaded real firm graph: {g.n_firms} firms, {g.n_edges} edges.")
    except (RuntimeError, FileNotFoundError) as e:
        print("No real-data cache available (this is expected by default):")
        print(" ", e)
        print("The project runs fully on the synthetic generator; see `creditgnn stats`.")


if __name__ == "__main__":
    main()
