"""Probe the actual V2 ingestion path without persisting quotes or ledger entries."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research import confirmed
from research import gold_research_pipeline as p


def main():
    ledger = p.load_ledger(p.RiskConfig())
    fetched = pd.Timestamp.now(tz="UTC")
    gold, _ = p.fetch_gold_market_history()
    rates = p.fetch_fred_series("DGS3MO", "cash_yield_pct")
    data, _, preview = confirmed.assemble(ledger["records"], gold, rates, fetched)
    print(f"GC confirmed {data.index[-1].date()}, preview {preview}")
    print(f"DGS3MO {rates.cash_yield_pct.dropna().index[-1].date()}")


if __name__ == "__main__":
    main()
