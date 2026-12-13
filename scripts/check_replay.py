"""Replay the production strategy and check the published account against frozen inputs."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research import confirmed as c
from research import gold_research_pipeline as p


def signals_for(market, cfg):
    features = p.build_features(market, cfg)
    _, _, states = p.fit_hmm_walk_forward(
        features, pd.Timestamp(cfg.train_end_date), cfg.hmm_retrain_every_days
    )
    return p.generate_signals(features.join(states), cfg)


def verify_public(cfg, live):
    latest = json.loads((p.PUBLIC_DATA / "gold_research_latest.json").read_text())
    rows = json.loads((p.PUBLIC_DATA / "gold_backtest.json").read_text())
    expected = live[["equity", "benchmark_equity", "drawdown", "position"]].reset_index()
    expected["date"] = expected.date.dt.strftime("%Y-%m-%d")
    pd.testing.assert_frame_equal(pd.DataFrame(rows), expected, atol=1e-12, rtol=1e-12)
    ledger = p.load_ledger(cfg)
    fetched = pd.Timestamp(latest["priceStatus"]["fetchedAt"])
    market, _, _ = c.assemble(ledger["records"], None, None, fetched, offline=True)
    calendar = c.schedule(c.ANCHOR, fetched.tz_convert(c.TZ).date() + pd.Timedelta(days=14))
    usable = calendar.loc[calendar.market_close + c.CLOSE_BUFFER <= fetched]
    if market.index[-1] != usable.index[-1] or latest["asOf"] != str(usable.index[-1].date()):
        raise RuntimeError("Stale or missing confirmed sessions")
    if pd.Timestamp(latest["priceStatus"]["barEnd"]) != usable.market_close.iloc[-1]:
        raise RuntimeError("Incorrect market close")
    next_due = calendar.market_close.iloc[len(usable)] + c.CLOSE_BUFFER + pd.Timedelta(hours=2)
    if pd.Timestamp(latest["dataQuality"]["nextConfirmationDue"]) != next_due:
        raise RuntimeError("Incorrect market freshness deadline")
    if ledger["records"]:
        p.replay_ledger(ledger, [], signals_for(market, cfg), cfg)
    if latest["strategy"] != p.ACTIVE_STRATEGY or latest["risk"] != asdict(cfg):
        raise RuntimeError("Published strategy or risk parameters differ from production")
    if latest["forwardHoldoutMetrics"] != p.forward_summary(ledger):
        raise RuntimeError("Forward summary drift")
    print(
        f"{p.ACTIVE_STRATEGY} replay verified: {len(live)} development days, {len(ledger['records'])} forward days"
    )


def main():
    cfg = p.RiskConfig()
    signals = signals_for(c.attach_clock(c.seed()), cfg)
    window = (signals.index > pd.Timestamp(cfg.validation_end_date)) & (signals.index <= c.ANCHOR)
    live, _ = p.backtest_next_open(signals, window, cfg, write_log=False)
    verify_public(cfg, live)


if __name__ == "__main__":
    main()
