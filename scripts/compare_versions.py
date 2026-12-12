"""Compare frozen returns. Optional site verification also checks the published ledger."""

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research import confirmed as c
from research import execution as e
from research import gold_research_pipeline as p
from scripts.evaluate_v2 import FOLDS


def select_strategy(old, new):
    if not (math.isfinite(old) and math.isfinite(new)):
        raise ValueError("Invalid net returns")
    return "V2" if new > old else "V1"


def select_version(original, revised, candidate):
    # Keep the prior strategy on a tie, even if the difference rounds to zero.
    if not math.isfinite(original):
        raise ValueError("Invalid original V1 return")
    best = select_strategy(revised, candidate)
    return best if max(revised, candidate) > original else "original_V1"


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
        features = p.build_features(market, cfg)
        _, _, states = p.fit_hmm_walk_forward(
            features, pd.Timestamp(cfg.train_end_date), cfg.hmm_retrain_every_days
        )
        p.replay_ledger(ledger, [], p.generate_signals(features.join(states), cfg), cfg)
    if latest["risk"] != asdict(cfg):
        raise RuntimeError("Published risk parameters differ from production")
    if latest["forwardHoldoutMetrics"] != p.forward_summary(ledger):
        raise RuntimeError("Forward summary drift")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check-site", action="store_true", help="Verify production against the frozen primary window"
    )
    check = parser.parse_args().check_site
    cfg = p.RiskConfig()
    features = p.build_features(c.attach_clock(c.seed()), cfg)
    out = ROOT / "local_logs/version_comparison"
    if not check:
        out.mkdir(parents=True, exist_ok=True)
    cached, rows, annual = {}, [], []
    selected = None
    # Also compare up to the last published legacy snapshot.
    for cutoff, start, end in [*FOLDS, ("2021-02-23", "2023-02-28", "2026-09-04")]:
        primary = (start, end) == ("2023-02-28", "2026-12-11")
        if check and not primary:
            continue
        if cutoff not in cached:
            _, _, states = p.fit_hmm_walk_forward(features, pd.Timestamp(cutoff), cfg.hmm_retrain_every_days)
            cached[cutoff] = features.join(states)
        signals = p.generate_signals(cached[cutoff].loc[:end], cfg).loc[start:]
        for cost in (
            [cfg.realistic_cost_bps, 0, 15, 25] if primary and not check else [cfg.realistic_cost_bps]
        ):
            old, a = p.backtest_next_open(
                signals, signals.index >= pd.Timestamp(start), cfg, cost_bps=cost, write_log=False
            )
            original, prior = p.backtest_next_open(
                signals,
                signals.index >= pd.Timestamp(start),
                cfg,
                cost_bps=cost,
                write_log=False,
                legacy_price_risk=True,
            )
            new = e.simulate(signals, cfg, cost_bps=cost)
            b = p.metrics_for(new, cost, "precommitted-open-v2")
            pd.testing.assert_series_equal(old.benchmark_ret, new.benchmark_ret)
            winner = select_version(prior["total_return"], a["total_return"], b["total_return"])
            result = dict(
                start=start,
                end=end,
                train_until=cutoff,
                days=len(old),
                cost_bps=cost,
                benchmark=a["benchmark_return"],
                winner=winner,
                original_v1_return=prior["total_return"],
                fee_budget_gain_pp=100 * (a["total_return"] - prior["total_return"]),
            )
            for key in ("total_return", "annual_return", "max_drawdown", "sharpe", "entries", "exits"):
                result["v1_" + key], result["v2_" + key] = a[key], b[key]
            result["v1_minus_v2_pp"] = 100 * (a["total_return"] - b["total_return"])
            rows.append(result)
            if primary and cost == cfg.realistic_cost_bps:
                selected = winner
                if check:
                    verify_public(cfg, old)
                    continue
                daily = pd.DataFrame(
                    {
                        "original_v1": original.strategy_ret,
                        "v1": old.strategy_ret,
                        "v2": new.strategy_ret,
                        "benchmark": old.benchmark_ret,
                    }
                )
                daily.to_csv(out / "daily.csv")
                annual = (daily + 1).groupby(daily.index.year).prod() - 1
                annual.to_csv(out / "annual.csv")
    results = pd.DataFrame(rows)
    if not check:
        results.to_csv(out / "windows.csv", index=False)
        print(results.round(6).to_string(index=False))
        print(annual.round(6))
        print(out)
    print(f"Selected {selected}, configured {p.ACTIVE_STRATEGY}")
    if selected != p.ACTIVE_STRATEGY:
        raise RuntimeError("Review active strategy and ledger version before release")


if __name__ == "__main__":
    main()
