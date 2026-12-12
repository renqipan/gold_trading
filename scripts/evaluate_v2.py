"""Frozen-sample experiments only. Never reads the V2 forward ledger or publishes."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research import confirmed as c
from research import execution as e
from research import gold_research_pipeline as p

CASES = {
    "base": {},
    "split_then_trail": {"exit_style": "split"},
    "trailing": {"exit_style": "trail"},
    "fixed_10": {"strong_trend_risk_budget": 0.10},
    "half_budget": {"normal_trend_risk_budget": 0.05, "strong_trend_risk_budget": 0.07},
    "no_hmm": {"hmm_exit_enabled": False},
    "ma60_exit": {},
    "no_cusum": {},
    "tp_9.95": {"profit_atr_multiple": 9.95},
    "tp_10.05": {"profit_atr_multiple": 10.05},
    "delay_3": {"delay": 3},
    "cost_25": {"cost_bps": 25},
}
FOLDS = [
    ("2016-12-30", "2017-01-03", "2018-12-31"),
    ("2018-12-31", "2019-01-02", "2021-02-23"),
    ("2021-02-23", "2021-02-24", "2023-02-27"),
    ("2021-02-23", "2023-02-28", "2026-07-10"),
    ("2021-02-23", "2023-02-28", "2026-12-11"),
    ("2016-12-30", "2017-01-03", "2026-12-11"),
]


def bootstrap(live, window):
    x = np.log1p(live.strategy_ret.to_numpy()) - np.log1p(live.benchmark_ret.to_numpy())
    rng = np.random.default_rng(20261212)
    for length in (20, 60, 120):
        k = int(np.ceil(len(x) / length))
        samples = []
        for _ in range(50):
            offsets = rng.integers(0, len(x) - length + 1, size=(200, k, 1)) + np.arange(length)
            samples.extend(x[offsets.reshape(200, -1)[:, : len(x)]].sum(axis=1))
        q = np.expm1(np.quantile(samples, [0.05, 0.50, 0.95]))
        yield dict(
            window=window,
            block=length,
            relative_wealth=np.expm1(x.sum()),
            p05=q[0],
            median=q[1],
            p95=q[2],
            share_le_zero=np.mean(np.array(samples) <= 0),
        )


def main():
    cfg = p.RiskConfig()
    features = p.build_features(c.attach_clock(c.seed()), cfg)
    cached = {}
    out = ROOT / "local_logs/v2_experiments"
    out.mkdir(parents=True, exist_ok=True)
    rows, paired = [], []
    for cutoff, start, end in FOLDS:
        if cutoff not in cached:
            _, _, states = p.fit_hmm_walk_forward(features, pd.Timestamp(cutoff), cfg.hmm_retrain_every_days)
            cached[cutoff] = features.join(states)
        frame = cached[cutoff].loc[:end]
        base = p.generate_signals(frame, cfg).loc[start:]
        window = f"{start}/{end}"
        for name, params in CASES.items():
            engine = {k: v for k, v in params.items() if k in ("delay", "exit_style", "cost_bps")}
            config = replace(cfg, **{k: v for k, v in params.items() if k not in engine})
            signals = base.copy() if config == cfg else p.generate_signals(frame, config).loc[start:]
            if name == "ma60_exit":
                signals["market_state"] = "熊市"
            if name == "no_cusum":
                signals["tb_accepted_event"] = signals.primary_trend_signal
            live = e.simulate(signals, config, **engine)
            if name == "base":
                paired.extend(bootstrap(live, window))
            summary = p.metrics_for(live, engine.get("cost_bps", 8), "precommitted-open-v2")
            rows.append(dict(window=window, case=name, mean_position=live.position.mean(), **summary))
        if start == "2023-02-28" and end == "2026-07-10":
            # Same rows, same features, same costs, only V1 execution for comparison.
            _, prior = p.backtest_next_open(
                base, base.index >= pd.Timestamp(start), cfg, write_log=False, legacy_price_risk=True
            )
            rows.append(dict(window=window, case="legacy_execution", **prior))
    results = pd.DataFrame(rows)
    results.to_csv(out / "scenarios.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "paired_bootstrap.csv", index=False)
    print(results.pivot(index="case", columns="window", values="total_return").round(4).to_string())
    print(out)


if __name__ == "__main__":
    main()
