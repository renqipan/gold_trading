"""Offline regression tests. Never mutate the published files."""

import copy
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.compare_versions import select_strategy, select_version
from research import confirmed as c
from research import execution as e
from research import gold_research_pipeline as p

CFG = p.RiskConfig()
NOW = pd.Timestamp("2026-12-15 09:00", tz=c.TZ)
DATES = pd.DatetimeIndex(["2026-12-11", "2026-12-14"], name="date")
GOLD = pd.DataFrame(dict(gold_open=3753.0, gold_high=3760.0, gold_low=3700.0, gold_close=3753.1), index=DATES)
RATES = pd.DataFrame(dict(cash_yield_pct=4.0), index=DATES)


def signals():
    frame = pd.DataFrame(
        dict(
            gold_open=100.0,
            gold_high=101.0,
            gold_low=99.0,
            gold_close=100.0,
            atr=1.0,
            cash_yield_pct=0.0,
            sma_60=90.0,
            market_state="牛市",
            trend_risk_budget=0.10,
            tb_accepted_event=False,
        ),
        index=c.schedule("2026-12-14", "2026-12-23").index,
    )
    frame.iloc[0, frame.columns.get_loc("tb_accepted_event")] = True
    return c.attach_clock(frame)


class Inputs(unittest.TestCase):
    def test_outage_and_missing_previous_tail(self):
        for bad in (None, GOLD.iloc[:1], GOLD.iloc[-1:], GOLD.iloc[::-1], pd.concat([GOLD, GOLD])):
            with self.assertRaises((ValueError, RuntimeError)):
                c.assemble([], bad, RATES, NOW)

    def test_invalid_prices(self):
        for k, val in [
            ("gold_high", 3600.0),
            ("gold_low", np.nan),
            ("gold_close", np.inf),
            ("gold_open", 0.0),
        ]:
            bad = GOLD.copy()
            bad.loc[DATES[1], k] = val
            with self.assertRaises(ValueError):
                c.assemble([], bad, RATES, NOW)

    def test_offline_never_appends(self):
        frame, additions, preview = c.assemble([], GOLD, RATES, NOW, offline=True)
        self.assertEqual(frame.index[-1], c.ANCHOR)
        self.assertEqual(additions, [])
        self.assertIsNone(preview)
        self.assertEqual(frame.gold_open.isna().sum(), 5)

    def test_close_boundary_and_later_preview(self):
        earlier = c.earliest(DATES).iloc[-1] - pd.Timedelta(minutes=1)
        frame, added, preview = c.assemble([], GOLD, RATES, earlier)
        self.assertEqual(added, [])
        self.assertEqual(preview["date"], "2026-12-14")
        data = GOLD.copy()
        data.loc[pd.Timestamp("2026-12-15")] = GOLD.iloc[-1]
        frame, added, preview = c.assemble([], data, RATES, NOW)
        self.assertEqual(len(added), 1)
        self.assertEqual(frame.index[-1], DATES[-1])
        self.assertEqual(preview["date"], "2026-12-15")

    def test_bad_rates(self):
        with self.assertRaises(ValueError):
            c.assemble([], GOLD, RATES.shift(20, freq="-1D"), NOW)

    def test_calendar(self):
        cal = c.schedule("2026-08-20", "2026-12-28")
        self.assertEqual(cal.market_open.iloc[0].tz_convert(c.TZ).hour, 6)
        self.assertEqual(cal.market_open.iloc[-1].tz_convert(c.TZ).hour, 7)
        self.assertNotIn(pd.Timestamp("2026-12-25"), cal.index)

    def test_publish_rollback(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            stage = path / "stage"
            stage.mkdir()
            (path / p.LEDGER_NAME).write_text("original")
            (stage / p.LEDGER_NAME).write_text("changed")
            with self.assertRaises(FileNotFoundError):
                p.publish_bundle(stage, path)
            self.assertEqual((path / p.LEDGER_NAME).read_text(), "original")

    def test_missing_ledger_and_version_drift(self):
        with tempfile.TemporaryDirectory() as d, patch.object(p, "PUBLIC_DATA", Path(d)):
            folder = Path(d)
            (folder / "gold_forward_ledger.json").write_bytes(
                (ROOT / "public/data/gold_forward_ledger.json").read_bytes()
            )
            (folder / "gold_research_latest.json").write_text('{"schemaVersion":2}')
            with self.assertRaises(RuntimeError):
                p.load_ledger(CFG)
            (folder / p.LEDGER_NAME).write_text('{"strategyVersion":"legacy","records":[{}]}')
            with self.assertRaises(RuntimeError):
                p.load_ledger(CFG)

    def test_frozen_vintages_and_idempotence(self):
        frame, added, _ = c.assemble([], GOLD, RATES, NOW)
        frame = frame.loc[c.START :].assign(
            atr=5.0, sma_60=3700.0, market_state="牛市", trend_risk_budget=0.10, tb_accepted_event=True
        )
        ledger = {"records": []}
        p.replay_ledger(ledger, added, frame, CFG)
        saved = json.loads(json.dumps(ledger, allow_nan=False))
        revised = GOLD.copy()
        revised.loc[DATES[-1], "gold_close"] = 3740.0
        replay, added, _ = c.assemble(saved["records"], revised, RATES * 2, NOW)
        self.assertEqual(replay.iloc[-1].gold_close, 3753.1)
        self.assertEqual(replay.iloc[-1].cash_yield_pct, 4.0)
        p.replay_ledger(saved, added, frame, CFG)
        self.assertEqual(ledger, saved)
        saved["records"][0]["state"]["cash"] = 0.99
        with self.assertRaises(RuntimeError):
            p.replay_ledger(saved, [], frame, CFG)

    def test_append_preserves_prefix(self):
        frame = signals()

        def rows(f):
            return [
                dict(date=str(t.date()), input={}, fetchedAt=row.decision_at.isoformat())
                for t, row in f.iterrows()
            ]

        ledger = {"records": []}
        p.replay_ledger(ledger, rows(frame.iloc[:3]), frame.iloc[:3], CFG)
        first = copy.deepcopy(ledger["records"])
        p.replay_ledger(ledger, rows(frame.iloc[3:]), frame, CFG)
        self.assertEqual(first, ledger["records"][:3])
        self.assertGreater(first[-1]["state"]["units"], 0)
        self.assertEqual(first[-1]["state"]["units"], ledger["records"][-1]["state"]["units"])


class StrategySelection(unittest.TestCase):
    def test_upgrade_requires_strict_gain(self):
        self.assertEqual(select_strategy(0.2, 0.2), "V1")
        self.assertEqual(select_strategy(0.2, 0.19), "V1")
        self.assertEqual(select_strategy(0.2, 0.20000001), "V2")
        for value in (np.inf, -np.inf, np.nan):
            with self.assertRaises(ValueError):
                select_strategy(0.1, value)
            with self.assertRaises(ValueError):
                select_strategy(value, 0.1)

    def test_next_open_and_missed_signal(self):
        f = signals()

        def run():
            return p.backtest_next_open(f, f.index >= f.index[0], CFG, write_log=False, forward_mode=True)[0]

        timely = run()
        self.assertEqual(timely.iloc[0].order_date, str(f.index[1].date()))
        self.assertEqual(timely.iloc[1].entry_fill_price, f.iloc[1].gold_open)
        self.assertEqual(timely.iloc[1].filled_order_at, timely.iloc[0].order_at)
        for delay in (0, 15):
            f.loc[f.index[0], "decision_at"] = f.iloc[1].market_open + pd.Timedelta(minutes=delay)
            late = run()
            self.assertTrue(late.iloc[0].missed_signal)
            self.assertFalse(late.pending_entry.any())
            self.assertTrue(late.units.eq(0).all())
            self.assertTrue(late.filled_open_at.isna().all())

    def test_no_fill_on_quarantined_open(self):
        f = signals().iloc[:3].copy()
        f.index = pd.to_datetime(["2026-07-10", "2026-07-13", "2026-07-14"])
        f = c.attach_clock(f)
        f.loc[f.index[1], "gold_open"] = np.nan
        f["quarantined_open"] = [False, True, False]
        old, _ = p.backtest_next_open(f, f.index >= f.index[0], CFG, write_log=False)
        self.assertTrue(old.turnover.eq(0).all())
        with self.assertRaises(RuntimeError):
            p.backtest_next_open(f, f.index >= f.index[0], CFG, write_log=False, forward_mode=True)


class NetRisk(unittest.TestCase):
    @staticmethod
    def backtest(frame, cfg=CFG, **kw):
        return p.backtest_next_open(frame, frame.index >= frame.index[0], cfg, write_log=False, **kw)[0]

    def test_comparison_uses_best_net_return_and_prefers_original_on_tie(self):
        self.assertEqual(select_version(0.20, 0.20, 0.18), "original_V1")
        self.assertEqual(select_version(0.20, 0.19, 0.21), "V2")
        self.assertEqual(select_version(0.20, 0.21, 0.21), "V1")
        with self.assertRaises(ValueError):
            select_version(np.nan, 0.2, 0.3)

    def test_risk_limit_accounts_for_both_sides_and_gap_can_exceed_it(self):
        frame = signals()
        cfg = replace(CFG, max_single_loss=0.02)
        frame.loc[frame.index[1], "gold_low"] = 93.0
        result = self.backtest(frame, cfg)
        self.assertAlmostEqual(result.iloc[1].equity, 0.98)
        self.assertEqual(result.iloc[1].exit_fill_price, 94.0)
        self.assertLess(self.backtest(frame, cfg, legacy_price_risk=True).iloc[1].equity, 0.98)
        with self.assertRaises(ValueError):
            self.backtest(frame, cfg, legacy_price_risk=True, forward_mode=True)
        frame.loc[frame.index[1], "gold_low"] = 99.0
        frame.loc[frame.index[2], ["gold_open", "gold_low"]] = [91.0, 90.0]
        self.assertLess(self.backtest(frame, cfg).iloc[2].equity, 0.98)

    def test_full_allocation_cash_nonnegative(self):
        f = signals()
        for cost in (0, 8, 15, 25, 42):
            result = self.backtest(f, cost_bps=cost)
            self.assertEqual(result.iloc[1].cash, 0.0)
            self.assertTrue(result.position.between(0, 1).all())

    def test_missing_open_never_carries_entry_to_later_day(self):
        f = signals()
        old = self.backtest(f.drop(f.index[1]))
        self.assertTrue(old.iloc[1].entry_expired)
        self.assertTrue(old.turnover.eq(0).all())
        self.assertTrue(e.simulate(f.drop(f.index[2]), CFG).turnover.eq(0).all())
        with self.assertRaises(RuntimeError):
            self.backtest(f.drop(f.index[1]), forward_mode=True)

    def test_missing_exit_open_defers_risk_exit(self):
        f = signals().assign(market_state="熊市", sma_60=110.0)
        result = self.backtest(f.drop(f.index[2]), replace(CFG, hmm_exit_confirmation_days=1))
        self.assertTrue(result.iloc[1].pending_exit)
        self.assertEqual(result.loc[f.index[3], "exit_reason"], "next_open_hmm_exit")

    def test_stop_settings_frozen_at_decision(self):
        f = signals().assign(atr_stop_enabled=True, atr_profit_enabled=True)
        f.loc[f.index[1], ["atr_stop_enabled", "atr_profit_enabled"]] = False
        row = self.backtest(f).iloc[1]
        self.assertEqual(row.stop_price, 94.0)
        self.assertEqual(row.take_profit_price, 110.0)

    def test_no_zero_size_orders(self):
        f = signals()
        for atr in (0.0, -1.0, np.nan, np.inf):
            result = self.backtest(f.assign(atr=atr))
            self.assertFalse(result.pending_entry.any())
            self.assertFalse(result.execution_action.str.contains("买入").any())
        result = self.backtest(f.assign(target_position_override=0.0))
        self.assertFalse(result.pending_entry.any())

    def test_nonfinite_costs_and_missing_clock(self):
        f = signals()
        for bad in (-1, np.nan, np.inf, 10000):
            with self.assertRaises(ValueError):
                self.backtest(f, cost_bps=bad)
            with self.assertRaises(ValueError):
                replace(CFG, realistic_cost_bps=bad)
        f.loc[f.index[0], "decision_at"] = pd.NaT
        with self.assertRaises(RuntimeError):
            self.backtest(f, forward_mode=True)

    def test_non_trading_vendor_observation(self):
        f = signals()
        extra = f.iloc[[0]].copy()
        extra.index = [pd.Timestamp("2026-12-13")]
        f["tb_accepted_event"] = False
        f = c.attach_clock(pd.concat([extra, f]))
        for result in (self.backtest(f), e.simulate(f, CFG)):
            self.assertNotIn(extra.index[0], result.index)
            self.assertTrue(result.turnover.eq(0).all())


class Execution(unittest.TestCase):
    def test_quantity_precommitted(self):
        f = signals()
        first = e.simulate(f, CFG)
        self.assertTrue(first.iloc[0].pending_entry)
        self.assertEqual(first.iloc[1].position, 0)
        self.assertGreater(first.iloc[2].position, 0)
        f.loc[f.index[2], "gold_open"] = 99.0
        second = e.simulate(f, CFG)
        self.assertEqual(first.iloc[2].units, second.iloc[2].units)
        self.assertEqual(first.iloc[0].order_units, second.iloc[2].units)
        self.assertLess(
            pd.Timestamp(first.iloc[2].filled_order_at), pd.Timestamp(first.iloc[2].filled_open_at)
        )

    def test_late_and_limit(self):
        f = signals()
        f.loc[f.index[2], ["gold_open", "gold_high"]] = [105.0, 107.0]
        live = e.simulate(f, CFG)
        self.assertEqual(live.iloc[2].exit_reason, "opening_limit_cancel")
        f.loc[f.index[0], "decision_at"] = f.iloc[2].market_open
        self.assertFalse(e.simulate(f, CFG).pending_entry.any())

    def test_stop_priority_gap_and_unknown(self):
        f = signals()
        f.loc[f.index[2], ["gold_low", "gold_high"]] = [93.0, 112.0]
        self.assertEqual(e.simulate(f, CFG).iloc[2].exit_fill_price, 94)
        f = signals()
        f.loc[f.index[3], ["gold_open", "gold_low"]] = [91.0, 89.0]
        self.assertEqual(e.simulate(f, CFG).iloc[3].exit_fill_price, 91)
        f["quarantined_open"] = False
        f.loc[f.index[3], "gold_open"] = np.nan
        f.loc[f.index[3], "quarantined_open"] = True
        self.assertEqual(e.simulate(f, CFG).iloc[3].exit_fill_price, 89)

    def test_budget_cost_and_cooldown(self):
        f = signals()
        f.loc[f.index[2], "gold_low"] = 90.0
        live = e.simulate(f, replace(CFG, max_single_loss=0.02))
        self.assertGreaterEqual(live.iloc[2].equity, 0.98)
        self.assertLess(live.iloc[2].equity, 0.981)
        f.loc[f.index[3] :, "tb_accepted_event"] = True
        live = e.simulate(f, replace(CFG, max_drawdown_soft=0.01, max_drawdown_hard=0.02))
        self.assertTrue(live.iloc[3].entry_blocked_by_drawdown)
        self.assertFalse(live.iloc[3:].pending_entry.any())

    def test_split_and_trailing(self):
        f = signals()
        f.loc[f.index[3], ["gold_high", "gold_close"]] = [113.0, 111.0]
        live = e.simulate(f, CFG, exit_style="split")
        self.assertAlmostEqual(live.iloc[3].units, live.iloc[2].units / 2)
        self.assertEqual(live.iloc[3].stop_price, 94.0)
        self.assertEqual(live.iloc[5].exit_fill_price, 100.0)

    def test_hmm_and_lagged_cash(self):
        f = signals()
        f["market_state"] = "熊市"
        f["sma_60"] = 101.0
        f.loc[f.index[0], "cash_yield_pct"] = 5.0
        live = e.simulate(f, replace(CFG, hmm_exit_confirmation_days=1))
        self.assertAlmostEqual(live.iloc[1].cash, 1.045 ** (1 / 365))
        self.assertTrue(live.iloc[2].pending_exit)
        self.assertEqual(live.iloc[4].exit_reason, "hmm_exit")
        self.assertTrue((live.cash >= 0).all())


class ContractLedger(unittest.TestCase):
    def test_roll_two_leg(self):
        from research.contract_ledger import reconcile

        # $100 mark-to-market + $50 exit + $20 entry, no artificial roll profit.
        table = pd.DataFrame(
            [
                ["2026-01-05", "MGCJ26", 4010, 1, 4000, 0, 0, 2, 1000, 800],
                ["2026-01-06", "MGCJ26", 4020, 0, 0, 1, 4015, 2, 1000, 800],
                ["2026-01-06", "MGCM26", 4102, 1, 4100, 0, 0, 2, 1000, 800],
            ],
            columns="date contract settle buy_lots buy_vwap sell_lots sell_vwap fees initial_margin maintenance_margin".split(),
        )
        result = reconcile(table, 50000.0)
        self.assertEqual(result.iloc[-1].equity, 50164.0)
        self.assertFalse(result.iloc[-1].over_one_x)
        with self.assertRaises(ValueError):
            reconcile(table.iloc[[0, 2]], 50000.0)
        with self.assertRaises(ValueError):
            reconcile(table.assign(buy_lots=0.5), 50000.0)

    def test_rate_cache_limit(self):
        with patch.object(p, "fetch_fred_series", side_effect=RuntimeError("offline")):
            _, mode = p.rates_for_update({"records": []}, pd.Timestamp("2026-12-19", tz=c.TZ))
            self.assertEqual(mode, "fallback")
            with self.assertRaises(RuntimeError):
                p.rates_for_update({"records": []}, pd.Timestamp("2026-12-21", tz=c.TZ))


if __name__ == "__main__":
    unittest.main()
