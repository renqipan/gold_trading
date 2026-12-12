"""Point-in-time inputs. The V2 seed and the immutable ledger are the replay source."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as calendars

SEED = Path(__file__).resolve().parent / "seeds/confirmed_v2.csv"
SEED_SHA = "5f8b02d447f86cc38ed7282ba4b911f62278e8c68142006cd49fc45e122b7fa3"
ANCHOR = pd.Timestamp("2026-12-11")
START = "2026-12-14"
BAD_OPENS = ["2026-07-13", "2026-07-27", "2026-09-28", "2026-11-02", "2026-11-23"]
OHLC = ["gold_open", "gold_high", "gold_low", "gold_close"]
TZ = "Asia/Shanghai"
CLOSE_BUFFER = pd.Timedelta(minutes=10)


def validate(frame):
    if frame.empty or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Empty, duplicate or unordered market data")
    if frame.index.hasnans or not frame.index.equals(frame.index.normalize()):
        raise ValueError("Invalid session dates")
    bars = frame[OHLC]
    valid = np.isfinite(bars).all(axis=1) & (bars > 0).all(axis=1)
    for col in ["gold_open", "gold_close"]:
        valid &= bars[col].between(bars.gold_low, bars.gold_high)
    if not valid.all():
        raise ValueError(f"Invalid OHLC: {bars.index[~valid].strftime('%Y-%m-%d').tolist()[:5]}")


def seed():
    if hashlib.sha256(SEED.read_bytes()).hexdigest() != SEED_SHA:
        raise RuntimeError("Frozen V2 inputs changed")
    frame = pd.read_csv(SEED, index_col="date", parse_dates=["date", "yield_date"])
    bad = frame.index.isin(pd.to_datetime(BAD_OPENS))
    validate(frame.loc[~bad])
    frame["quarantined_open"] = bad
    frame.loc[bad, "gold_open"] = np.nan
    return frame


def schedule(start, end):
    return calendars.get_calendar("GC").schedule(start, end, tz="UTC")


def earliest(index):
    return schedule(index.min(), index.max()).market_close.reindex(index) + CLOSE_BUFFER


def attach_clock(frame):
    dates = frame.index
    cal = schedule(dates[0], dates[-1] + pd.Timedelta(days=16))
    # Historical vendor-only dates can contribute observations but are never order targets.
    result = frame.copy()
    result["market_open"] = cal.market_open.reindex(dates)
    result["market_close"] = cal.market_close.reindex(dates)
    for lag in (1, 2, 3):
        offset = cal.index.searchsorted(dates, side="right") + lag - 1
        result[f"due_{lag}"] = cal.index[offset]
        result[f"due_open_{lag}"] = cal.market_open.iloc[offset].array
    # Development assumption only. Forward records always override this time.
    result["decision_at"] = result.market_close + pd.Timedelta(minutes=17)
    if "observed" in result:
        actual = result.observed.notna()
        result.loc[actual, "decision_at"] = pd.to_datetime(
            result.loc[actual, "observed"], utc=True, format="mixed"
        )
    return result


def assemble(records, gold, rates, fetched, *, offline=False):
    """Fetch must start after confirmation. No pending cache is ever promoted by age."""
    frozen = seed()
    effective = fetched.tz_convert(TZ)
    today = effective.normalize().tz_localize(None)
    sessions = schedule(ANCHOR, max(today, ANCHOR) + pd.Timedelta(days=14))
    expected = sessions.index[sessions.market_close + CLOSE_BUFFER <= fetched]
    if not len(expected):
        raise RuntimeError("Clock predates snapshot")
    prior = pd.DatetimeIndex([r["date"] for r in records])
    if len(prior) and not prior.equals(expected[1 : 1 + len(prior)]):
        raise RuntimeError("Ledger contains gaps, duplicates or future dates")
    additions = []
    preview = None
    if not offline:
        if gold is None or rates is None or gold.empty or rates.empty:
            raise RuntimeError("Live gold and rate responses required")
        if not gold.index.is_unique or not gold.index.is_monotonic_increasing or gold.index.hasnans:
            raise ValueError("Invalid gold date sequence")
        if not rates.index.is_unique or not rates.index.is_monotonic_increasing or rates.index.hasnans:
            raise ValueError("Invalid rate date sequence")
        if gold.index[-1] > today or rates.index[-1] > today:
            raise ValueError("Future-dated feed")
        required = expected[len(prior) :]
        if not required.isin(gold.index).all():
            raise RuntimeError("Fresh response missing a required session or prior close")
        # A price discontinuity at the join must be investigated, not silently spliced.
        anchor = records[-1]["input"]["gold_close"] if records else frozen.gold_close.iloc[-1]
        validate(gold.loc[required])
        if abs(gold.at[required[0], "gold_close"] / anchor - 1) > 0.05:
            raise ValueError("Unexplained vendor revision at history join")
        latest = gold.index[-1]
        if latest > expected[-1]:
            if latest not in sessions.index or sessions.at[latest, "market_open"] > fetched:
                raise ValueError("Unknown or unopened session")
            validate(gold.loc[[latest]])
            preview = dict(date=str(latest.date()), price=float(gold.at[latest, "gold_close"]))
        valid_rates = rates.cash_yield_pct.dropna()
        if valid_rates.empty or (today - valid_rates.index[-1]).days > 10:
            raise ValueError("Stale Treasury series")
        for date in required[1:]:
            ix = valid_rates.index.asof(date)
            if pd.isna(ix) or (date - ix).days > 10 or not -5 <= valid_rates.loc[ix] <= 30:
                raise ValueError(f"Missing or invalid Treasury observation for {date}")
            item = {k: float(gold.at[date, k]) for k in OHLC}
            item.update(cash_yield_pct=float(valid_rates.loc[ix]), yield_date=str(ix.date()), source="GC")
            additions.append(dict(date=str(date.date()), input=item, fetchedAt=fetched.isoformat()))
    all_records = records + additions
    if all_records:
        tail = pd.DataFrame(
            [dict(**r["input"], observed=r.get("decisionAt", r["fetchedAt"])) for r in all_records],
            index=pd.DatetimeIndex([r["date"] for r in all_records], name="date"),
        )
        validate(tail)
        tail["yield_date"] = pd.to_datetime(tail.yield_date)
        age = (tail.index - tail["yield_date"]).dt.days
        if not (
            age.between(0, 10).all()
            and tail.cash_yield_pct.between(-5, 30).all()
            and tail.source.eq("GC").all()
        ):
            raise ValueError("Invalid frozen input provenance")
        tail["quarantined_open"] = False
        frozen = pd.concat([frozen, tail])
    if not offline and frozen.index[-1] != expected[-1]:
        raise ValueError("Incomplete confirmed history")
    return attach_clock(frozen), additions, preview
