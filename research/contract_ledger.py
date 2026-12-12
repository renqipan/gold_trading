"""Optional GC/MGC variation-margin reconciliation, independent of daily site data."""

import argparse
import math
import re

import pandas as pd

MULTIPLIER = {"GC": 100, "MGC": 10}


def reconcile(rows, capital):
    """One row per session and contract. Inputs are observed fills, never continuous prices."""
    if rows.empty or not math.isfinite(capital) or capital <= 0:
        raise ValueError("Positive account balance and daily contract records required")
    if rows.duplicated(["date", "contract"]).any() or not rows.date.is_monotonic_increasing:
        raise ValueError("Duplicate or unordered session/contract")
    inventory = {}
    results = []
    for date, day in rows.groupby("date", sort=False, dropna=False):
        if pd.isna(date) or set(inventory).difference(day.contract):
            raise ValueError("Missing date or settlement for an open position")
        pnl = costs = exposure = initial = maintenance = 0.0
        for row in day.itertuples():
            match = re.fullmatch(r"(M?GC)[FGHJKMNQUVXZ][0-9]{2,4}", row.contract)
            if not match:
                raise ValueError("Expected a dated GC/MGC contract")
            mult = MULTIPLIER[match.group(1)]
            old, previous = inventory.pop(row.contract, (0, 0.0))
            values = (
                row.settle,
                row.buy_lots,
                row.sell_lots,
                row.fees,
                row.initial_margin,
                row.maintenance_margin,
            )
            if not all(math.isfinite(x) and x >= 0 for x in values) or not row.settle > 0:
                raise ValueError("Invalid prices, fees or margin")
            if not row.initial_margin >= row.maintenance_margin > 0:
                raise ValueError("Invalid margin schedule")
            if not all(float(n).is_integer() for n in [row.buy_lots, row.sell_lots]):
                raise ValueError("Fractional lots")
            lots = old + row.buy_lots - row.sell_lots
            if lots < 0:
                raise ValueError("Short end-of-day position")
            pnl += old * mult * (row.settle - previous)
            for signed, fill in [(row.buy_lots, row.buy_vwap), (-row.sell_lots, row.sell_vwap)]:
                if signed:
                    if not math.isfinite(fill) or fill <= 0:
                        raise ValueError("Missing executed VWAP")
                    pnl += signed * mult * (row.settle - fill)
            costs += row.fees
            if lots:
                inventory[row.contract] = (lots, row.settle)
                exposure += lots * mult * row.settle
                initial += lots * row.initial_margin
                maintenance += lots * row.maintenance_margin
        capital += pnl - costs
        results.append(
            dict(
                date=date,
                variation=pnl,
                fees=costs,
                equity=capital,
                notional=exposure,
                initial_margin=initial,
                maintenance_margin=maintenance,
                maintenance_breach=capital < maintenance,
                initial_shortfall=capital < initial,
                over_one_x=exposure > capital,
            )
        )
    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fills")
    parser.add_argument("--capital", required=True, type=float)
    args = parser.parse_args()
    orders = pd.read_csv(args.fills, parse_dates=["date"])
    print(reconcile(orders, args.capital).to_csv(index=False), end="")
