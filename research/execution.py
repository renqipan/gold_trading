"""V2 daily simulation. Fractional proxy units, no broker connectivity."""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Order:
    kind: str
    created: pd.Timestamp
    due: pd.Timestamp
    quantity: float
    atr: float
    ceiling: float
    target: float
    decision_at: pd.Timestamp
    scaled: bool = False


def simulate(frame, cfg, *, cost_bps=8.0, exit_style="fixed", delay=2):
    """Rows carry exchange times and the original decision time, even on replay."""
    frame = frame.loc[frame.market_open.notna()]
    if frame.empty or delay not in (2, 3) or not 0 <= cost_bps < 10000:
        raise ValueError("Invalid simulation window, execution delay or cost")
    if exit_style not in {"fixed", "split", "trail"}:
        raise ValueError("Unknown exit style")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Invalid session sequence")
    if not np.isfinite(frame.cash_yield_pct).all():
        raise ValueError("Invalid cash yield")
    cost = cost_bps / 10000
    cash = equity = peak = risk_peak = 1.0
    units = earned = target = 0.0
    entry = stop = profit = entry_atr = np.nan
    trailing = False
    pending = None
    streak = cooldown = 0
    reduced = False
    previous = None
    previous_close = yield_pct = np.nan
    rows = []
    trail_queue = []

    for date, bar in frame.iterrows():
        op, high, low, close = (float(bar["gold_" + k]) for k in ("open", "high", "low", "close"))
        known_open = np.isfinite(op)
        if (
            not (0 < low <= close <= high and math.isfinite(high))
            or (known_open and not low <= op <= high)
            or (not known_open and not bar.get("quarantined_open", False))
        ):
            raise ValueError(f"Invalid OHLC on {date}")
        before = equity
        interest = rf = turnover = 0.0
        buy = sell = rate = np.nan
        actions, reasons = [], []
        executed = None
        if previous is not None:
            rate = max(yield_pct - cfg.cash_yield_haircut_bps / 100, 0.0)
            rf = (1 + rate / 100) ** ((date - previous).days / 365) - 1
            interest = cash * rf if cfg.cash_yield_enabled else 0.0
            cash += interest
            earned += interest

        def dispose(qty, price, reason, actions=actions, reasons=reasons, before=before):
            nonlocal cash, units, turnover, sell, stop, profit, entry
            nonlocal target, streak, pending, trailing, reduced
            sell = price
            actions.append("卖出" if qty == units else "减仓")
            reasons.append(reason)
            cash += qty * price * (1 - cost)
            turnover += qty * price / before
            units -= qty
            if units == 0:
                stop = profit = entry = np.nan
                target = streak = 0
                pending = None
                trailing = reduced = False
                trail_queue.clear()

        # Only pre-existing orders can trade on the opening print.
        if pending and date >= pending.due:
            order, pending = pending, None
            if pd.isna(bar.market_open) or order.decision_at >= bar.market_open:
                raise RuntimeError("Non-causal order")
            if not known_open or (order.kind == "buy" and date != order.due):
                reasons.append("unavailable_open")
                if order.kind != "buy":
                    pending = order
            elif order.kind == "buy":
                if op <= order.ceiling and op > cfg.stop_atr_multiple * order.atr:
                    units = order.quantity
                    cash -= units * op * (1 + cost)
                    turnover += units * op / before
                    entry = buy = op
                    target, entry_atr = order.target, order.atr
                    stop = op - cfg.stop_atr_multiple * entry_atr if cfg.atr_stop_enabled else np.nan
                    trailing = exit_style == "trail"
                    profit = (
                        np.nan
                        if trailing or not cfg.atr_profit_enabled
                        else op + cfg.profit_atr_multiple * entry_atr
                    )
                    reduced = order.scaled
                    actions.append("买入")
                    executed = order
                else:
                    reasons.append("opening_limit_cancel")
            else:
                dispose(min(order.quantity, units), op, order.kind)
                reduced = units > 0
                executed = order

        while trail_queue and trail_queue[0][0] <= date:
            stop = max(stop, trail_queue.pop(0)[1])

        # Stop first on ambiguous bars. Never fill using quarantined opens.
        if units:
            gap_profit = known_open and op >= profit
            if low <= stop and not gap_profit:
                fill = min(stop, op) if known_open else low
                dispose(units, fill, "atr_stop" if fill == stop else "stop_gap_or_unknown")
            elif high >= profit:
                split = exit_style == "split"
                dispose(units / 2 if split else units, op if gap_profit else profit, "atr_take_profit")
                if split:
                    trailing, profit = True, np.nan
            if units and trailing and bar.decision_at < bar[f"due_open_{delay}"]:
                # Trail updates obey the same information delay as entry orders.
                trail_queue.append((bar[f"due_{delay}"], close - cfg.stop_atr_multiple * entry_atr))

        cash = 0.0 if abs(cash) < 1e-13 else cash
        equity = cash + units * close
        if not (cash >= 0 and units >= 0 and 0 < equity < np.inf):
            raise RuntimeError(f"Cash/units invariant failed on {date}")
        position = units * close / equity
        peak = max(peak, equity)
        if cooldown:
            cooldown -= 1
            if not cooldown:
                risk_peak = equity
        risk_peak = max(risk_peak, equity)
        dd = 1 - equity / risk_peak
        if dd >= cfg.max_drawdown_hard and not cooldown:
            cooldown = cfg.hard_drawdown_cooldown_days
        soft = dd >= cfg.max_drawdown_soft
        if not soft:
            reduced = False
        if cooldown and pending and pending.kind == "buy":
            pending = None
        adverse = bar.market_state in ("熊市", "恐慌") and close < bar.sma_60
        streak = streak + 1 if units and adverse and cfg.hmm_exit_enabled else 0
        # Use the exchange calendar, not the next observed row. Late decisions expire.
        due = bar[f"due_{delay}"]
        timely = bar.decision_at < bar[f"due_open_{delay}"]
        if units and (cooldown or streak >= cfg.hmm_exit_confirmation_days):
            if timely and not pending:
                pending = Order(
                    "hard_exit" if cooldown else "hmm_exit", date, due, units, 0.0, 0.0, 0.0, bar.decision_at
                )
        elif units and soft and not reduced and not pending and timely:
            fraction = cfg.live_soft_drawdown_position
            pending = Order(
                "reduce", date, due, units * (1 - fraction), 0.0, 0.0, position * fraction, bar.decision_at
            )
        elif not units and not pending and not cooldown and bar.tb_accepted_event and timely:
            # Fix quantity at signal time. One ATR opening limit reserves cash for gaps.
            ceiling = close + bar.atr
            scale = cfg.live_soft_drawdown_position if soft else 1.0
            budget = min(cfg.max_single_loss, bar.trend_risk_budget)
            risk = cfg.stop_atr_multiple * bar.atr + 2 * ceiling * cost
            if math.isfinite(risk) and bar.atr > 0 and budget > 0:
                qty = scale * min(
                    cash * min(cfg.max_position, cfg.max_leverage) / (ceiling * (1 + cost)),
                    equity * budget / risk,
                )
                pending = Order(
                    "buy", date, due, qty, bar.atr, ceiling, qty * close / equity, bar.decision_at, soft
                )

        kind = pending.kind if pending else ""
        desired = pending.target if pending else position
        if pending:
            verb = {"buy": "买入", "reduce": "减仓"}.get(kind, "卖出")
            guide = f"{verb}（{pending.due.date()} 开盘模拟）"
            raw = {"buy": "long_pending", "reduce": "reduce_pending"}.get(kind, "flat_pending")
        elif cooldown:
            guide, raw = f"回撤冷却（剩余 {cooldown} 日）", "risk_halted"
        else:
            guide, raw = ("持有", "long") if units else ("卖出/空仓", "flat")
        rows.append(
            dict(
                date=date,
                equity=equity,
                strategy_ret=equity / before - 1,
                drawdown=equity / peak - 1,
                benchmark_ret=close / previous_close - 1 if previous is not None else 0.0,
                position=position,
                desired_position=desired,
                cash=cash,
                units=units,
                cash_interest=interest,
                cash_interest_earned=earned,
                cash_yield_pct_used=rate,
                risk_free_return=rf,
                turnover=turnover,
                entry_fill_price=buy,
                exit_fill_price=sell,
                entry_price=entry,
                entry_target_fraction=target,
                stop_price=stop,
                atr_stop=stop,
                take_profit_price=profit,
                tb_take_profit=profit,
                guide=guide,
                raw_signal=raw,
                execution_action="/".join(actions) or "持有/观望",
                exit_reason="/".join(reasons),
                pending_entry=kind == "buy",
                pending_exit=kind in ("hard_exit", "hmm_exit"),
                pending_reduce=kind == "reduce",
                order_kind=kind,
                order_date=str(pending.due.date()) if pending else None,
                order_units=pending.quantity if pending else 0.0,
                order_limit=pending.ceiling if kind == "buy" else None,
                order_at=pending.decision_at.isoformat() if pending else None,
                order_signal_date=str(pending.created.date()) if pending else None,
                order_atr=pending.atr if pending else None,
                order_scaled=bool(pending and pending.scaled),
                soft_reduced=reduced,
                peak=peak,
                filled_order_at=executed.decision_at.isoformat() if executed else None,
                filled_open_at=bar.market_open.isoformat() if executed else None,
                entry_blocked_by_drawdown=bool(cooldown),
                hard_drawdown_cooldown=cooldown,
                drawdown_scale=0.0 if cooldown else cfg.live_soft_drawdown_position if soft else 1.0,
                risk_peak=risk_peak,
                hmm_streak=streak,
                decision_timely=timely,
            )
        )
        previous, previous_close, yield_pct = date, close, float(bar.cash_yield_pct)
    live = pd.DataFrame(rows).set_index("date")
    live["benchmark_equity"] = (1 + live.benchmark_ret).cumprod()
    return live
