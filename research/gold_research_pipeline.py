from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from importlib.metadata import version
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from hmmlearn.hmm import GaussianHMM
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if __package__:
    from . import confirmed
else:
    import confirmed

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DATA = ROOT / "public" / "data"
LOCAL_LOGS = ROOT / "local_logs"
RAW_DATA = ROOT / "data" / "raw"
LEDGER_NAME = "gold_forward_v2.json"
LEGACY_SHA = "5679f0b342652af53acec52a926669fc55cd368b708609fe8f7fac5b6e5b331f"
OFFLINE_MODE = False
ACTIVE_STRATEGY = "V1"
FORMAL_STRATEGY_VERSION = "2026-12-12-v1-net-risk"
EXECUTION_ENGINE_VERSION = "v1-next-open-net-risk"

REQUEST_USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
]


@dataclass(frozen=True)
class RiskConfig:
    train_end_date: str = "2021-02-23"
    validation_end_date: str = "2023-02-27"
    forward_holdout_start_date: str = confirmed.START
    max_position: float = 1.0
    max_leverage: float = 1.0
    long_only: bool = True
    max_single_loss: float = 0.14
    dynamic_trend_risk_enabled: bool = True
    normal_trend_risk_budget: float = 0.10
    strong_trend_risk_budget: float = 0.14
    strong_trend_ret_120_threshold: float = 0.12
    max_drawdown_soft: float = 0.18
    max_drawdown_hard: float = 0.30
    hard_drawdown_cooldown_days: int = 63
    atr_window: int = 14
    meta_event_gap_days: int = 5
    cusum_threshold_mult: float = 0.8
    hmm_feature_policy: str = "gold_core"
    hmm_retrain_every_days: int = 252
    hmm_exit_confirmation_days: int = 20
    profit_atr_multiple: float = 10.0
    stop_atr_multiple: float = 6.0
    atr_stop_enabled: bool = True
    atr_profit_enabled: bool = True
    hmm_exit_enabled: bool = True
    realistic_cost_bps: float = 8.0
    cash_yield_enabled: bool = True
    cash_yield_haircut_bps: float = 50.0
    live_soft_drawdown_position: float = 0.5
    live_hard_drawdown_position: float = 0.0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"Non-finite risk parameter: {name}")
        for name in (
            "atr_window",
            "hmm_retrain_every_days",
            "hmm_exit_confirmation_days",
            "meta_event_gap_days",
            "hard_drawdown_cooldown_days",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 <= self.realistic_cost_bps < 10000 or self.cusum_threshold_mult <= 0:
            raise ValueError("Invalid cost or CUSUM threshold")
        if not (
            0 < self.max_single_loss <= 1
            and 0 < self.normal_trend_risk_budget <= 1
            and 0 < self.strong_trend_risk_budget <= 1
            and self.stop_atr_multiple > 0
            and self.profit_atr_multiple > 0
            and 0 < self.max_drawdown_soft < self.max_drawdown_hard <= 1
            and self.hard_drawdown_cooldown_days > 0
        ):
            raise ValueError("Invalid risk parameters")
        if not 0 < self.live_soft_drawdown_position < 1 or self.live_hard_drawdown_position != 0:
            raise ValueError("Invalid drawdown targets")
        if not self.long_only:
            raise ValueError("The formal gold strategy is long-only")
        if not 0 < self.max_position <= 1.0:
            raise ValueError("max_position must be in (0, 1] for an unlevered strategy")
        if not 0 < self.max_leverage <= 1.0:
            raise ValueError("max_leverage must be in (0, 1] for an unlevered strategy")
        if self.hmm_feature_policy != "gold_core":
            raise ValueError("The formal HMM feature policy is fixed to gold_core")
        if self.cash_yield_haircut_bps < 0:
            raise ValueError("cash_yield_haircut_bps must be non-negative")


STATE_TO_CODE = {
    "牛市": "s1",
    "熊市": "s2",
    "震荡": "s3",
    "恐慌": "s4",
}


def browser_headers(referer: str = "https://quote.eastmoney.com/") -> dict[str, str]:
    return {
        "User-Agent": random.choice(REQUEST_USER_AGENTS),
        "Accept": "application/json, text/javascript, */*; q=0.01",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        "Cache-Control": "no-cache",
        "Pragma": "no-cache",
        "Connection": "keep-alive",
        "Referer": referer,
        "Sec-Fetch-Dest": "empty",
        "Sec-Fetch-Mode": "cors",
        "Sec-Fetch-Site": "same-site",
    }


def compact_error(text: str, max_length: int = 220) -> str:
    line = " ".join(text.strip().split())
    if len(line) <= max_length:
        return line
    return f"{line[:max_length].rstrip()}..."


def json_safe(value: Any) -> Any:
    """Convert numpy scalars and non-finite values to strict JSON types."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json_atomic(path: Path, payload: Any, *, indent: int | None = None) -> None:
    """Replace a published JSON file atomically after strict serialization succeeds."""
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(
        json.dumps(
            json_safe(payload),
            ensure_ascii=False,
            indent=indent,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def random_request_pause(attempt: int) -> None:
    if attempt == 0:
        time.sleep(random.uniform(0.20, 0.70))
        return
    backoff = min(6.0, 0.75 * (2 ** (attempt - 1)))
    time.sleep(backoff + random.uniform(0.25, 1.10))


def curl_text(full_url: str, headers: dict[str, str], timeout: int) -> str:
    command = [
        "curl",
        "-q",
        "-L",
        "--silent",
        "--show-error",
        "--fail",
        "--compressed",
        "--http1.1",
        "--retry",
        "2",
        "--retry-delay",
        "1",
        "--max-time",
        str(timeout),
        "--noproxy",
        "*",
    ]
    for name, value in headers.items():
        command.extend(["-H", f"{name}: {value}"])
    command.append(full_url)

    result = subprocess.run(command, text=True, capture_output=True, timeout=timeout + 5)
    if result.returncode != 0:
        stderr = compact_error(result.stderr)
        raise RuntimeError(f"curl exit {result.returncode}: {stderr}")
    return result.stdout


def request_text(url: str, timeout: int = 20, attempts: int = 3) -> str:
    if OFFLINE_MODE:
        raise RuntimeError("offline mode")
    last_error: Exception | None = None
    with requests.Session() as session:
        session.trust_env = False
        for attempt in range(attempts):
            random_request_pause(attempt)
            headers = browser_headers(referer=url)
            try:
                response = session.get(url, headers=headers, timeout=(5, timeout))
                response.raise_for_status()
                return response.text
            except Exception as exc:
                last_error = exc
    try:
        return curl_text(url, browser_headers(referer=url), timeout)
    except Exception as exc:
        raise RuntimeError(f"text request failed after retries: {last_error}; curl fallback: {exc}") from exc


def fetch_gold_market_history() -> tuple[pd.DataFrame, str]:
    """Fetch current COMEX GC rows from the production Sina/AkShare endpoint."""
    import akshare as ak

    if OFFLINE_MODE:
        raise RuntimeError("No remote quotes during offline replay")
    fresh = ak.futures_foreign_hist(symbol="GC").copy()
    source = "AkShare/Sina COMEX gold continuous GC extension"
    fresh["date"] = pd.to_datetime(fresh["date"], errors="coerce")
    fresh = fresh.set_index("date")
    keep = [column for column in ["open", "close", "high", "low", "volume", "amount"] if column in fresh]
    fresh = fresh[keep].rename(columns={column: f"gold_{column}" for column in keep})
    return fresh, source


def fetch_fred_series(series_id: str, column_name: str, since=None) -> pd.DataFrame:
    if OFFLINE_MODE:
        raise RuntimeError(f"offline mode: use cached FRED {series_id}")
    # Avoid pulling decades of observations on every refresh. Include any missed sessions.
    today = pd.Timestamp.now(tz=confirmed.TZ).tz_localize(None).normalize()
    start = today.replace(day=1) - pd.offsets.MonthBegin(1)
    if since is not None:
        start = min(start, pd.Timestamp(since))
    url = (
        f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        f"&cosd={start.date()}&coed={today.date()}"
    )
    text = request_text(url, timeout=15, attempts=2)
    frame = pd.read_csv(StringIO(text))
    if "observation_date" not in frame or series_id not in frame:
        raise RuntimeError(f"Unexpected FRED schema for {series_id}")
    date_column, value_column = "observation_date", series_id
    frame = frame.rename(columns={date_column: "date", value_column: column_name})
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame[column_name] = pd.to_numeric(frame[column_name].replace(".", np.nan), errors="coerce")
    return frame[["date", column_name]].set_index("date")


def compute_atr(frame: pd.DataFrame, prefix: str = "gold", window: int = 14) -> pd.Series:
    high = frame[f"{prefix}_high"]
    low = frame[f"{prefix}_low"]
    close = frame[f"{prefix}_close"]
    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.rolling(window).mean()


def risk_position_size(
    entry_price: float,
    atr: float,
    config: RiskConfig,
    risk_budget: float | None = None,
    *,
    cost_bps: float | None = None,
) -> float:
    """Cap portfolio loss at the configured fraction if the initial ATR stop is hit."""
    if not np.isfinite(entry_price) or entry_price <= 0 or not np.isfinite(atr) or atr <= 0:
        return 0.0
    cost = (config.realistic_cost_bps if cost_bps is None else cost_bps) / 10000
    if not 0 <= cost < 1:
        raise ValueError("Invalid sizing cost")
    # Per unit loss on a fill at the planned stop is P - S + fee * (P + S).
    distance = config.stop_atr_multiple * atr
    stop_risk_fraction = (distance + cost * (entry_price + max(entry_price - distance, 0))) / entry_price
    budget = (
        config.max_single_loss if risk_budget is None else min(config.max_single_loss, float(risk_budget))
    )
    risk_limited = budget / stop_risk_fraction if stop_risk_fraction > 0 else 0.0
    return float(max(0.0, min(config.max_position, config.max_leverage, risk_limited)))


def trend_risk_budget(row: Any, config: RiskConfig) -> float:
    if not config.dynamic_trend_risk_enabled:
        return config.max_single_loss
    ret_120 = row.get("ret_120", np.nan) if isinstance(row, pd.Series) else getattr(row, "ret_120", np.nan)
    close = (
        row.get("gold_close", np.nan) if isinstance(row, pd.Series) else getattr(row, "gold_close", np.nan)
    )
    sma_120 = row.get("sma_120", np.nan) if isinstance(row, pd.Series) else getattr(row, "sma_120", np.nan)
    strong = (
        np.isfinite(ret_120)
        and np.isfinite(close)
        and np.isfinite(sma_120)
        and ret_120 >= config.strong_trend_ret_120_threshold
        and close > sma_120
    )
    return min(
        config.max_single_loss, config.strong_trend_risk_budget if strong else config.normal_trend_risk_budget
    )


def build_features(data: pd.DataFrame, config: RiskConfig) -> pd.DataFrame:
    """Build only the features consumed by the adopted strategy and website."""
    frame = data.copy()
    close = frame["gold_close"]
    frame["ret_1"] = close.pct_change()
    for window in [5, 20, 60, 120]:
        frame[f"ret_{window}"] = close.pct_change(window)
        frame[f"sma_{window}"] = close.rolling(window).mean()
    frame["sma_gap_60"] = close / frame["sma_60"] - 1
    frame["vol_20"] = frame["ret_1"].rolling(20).std() * math.sqrt(252)
    frame["atr"] = compute_atr(frame, window=config.atr_window)
    frame["atr_pct"] = frame["atr"] / close
    frame["drawdown_120"] = close / close.rolling(120).max() - 1
    return frame


def hmm_feature_columns(frame: pd.DataFrame, policy: str = "gold_core") -> list[str]:
    if policy != "gold_core":
        raise ValueError(f"unknown HMM feature policy: {policy}")
    return [
        column for column in ["ret_20", "vol_20", "sma_gap_60", "drawdown_120"] if column in frame.columns
    ]


def fit_hmm(
    frame: pd.DataFrame,
    train_mask: pd.Series,
    feature_cols: list[str] | None = None,
    feature_policy: str = "gold_core",
) -> tuple[Pipeline, dict[int, str], pd.DataFrame]:
    cols = feature_cols or [
        column
        for column in hmm_feature_columns(frame, feature_policy)
        if frame.loc[train_mask, column].notna().sum() >= 300
    ]
    if len(cols) < 4:
        raise RuntimeError(f"Not enough usable HMM features: {cols}")
    hmm_frame = frame[cols].copy()
    train_data = hmm_frame.loc[train_mask].dropna()
    if len(train_data) < 300:
        raise RuntimeError("Not enough data for HMM training")

    model = GaussianHMM(
        n_components=4,
        covariance_type="diag",
        n_iter=200,
        tol=1e-4,
        random_state=42,
    )
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("hmm", model),
        ]
    )
    transformed = pipe[:-1].fit_transform(train_data)
    pipe.named_steps["hmm"].fit(transformed)

    all_transformed = pipe[:-1].transform(hmm_frame)
    hmm = pipe.named_steps["hmm"]
    covars = hmm.covars_
    if covars.ndim == 3:
        covars = np.array([np.diag(covar) for covar in covars])
    covars = np.maximum(covars, 1e-6)
    log_emissions = []
    for state in range(hmm.n_components):
        diff = all_transformed - hmm.means_[state]
        log_det = np.log(covars[state]).sum()
        quad = (diff * diff / covars[state]).sum(axis=1)
        log_emissions.append(-0.5 * (log_det + quad))
    log_emissions_array = np.vstack(log_emissions).T
    log_emissions_array = log_emissions_array - log_emissions_array.max(axis=1, keepdims=True)
    emissions = np.exp(log_emissions_array)
    emissions = np.maximum(emissions, 1e-12)

    posterior = np.zeros_like(emissions)
    previous = np.maximum(hmm.startprob_, 1e-12)
    previous = previous / previous.sum()
    transition = np.maximum(hmm.transmat_, 1e-12)
    transition = transition / transition.sum(axis=1, keepdims=True)
    for i, emission in enumerate(emissions):
        prior = previous if i == 0 else previous @ transition
        filtered = prior * emission
        total = filtered.sum()
        if not np.isfinite(total) or total <= 0:
            filtered = np.full(hmm.n_components, 1.0 / hmm.n_components)
        else:
            filtered = filtered / total
        posterior[i] = filtered
        previous = filtered
    hidden = posterior.argmax(axis=1)

    state_stats = []
    temp = frame.copy()
    temp["hmm_raw_state"] = hidden
    usable_train_mask = train_mask & hmm_frame.notna().all(axis=1)
    for state in range(4):
        subset = temp.loc[usable_train_mask & (temp["hmm_raw_state"] == state)]
        state_stats.append(
            {
                "state": state,
                "ret20": subset["ret_20"].mean(),
                "vol20": subset["vol_20"].mean(),
                "drawdown": subset["drawdown_120"].mean(),
                "trend": subset["sma_gap_60"].mean(),
                "count": int(len(subset)),
            }
        )
    stats = pd.DataFrame(state_stats).fillna(0)

    panic_state = stats.sort_values("vol20", ascending=False).iloc[0]["state"].item()
    remaining = stats[stats["state"] != panic_state].copy()
    bull_state = remaining.sort_values(["trend", "ret20"], ascending=False).iloc[0]["state"].item()
    remaining = remaining[remaining["state"] != bull_state]
    bear_state = remaining.sort_values(["trend", "ret20"], ascending=True).iloc[0]["state"].item()
    range_state = remaining[remaining["state"] != bear_state].iloc[0]["state"].item()

    mapping = {
        int(bull_state): "牛市",
        int(bear_state): "熊市",
        int(range_state): "震荡",
        int(panic_state): "恐慌",
    }

    state_frame = pd.DataFrame(index=frame.index)
    state_frame["hmm_raw_state"] = hidden
    state_frame["market_state"] = state_frame["hmm_raw_state"].map(mapping)
    state_frame["market_state_code"] = state_frame["market_state"].map(STATE_TO_CODE)
    for raw_state in range(4):
        label = mapping[raw_state]
        state_frame[f"hmm_prob_{STATE_TO_CODE[label]}"] = posterior[:, raw_state]

    return pipe, mapping, state_frame


def fit_hmm_walk_forward(
    frame: pd.DataFrame,
    initial_train_end: pd.Timestamp,
    retrain_every_days: int,
    feature_policy: str = "gold_core",
) -> tuple[Pipeline, dict[int, str], pd.DataFrame]:
    """Generate HMM states using only information available before each prediction block."""
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique or retrain_every_days <= 0:
        raise ValueError("Invalid HMM calendar or retraining interval")
    initial_mask = pd.Series(frame.index <= initial_train_end, index=frame.index)
    fixed_feature_cols = [
        column
        for column in hmm_feature_columns(frame, feature_policy)
        if frame.loc[initial_mask, column].notna().sum() >= 300
    ]
    latest_pipe, latest_mapping, initial_states = fit_hmm(
        frame,
        initial_mask,
        fixed_feature_cols,
        feature_policy,
    )
    diagnostics: list[dict[str, Any]] = []

    def record_diagnostic(
        cutoff: pd.Timestamp,
        pipe: Pipeline,
        mapping: dict[int, str],
        states: pd.DataFrame,
        mask: pd.Series,
    ) -> None:
        usable_index = frame.loc[mask, fixed_feature_cols].dropna().index
        occupancy = states.loc[usable_index, "market_state"].value_counts(normalize=True)
        hmm_model = pipe.named_steps["hmm"]
        diagnostics.append(
            {
                "cutoff": str(cutoff.date()),
                "feature_policy": feature_policy,
                "feature_count": len(fixed_feature_cols),
                "features": "|".join(fixed_feature_cols),
                "train_rows": int(len(usable_index)),
                "train_start": str(usable_index.min().date()) if len(usable_index) else None,
                "train_end": str(usable_index.max().date()) if len(usable_index) else None,
                "converged": bool(hmm_model.monitor_.converged),
                "bull_occupancy": float(occupancy.get("牛市", 0.0)),
                "bear_occupancy": float(occupancy.get("熊市", 0.0)),
                "range_occupancy": float(occupancy.get("震荡", 0.0)),
                "panic_occupancy": float(occupancy.get("恐慌", 0.0)),
                "state_mapping": json.dumps(mapping, ensure_ascii=False, sort_keys=True),
                "transition_matrix": json.dumps(hmm_model.transmat_.round(8).tolist()),
            }
        )

    record_diagnostic(initial_train_end, latest_pipe, latest_mapping, initial_states, initial_mask)
    state_columns = list(initial_states.columns)
    result = initial_states.copy()
    result.loc[frame.index > initial_train_end, state_columns] = np.nan
    start_pos = frame.index.searchsorted(initial_train_end, side="right")

    for pred_start in range(start_pos, len(frame.index), retrain_every_days):
        pred_end = min(pred_start + retrain_every_days, len(frame.index))
        cutoff = frame.index[pred_start - 1]
        if pred_start == start_pos:
            candidate_states = initial_states
        else:
            expanding_mask = pd.Series(frame.index <= cutoff, index=frame.index)
            latest_pipe, latest_mapping, candidate_states = fit_hmm(
                frame,
                expanding_mask,
                fixed_feature_cols,
                feature_policy,
            )
            record_diagnostic(cutoff, latest_pipe, latest_mapping, candidate_states, expanding_mask)
        block_index = frame.index[pred_start:pred_end]
        result.loc[block_index, state_columns] = candidate_states.loc[block_index, state_columns]

    result["hmm_raw_state"] = pd.to_numeric(result["hmm_raw_state"], errors="coerce").astype("Int64")
    result.attrs["hmm_diagnostics"] = diagnostics
    result.attrs["hmm_feature_columns"] = fixed_feature_cols
    return latest_pipe, latest_mapping, result


def primary_long_signal(frame: pd.DataFrame) -> pd.Series:
    """Return the single adopted 120-day trend entry regime."""
    return (frame["gold_close"] > frame["sma_120"]) | (
        (frame["sma_20"] > frame["sma_60"]) & (frame["sma_60"] > frame["sma_120"])
    )


def make_cusum_events(
    frame: pd.DataFrame,
    signal: pd.Series,
    threshold_mult: float,
    min_gap: int,
) -> pd.Series:
    """Sample absolute price shocks while the adopted trend regime is active."""
    returns = frame["gold_close"].pct_change().fillna(0)
    daily_vol = returns.ewm(span=50, adjust=False).std().replace(0, np.nan).ffill()
    events = pd.Series(False, index=frame.index)
    s_pos = 0.0
    s_neg = 0.0
    last_pos = -10_000
    for pos, date in enumerate(frame.index):
        if not bool(signal.loc[date]) or not np.isfinite(daily_vol.loc[date]):
            s_pos = 0.0
            s_neg = 0.0
            continue
        ret = float(returns.loc[date])
        threshold = float(threshold_mult * daily_vol.loc[date])
        s_pos = max(0.0, s_pos + ret)
        s_neg = min(0.0, s_neg + ret)
        if (s_pos > threshold or abs(s_neg) > threshold) and pos - last_pos >= min_gap:
            events.iloc[pos] = True
            last_pos = pos
            s_pos = 0.0
            s_neg = 0.0
    return events


def make_meta_events(frame: pd.DataFrame, signal: pd.Series, config: RiskConfig) -> pd.Series:
    return make_cusum_events(
        frame,
        signal,
        config.cusum_threshold_mult,
        config.meta_event_gap_days,
    )


def generate_signals(
    frame: pd.DataFrame,
    config: RiskConfig,
) -> pd.DataFrame:
    """Build close-known inputs consumed by the strict next-open execution ledger."""
    signal_frame = frame.copy()
    primary_signal = primary_long_signal(signal_frame)
    events = make_meta_events(signal_frame, primary_signal, config)
    signal_frame["tb_event"] = events
    signal_frame["tb_accepted_event"] = events
    signal_frame["primary_trend_signal"] = primary_signal
    signal_frame["atr_stop_enabled"] = bool(config.atr_stop_enabled)
    signal_frame["atr_profit_enabled"] = bool(config.atr_profit_enabled)
    signal_frame["hmm_exit_enabled"] = bool(config.hmm_exit_enabled)
    signal_frame["target_position_override"] = np.nan
    signal_frame["payoff_ratio"] = config.profit_atr_multiple / config.stop_atr_multiple
    strong_trend = (
        config.dynamic_trend_risk_enabled
        & (signal_frame["gold_close"] > signal_frame["sma_120"])
        & (signal_frame["ret_120"] >= config.strong_trend_ret_120_threshold)
    )
    signal_frame["trend_risk_budget"] = np.where(
        strong_trend,
        config.strong_trend_risk_budget,
        config.normal_trend_risk_budget if config.dynamic_trend_risk_enabled else config.max_single_loss,
    )
    signal_frame["trend_risk_budget"] = signal_frame["trend_risk_budget"].clip(upper=config.max_single_loss)
    return signal_frame


def backtest_next_open(
    signal_frame: pd.DataFrame,
    test_mask: pd.Series,
    config: RiskConfig,
    *,
    cost_bps: float | None = None,
    write_log: bool = True,
    forward_mode: bool = False,
    legacy_price_risk: bool = False,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """V1 next-open model. Forward mode requires an actual, timely decision."""
    bt = signal_frame.loc[test_mask].copy()
    if not forward_mode and "market_open" in bt:
        # Vendor-only rows can warm up features but cannot be sessions or fills.
        bt = bt.loc[bt.market_open.notna()]
    if bt.empty or not bt.index.is_unique or not bt.index.is_monotonic_increasing:
        raise RuntimeError("Invalid simulation window")
    if forward_mode:
        clock = ["decision_at", "market_open", "market_close", "due_open_1", "due_1"]
        if not set(clock).issubset(bt) or bt[clock].isna().any().any():
            raise RuntimeError("Missing forward execution clock")
        if not (
            (bt.market_open < bt.market_close)
            & (bt.market_close + confirmed.CLOSE_BUFFER <= bt.decision_at)
            & (bt.market_close < bt.due_open_1)
            & (bt.index < bt.due_1)
        ).all():
            raise RuntimeError("Invalid forward execution clock")
    if "tb_accepted_event" in bt and not bt.tb_accepted_event.isin([True, False]).all():
        raise ValueError("Missing or invalid entry signal")
    required_ohlc = ["gold_open", "gold_high", "gold_low", "gold_close"]
    missing_ohlc = [column for column in required_ohlc if column not in bt]
    if missing_ohlc:
        raise RuntimeError(f"Strict next-open backtest requires OHLC columns: {missing_ohlc}")
    if config.cash_yield_enabled and (
        "cash_yield_pct" not in bt or not np.isfinite(bt["cash_yield_pct"]).all()
    ):
        raise RuntimeError("Cash-yield-enabled backtest requires point-in-time cash_yield_pct data")
    # The five frozen exceptions keep the original high/low/close. Never invent an open.
    isolated = (
        bt.index.isin(pd.to_datetime(confirmed.BAD_OPENS))
        & bt.get("quarantined_open", False)
        & bt["gold_open"].isna()
        & (not forward_mode)
    )
    for column in required_ohlc:
        invalid_price = ~np.isfinite(bt[column]) | (bt[column] <= 0)
        if column == "gold_open":
            invalid_price &= ~isolated
        if invalid_price.any():
            bad_dates = ", ".join(str(date.date()) for date in bt.index[invalid_price][:5])
            label = "opening prices" if column == "gold_open" else f"{column} prices"
            raise RuntimeError(
                f"Strict next-open backtest requires valid {label}; invalid dates: {bad_dates}"
            )
    invalid_range = (bt["gold_high"] < bt[["gold_open", "gold_close", "gold_low"]].max(axis=1)) | (
        bt["gold_low"] > bt[["gold_open", "gold_close", "gold_high"]].min(axis=1)
    )
    if invalid_range.any():
        bad_dates = ", ".join(str(date.date()) for date in bt.index[invalid_range][:5])
        raise RuntimeError(f"Strict next-open backtest requires internally valid OHLC ranges: {bad_dates}")

    bt["benchmark_ret"] = bt["gold_close"].pct_change().fillna(0)
    equity = 1.0
    peak = 1.0
    risk_peak = 1.0
    cash = 1.0
    cash_interest_earned = 0.0
    previous_date: pd.Timestamp | None = None
    previous_cash_yield_pct = np.nan
    units = 0.0
    stop_price = np.nan
    take_profit_price = np.nan
    entry_price = np.nan
    entry_target_fraction = 0.0
    pending_entry_atr = np.nan
    pending_stop = pending_profit = False
    pending_entry_risk_budget = config.max_single_loss
    pending_entry_target_override = np.nan
    pending_entry = False
    pending_exit = False
    pending_exit_reason = ""
    hmm_exit_streak = 0
    hard_drawdown_cooldown = 0
    rows: list[dict[str, Any]] = []
    trading_cost_bps = config.realistic_cost_bps if cost_bps is None else float(cost_bps)

    if not 0 <= trading_cost_bps < 10000:
        raise ValueError("Trading costs must be finite and in [0, 10000) bps")
    if legacy_price_risk and forward_mode:
        raise ValueError("Price-only risk sizing is a historical comparison only")
    sizing_cost = 0.0 if legacy_price_risk else trading_cost_bps
    pending_at = None
    pending_due = None
    for date, row in bt.iterrows():
        open_price = float(row["gold_open"])
        close_price = float(row["gold_close"])
        equity_before = equity
        cash_interest = 0.0
        risk_free_return = 0.0
        applied_cash_yield_pct = np.nan
        if previous_date is not None and np.isfinite(previous_cash_yield_pct):
            calendar_days = max(int((pd.Timestamp(date) - previous_date).days), 0)
            applied_cash_yield_pct = max(
                float(previous_cash_yield_pct) - config.cash_yield_haircut_bps / 100.0,
                0.0,
            )
            if calendar_days > 0 and applied_cash_yield_pct > 0:
                risk_free_return = (1.0 + applied_cash_yield_pct / 100.0) ** (calendar_days / 365.0) - 1.0
                if config.cash_yield_enabled and cash > 0:
                    cash_interest = cash * risk_free_return
                    cash += cash_interest
                    cash_interest_earned += cash_interest
        turnover = 0.0
        exit_reason = ""
        execution_actions: list[str] = []
        entry_fill_price = np.nan
        exit_fill_price = np.nan

        cost_rate = trading_cost_bps / 10000
        known_open = np.isfinite(open_price)
        due = row.get("due_1")
        decision = row.get("decision_at")
        timely = due is None or decision < row["due_open_1"]
        filled_at = filled_open = None
        if forward_mode and (pending_entry or pending_exit):
            if date != pending_due or not pending_at < row["market_open"]:
                raise RuntimeError("V1 order missing its scheduled opening or submitted too late")
            filled_at, filled_open = pending_at.isoformat(), row["market_open"].isoformat()
        # A missing target session expires a buy, never move it to a later print.
        # Risk exits stay outstanding until the next usable opening.
        entry_expired = pending_entry and (
            not known_open or (pending_due is not None and date != pending_due)
        )
        if entry_expired:
            pending_entry = False
            filled_at = filled_open = None
        if pending_exit and units > 0 and known_open:
            proceeds = units * open_price
            turnover += proceeds / equity_before if equity_before > 0 else 0.0
            cash += proceeds * (1 - cost_rate)
            units = 0.0
            entry_price = np.nan
            entry_target_fraction = 0.0
            stop_price = np.nan
            take_profit_price = np.nan
            hmm_exit_streak = 0
            exit_reason = pending_exit_reason or "next_open_rule_exit"
            exit_fill_price = open_price
            execution_actions.append("卖出")

        if units > 0 and not pending_exit and known_open:
            gap_stop = np.isfinite(stop_price) and open_price <= stop_price
            gap_profit = np.isfinite(take_profit_price) and open_price >= take_profit_price
            if gap_stop or gap_profit:
                proceeds = units * open_price
                turnover += proceeds / equity_before if equity_before > 0 else 0.0
                cash += proceeds * (1 - cost_rate)
                units = 0.0
                entry_price = np.nan
                entry_target_fraction = 0.0
                stop_price = np.nan
                take_profit_price = np.nan
                hmm_exit_streak = 0
                exit_reason = "atr_stop_gap" if gap_stop else "atr_take_profit_gap"
                exit_fill_price = open_price
                execution_actions.append("卖出")

        open_equity = cash + units * open_price if known_open else equity_before
        drawdown_before = open_equity / risk_peak - 1 if known_open else 0.0
        drawdown_scale = 1.0
        if hard_drawdown_cooldown == 0 and drawdown_before <= -config.max_drawdown_hard:
            hard_drawdown_cooldown = config.hard_drawdown_cooldown_days
        if hard_drawdown_cooldown > 0:
            drawdown_scale = config.live_hard_drawdown_position
            hard_drawdown_cooldown -= 1
            if hard_drawdown_cooldown == 0:
                risk_peak = max(open_equity, 1e-12)
        elif drawdown_before <= -config.max_drawdown_soft:
            drawdown_scale = config.live_soft_drawdown_position
        if known_open and units > 0 and drawdown_scale < 1.0:
            target_notional_after_drawdown = entry_target_fraction * drawdown_scale * open_equity
            current_notional = units * open_price
            reduction_notional = max(0.0, current_notional - target_notional_after_drawdown)
            if reduction_notional > 1e-12:
                reduction_units = min(units, reduction_notional / open_price)
                proceeds = reduction_units * open_price
                turnover += proceeds / equity_before if equity_before > 0 else 0.0
                cash += proceeds * (1 - cost_rate)
                units -= reduction_units
                exit_fill_price = open_price
                execution_actions.append("卖出（回撤减仓）")
                exit_reason = "drawdown_risk_reduction"
                if units <= 1e-12:
                    units = 0.0
                    entry_price = np.nan
                    entry_target_fraction = 0.0
                    stop_price = np.nan
                    take_profit_price = np.nan
                    hmm_exit_streak = 0
        if pending_entry and pending_stop and config.stop_atr_multiple * pending_entry_atr > open_price:
            entry_expired = True
            pending_entry = False
            filled_at = filled_open = None
        if pending_entry and (not known_open or drawdown_scale <= 0):
            filled_at = filled_open = None
        if known_open and pending_entry and units <= 0 and drawdown_scale > 0:
            if np.isfinite(pending_entry_target_override):
                base_target_fraction = float(pending_entry_target_override)
            else:
                base_target_fraction = risk_position_size(
                    open_price,
                    pending_entry_atr,
                    config,
                    pending_entry_risk_budget,
                    cost_bps=sizing_cost,
                )
            base_target_fraction = min(
                config.max_position,
                config.max_leverage,
                max(0.0, base_target_fraction),
            )
            target_fraction = base_target_fraction * drawdown_scale
            available_equity = max(cash, 0.0)
            target_notional = target_fraction * available_equity
            notional = min(target_notional, available_equity / (1 + cost_rate))
            entry_cost = notional * cost_rate
            units = notional / open_price if open_price > 0 else 0.0
            entry_price = open_price if units > 0 else np.nan
            entry_target_fraction = base_target_fraction if units > 0 else 0.0
            entry_fill_price = open_price if units > 0 else np.nan
            cash -= notional + entry_cost
            # A fully funded purchase may leave a negative one-ulp residue.
            if abs(cash) <= 4 * math.ulp(available_equity):
                cash = 0.0
            turnover += notional / equity_before if equity_before > 0 else 0.0
            execution_actions.append("买入")
            if np.isfinite(pending_entry_atr):
                stop_price = (
                    open_price - config.stop_atr_multiple * pending_entry_atr if pending_stop else np.nan
                )
                take_profit_price = (
                    open_price + config.profit_atr_multiple * pending_entry_atr if pending_profit else np.nan
                )

        if units > 0:
            hit_stop = np.isfinite(stop_price) and float(row["gold_low"]) <= stop_price
            hit_profit = np.isfinite(take_profit_price) and float(row["gold_high"]) >= take_profit_price
            if hit_stop:
                end_price = stop_price if known_open else float(row["gold_low"])
                exit_reason = "atr_stop"
            elif hit_profit:
                end_price = take_profit_price
                exit_reason = "atr_take_profit"
            else:
                end_price = close_price
            if hit_stop or hit_profit:
                proceeds = units * end_price
                turnover += proceeds / equity_before if equity_before > 0 else 0.0
                cash += proceeds * (1 - cost_rate)
                units = 0.0
                entry_price = np.nan
                entry_target_fraction = 0.0
                stop_price = np.nan
                take_profit_price = np.nan
                hmm_exit_streak = 0
                exit_fill_price = end_price
                execution_actions.append("卖出")

        equity = cash + units * close_price
        if not (
            math.isfinite(equity)
            and equity > 0
            and cash >= 0
            and units >= 0
            and units * close_price <= equity
        ):
            raise RuntimeError(
                f"Long-only cash accounting invariant failed on {date}: cash={cash}, units={units}, equity={equity}"
            )

        strategy_ret = equity / equity_before - 1
        peak = max(peak, equity)
        if hard_drawdown_cooldown == 0:
            risk_peak = max(risk_peak, equity)
        pending_entry = False
        deferred_exit = pending_exit and not known_open and units > 0
        pending_exit = False
        pending_exit_reason = ""
        pending_entry_target_override = np.nan
        target_override = np.nan
        entry_ready = False
        entry_blocked_by_drawdown = False
        pending_entry_drawdown_scale = 1.0

        if units > 0:
            hmm_exit_setup = row["market_state"] in ["熊市", "恐慌"] and close_price < float(row["sma_60"])
            hmm_exit_enabled = bool(row.get("hmm_exit_enabled", config.hmm_exit_enabled))
            hmm_exit_streak = hmm_exit_streak + 1 if hmm_exit_enabled and hmm_exit_setup else 0
            hmm_exit = hmm_exit_enabled and hmm_exit_streak >= config.hmm_exit_confirmation_days
            pending_exit = bool(hmm_exit or deferred_exit)
            if pending_exit:
                pending_exit_reason = "next_open_hmm_exit"
        else:
            target_override = float(row.get("target_position_override", np.nan))
            atr = float(row.get("atr", np.nan))
            entry_ready = (
                np.isfinite(atr) and atr > 0 and (np.isnan(target_override) or 0 < target_override <= 1)
            )
        entry_signal = units <= 0 and bool(row.get("tb_accepted_event", False)) and entry_ready
        entry_blocked_by_drawdown = bool(entry_signal and hard_drawdown_cooldown > 0)
        if entry_signal and not entry_blocked_by_drawdown:
            pending_entry = True
            pending_entry_atr = atr
            pending_stop = bool(row.get("atr_stop_enabled", config.atr_stop_enabled))
            pending_profit = bool(row.get("atr_profit_enabled", config.atr_profit_enabled))
            pending_entry_risk_budget = trend_risk_budget(row, config)
            pending_entry_target_override = target_override
            pending_entry_drawdown_scale = drawdown_scale if drawdown_scale > 0 else 1.0

        missed_signal = not timely and (pending_entry or pending_exit)
        if missed_signal:
            pending_entry = pending_exit = False
            pending_exit_reason = ""
        has_order = pending_entry or pending_exit
        pending_at = decision if has_order else None
        pending_due = due if has_order else None
        position = units * close_price / equity if units > 0 and equity > 0 else 0.0
        if position < -1e-12 or position > 1.0 + 1e-9:
            raise RuntimeError(f"Long-only unlevered position invariant failed on {date}: {position}")
        desired_position = position
        if pending_entry:
            if np.isfinite(pending_entry_target_override):
                desired_position = (
                    min(config.max_position, config.max_leverage, pending_entry_target_override)
                    * pending_entry_drawdown_scale
                )
            else:
                desired_position = (
                    risk_position_size(
                        close_price,
                        pending_entry_atr,
                        config,
                        pending_entry_risk_budget,
                        cost_bps=sizing_cost,
                    )
                    * pending_entry_drawdown_scale
                )
        elif pending_exit:
            desired_position = 0.0
        if entry_blocked_by_drawdown:
            guide = f"回撤冷却（剩余 {hard_drawdown_cooldown} 日）"
            raw_signal = "risk_halted"
        elif pending_exit:
            guide = "卖出（下一交易日开盘）"
            raw_signal = "flat_pending"
        elif pending_entry:
            guide = "买入（下一交易日开盘）"
            raw_signal = "long_pending"
        elif position > 0:
            guide = "持有"
            raw_signal = "long"
        else:
            guide = "卖出/空仓" if not bool(row.get("primary_trend_signal", False)) else "持有/观望"
            raw_signal = "flat" if not bool(row.get("primary_trend_signal", False)) else "hold"

        rows.append(
            {
                "date": date,
                "strategy_ret": strategy_ret,
                "benchmark_ret": row["benchmark_ret"],
                "position": position,
                "desired_position": desired_position,
                "turnover": turnover,
                "cash": cash,
                "cash_interest": cash_interest,
                "cash_interest_earned": cash_interest_earned,
                "cash_yield_pct_used": applied_cash_yield_pct,
                "risk_free_return": risk_free_return,
                "units": units,
                "entry_price": entry_price,
                "entry_target_fraction": entry_target_fraction,
                "entry_fill_price": entry_fill_price,
                "exit_fill_price": exit_fill_price,
                "equity": equity,
                "benchmark_equity": np.nan,
                "drawdown": equity / peak - 1,
                "drawdown_scale": drawdown_scale,
                "hard_drawdown_cooldown": hard_drawdown_cooldown,
                "execution_action": "/".join(execution_actions) if execution_actions else "持有/观望",
                "exit_reason": exit_reason,
                "pending_exit_reason": pending_exit_reason,
                "pending_entry": pending_entry,
                "pending_reduce": False,
                "order_date": str(pending_due.date()) if pending_due is not None else None,
                "order_open_at": row["due_open_1"].isoformat() if has_order and due is not None else None,
                "order_limit": None,
                "order_at": pending_at.isoformat() if pending_at is not None else None,
                "filled_order_at": filled_at,
                "filled_open_at": filled_open,
                "decision_timely": bool(timely),
                "missed_signal": bool(missed_signal),
                "entry_expired": bool(entry_expired),
                "peak": peak,
                "risk_peak": risk_peak,
                "hmm_streak": hmm_exit_streak,
                "pending_exit": pending_exit,
                "entry_blocked_by_drawdown": entry_blocked_by_drawdown,
                "guide": guide,
                "raw_signal": raw_signal,
                "stop_price": stop_price,
                "take_profit_price": take_profit_price,
                "atr_stop": stop_price,
                "tb_take_profit": take_profit_price,
            }
        )
        previous_date = pd.Timestamp(date)
        current_cash_yield = float(row.get("cash_yield_pct", np.nan))
        if np.isfinite(current_cash_yield):
            previous_cash_yield_pct = current_cash_yield
    live = pd.DataFrame(rows).set_index("date")
    live["benchmark_equity"] = (1 + live["benchmark_ret"].fillna(0)).cumprod()
    if write_log:
        live.to_csv(LOCAL_LOGS / "gold_live_execution_v1.csv", encoding="utf-8-sig")
    return live, metrics_for(
        live, trading_cost_bps, "v1-price-risk" if legacy_price_risk else EXECUTION_ENGINE_VERSION
    )


def metrics_for(live, trading_cost_bps, model=EXECUTION_ENGINE_VERSION):
    days = max(len(live), 1)
    total_return = live["equity"].iloc[-1] - 1
    benchmark_return = live["benchmark_equity"].iloc[-1] - 1
    annual_return = live["equity"].iloc[-1] ** (252 / days) - 1
    annual_vol = live["strategy_ret"].std() * math.sqrt(252) if days > 1 else 0.0
    excess_ret = live["strategy_ret"] - live["risk_free_return"]
    sharpe = (
        excess_ret.mean() / excess_ret.std() * math.sqrt(252)
        if excess_ret.std() and np.isfinite(excess_ret.std())
        else 0.0
    )
    active_days = float(((live["position"] > 0) | (live["turnover"] > 0)).mean())
    win_days = live.loc[(live["position"] > 0) | (live["turnover"] > 0), "strategy_ret"]
    downside = excess_ret.clip(upper=0)
    downside_vol = math.sqrt((downside**2).mean() * 252)
    sortino = excess_ret.mean() * 252 / downside_vol if downside_vol and np.isfinite(downside_vol) else 0.0
    max_drawdown = float(live["drawdown"].min())
    calmar = annual_return / abs(max_drawdown) if max_drawdown < 0 else 0.0
    benchmark_drawdown = live["benchmark_equity"] / live["benchmark_equity"].cummax() - 1
    benchmark_vol = live["benchmark_ret"].std() * math.sqrt(252) if days > 1 else 0.0
    benchmark_excess_ret = live["benchmark_ret"] - live["risk_free_return"]
    benchmark_sharpe = (
        benchmark_excess_ret.mean() / benchmark_excess_ret.std() * math.sqrt(252)
        if days > 1 and benchmark_excess_ret.std()
        else 0.0
    )
    metrics = {
        "execution_model": model,
        "cost_bps": trading_cost_bps,
        "sharpe_definition": "annualized_excess_return_over_lagged_haircut_cash_yield",
        "total_return": float(total_return),
        "benchmark_return": float(benchmark_return),
        "annual_return": float(annual_return),
        "annual_vol": float(annual_vol),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "calmar": float(calmar),
        "max_drawdown": max_drawdown,
        "benchmark_annual_vol": float(benchmark_vol),
        "benchmark_sharpe": float(benchmark_sharpe),
        "benchmark_max_drawdown": float(benchmark_drawdown.min()),
        "active_day_ratio": active_days,
        "daily_win_rate_when_active": float((win_days > 0).mean()) if len(win_days) else 0.0,
        "test_trades": int((live["turnover"] > 0).sum()),
        "entries": int(live["execution_action"].str.contains("买入").sum()),
        "exits": int((live["exit_fill_price"].notna() & live["units"].eq(0)).sum()),
        "reductions": int(live["execution_action"].str.contains("减仓").sum()),
        "turnover": float(live["turnover"].sum()),
        "drawdown_scaled_days": int((live["drawdown_scale"] < 1).sum()),
        "cash_interest_earned": float(live["cash_interest"].sum()),
    }
    return metrics


def build_yearly_backtest_report(
    backtest_frame: pd.DataFrame,
    *,
    cost_bps: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for year, subset in backtest_frame.groupby(backtest_frame.index.year):
        strategy_ret = subset["strategy_ret"].fillna(0)
        risk_free_ret = subset.get("risk_free_return", pd.Series(0.0, index=subset.index)).fillna(0)
        excess_ret = strategy_ret - risk_free_ret
        benchmark_ret = subset["benchmark_ret"].fillna(0)
        equity = (1 + strategy_ret).cumprod()
        benchmark = (1 + benchmark_ret).cumprod()
        drawdown = equity / equity.cummax().clip(lower=1) - 1
        volatility = excess_ret.std()
        rows.append(
            {
                "year": int(year),
                "cost_bps": float(cost_bps),
                "total_return": float(equity.iloc[-1] - 1),
                "benchmark_return": float(benchmark.iloc[-1] - 1),
                "sharpe": float(excess_ret.mean() / volatility * math.sqrt(252))
                if np.isfinite(volatility) and volatility
                else 0.0,
                "max_drawdown": float(drawdown.min()),
                "average_position": float(subset["position"].mean()),
                "turnover": float(subset["turnover"].sum()),
            }
        )
    pd.DataFrame(rows).to_csv(LOCAL_LOGS / "gold_backtest_yearly.csv", index=False, encoding="utf-8-sig")
    return rows


def moving_block_bootstrap_summary(
    backtest_frame: pd.DataFrame,
    *,
    block_length: int = 20,
    simulations: int = 2_000,
    seed: int = 20260713,
) -> dict[str, Any]:
    """Quantify path uncertainty without treating shuffled daily returns as independent."""
    returns = backtest_frame["strategy_ret"].fillna(0.0).to_numpy(dtype=float)
    risk_free_returns = (
        backtest_frame.get(
            "risk_free_return",
            pd.Series(0.0, index=backtest_frame.index),
        )
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    if len(returns) < block_length:
        raise RuntimeError("Backtest is too short for the configured moving-block bootstrap")
    rng = np.random.default_rng(seed)
    blocks_needed = math.ceil(len(returns) / block_length)
    max_start = len(returns) - block_length
    total_returns = np.empty(simulations)
    sharpes = np.empty(simulations)
    max_drawdowns = np.empty(simulations)
    for simulation in range(simulations):
        starts = rng.integers(0, max_start + 1, size=blocks_needed)
        sample_indices = np.concatenate([np.arange(start, start + block_length) for start in starts])[
            : len(returns)
        ]
        sample = returns[sample_indices]
        sample_risk_free = risk_free_returns[sample_indices]
        sample_excess = sample - sample_risk_free
        equity = np.cumprod(1.0 + sample)
        drawdown = equity / np.maximum(1, np.maximum.accumulate(equity)) - 1.0
        volatility = sample_excess.std(ddof=1)
        total_returns[simulation] = equity[-1] - 1.0
        sharpes[simulation] = (
            sample_excess.mean() / volatility * math.sqrt(252)
            if volatility and np.isfinite(volatility)
            else 0.0
        )
        max_drawdowns[simulation] = drawdown.min()

    def percentiles(values: np.ndarray) -> dict[str, float]:
        low, median, high = np.quantile(values, [0.05, 0.50, 0.95])
        return {"p05": float(low), "median": float(median), "p95": float(high)}

    return {
        "method": "moving_block_bootstrap_on_realized_8bps_daily_returns",
        "development_sample_only": True,
        "multiple_testing_correction": False,
        "block_length_days": block_length,
        "simulations": simulations,
        "seed": seed,
        "total_return": percentiles(total_returns),
        "sharpe": percentiles(sharpes),
        "max_drawdown": percentiles(max_drawdowns),
        "probability_positive_total_return": float((total_returns > 0).mean()),
        "probability_positive_sharpe": float((sharpes > 0).mean()),
    }


def overlay_execution_state(
    signal_frame: pd.DataFrame,
    execution_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Use the strict next-open ledger as the sole public position and order state."""
    out = signal_frame.copy()
    if execution_frame.empty:
        raise RuntimeError("Public execution state requires a non-empty strict ledger")
    pre_execution = out.index < execution_frame.index.min()
    public_state_columns = [
        "position",
        "atr_stop",
        "tb_take_profit",
        "guide",
        "raw_signal",
        "execution_action",
        "exit_reason",
        "desired_position",
        "pending_entry",
        "pending_exit",
        "entry_blocked_by_drawdown",
        "entry_price",
        "entry_date",
        "entry_target_position",
    ]
    for column in public_state_columns:
        if column in out:
            out.loc[pre_execution, column] = np.nan
    common_index = out.index.intersection(execution_frame.index)
    mapping = {
        "position": "position",
        "atr_stop": "atr_stop",
        "tb_take_profit": "tb_take_profit",
        "guide": "guide",
        "raw_signal": "raw_signal",
        "execution_action": "execution_action",
        "exit_reason": "exit_reason",
        "entry_price": "entry_price",
    }
    for execution_column, signal_column in mapping.items():
        if execution_column in execution_frame:
            out.loc[common_index, signal_column] = execution_frame.loc[common_index, execution_column]
    active_entry_date: pd.Timestamp | None = None
    active_entry_target_position = np.nan
    entry_dates = pd.Series(pd.NaT, index=execution_frame.index, dtype="datetime64[ns]")
    entry_target_positions = pd.Series(np.nan, index=execution_frame.index, dtype=float)
    for date, row in execution_frame.iterrows():
        if float(row.get("position", 0.0)) > 1e-12:
            if pd.notna(row.get("entry_fill_price", np.nan)):
                active_entry_date = pd.Timestamp(date)
                entry_target_fraction = float(row.get("entry_target_fraction", np.nan))
                entry_drawdown_scale = float(row.get("drawdown_scale", 1.0))
                if np.isfinite(entry_target_fraction) and np.isfinite(entry_drawdown_scale):
                    active_entry_target_position = min(
                        1.0,
                        max(0.0, entry_target_fraction * entry_drawdown_scale),
                    )
            if active_entry_date is not None:
                entry_dates.loc[date] = active_entry_date
            if np.isfinite(active_entry_target_position):
                entry_target_positions.loc[date] = active_entry_target_position
        else:
            active_entry_date = None
            active_entry_target_position = np.nan
    out.loc[common_index, "entry_date"] = entry_dates.loc[common_index]
    out.loc[common_index, "entry_target_position"] = entry_target_positions.loc[common_index]
    for column in [
        "desired_position",
        "pending_entry",
        "pending_exit",
        "entry_blocked_by_drawdown",
    ]:
        if column in execution_frame:
            out.loc[common_index, column] = execution_frame.loc[common_index, column]
    return out


def formal_strategy_fingerprint(config):
    digest = hashlib.sha256(json.dumps(asdict(config), sort_keys=True).encode())
    for path in (
        Path(__file__),
        Path(confirmed.__file__),
        ROOT / "research/requirements.txt",
    ):
        digest.update(path.read_bytes())
    for line in (ROOT / "research/requirements.txt").read_text().splitlines():
        name, pinned = line.split("==")
        if version(name) != pinned:
            raise RuntimeError(f"{name} must be {pinned} for reproducible replay")
    return digest.hexdigest()


def load_ledger(config):
    legacy = PUBLIC_DATA / "gold_forward_ledger.json"
    if hashlib.sha256(legacy.read_bytes()).hexdigest() != LEGACY_SHA:
        raise RuntimeError("V1 archive changed")
    path = PUBLIC_DATA / LEDGER_NAME
    expected = dict(
        strategyVersion=FORMAL_STRATEGY_VERSION,
        executionEngineVersion=EXECUTION_ENGINE_VERSION,
        configFingerprint=formal_strategy_fingerprint(config),
        start=config.forward_holdout_start_date,
        seedSha256=confirmed.SEED_SHA,
        appendOnly=True,
    )
    if not path.exists():
        if (PUBLIC_DATA / "gold_research_latest.json").exists() and json.loads(
            (PUBLIC_DATA / "gold_research_latest.json").read_text()
        ).get("schemaVersion") == 2:
            raise RuntimeError("Missing V2 ledger")
        return dict(**expected, records=[])
    actual = json.loads(path.read_text())
    for key, value in expected.items():
        if actual.get(key) != value:
            raise RuntimeError(f"V2 {key} changed, create a new version")
    previous = json.loads((PUBLIC_DATA / "gold_research_latest.json").read_text())
    if previous["forwardHoldoutMetrics"]["days"] != len(actual["records"]):
        raise RuntimeError("Forward ledger count drift")
    if previous["forwardHoldoutMetrics"].get("ledger_sha256") != ledger_hash(actual):
        raise RuntimeError("Published forward checksum mismatch")
    return actual


def ledger_hash(ledger):
    payload = json.dumps(ledger, ensure_ascii=False, allow_nan=False, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def replay_ledger(ledger, additions, signals, config):
    """Rebuild from immutable inputs, verifying every recorded state before appending."""
    records = ledger["records"]
    all_rows = records + additions
    forward = signals.loc[config.forward_holdout_start_date :].copy()
    if list(forward.index.strftime("%Y-%m-%d")) != [item["date"] for item in all_rows]:
        raise RuntimeError("Ledger session mismatch")
    if forward.empty:
        return None
    for item, (date, bar) in zip(all_rows, forward.iterrows()):
        fetched = pd.Timestamp(item["fetchedAt"])
        if (
            pd.isna(fetched)
            or fetched.tzinfo is None
            or pd.isna(bar.market_close)
            or pd.isna(bar.decision_at)
            or fetched < bar.market_close + confirmed.CLOSE_BUFFER
            or bar.decision_at < fetched
        ):
            raise RuntimeError("Unverified close or decision time")
    live, _ = backtest_next_open(
        forward,
        forward.index >= pd.Timestamp(config.forward_holdout_start_date),
        config,
        write_log=False,
        forward_mode=True,
    )
    original_count = len(records)
    for i, (date, row) in enumerate(live.iterrows()):
        bar = forward.loc[date]
        saved = all_rows[i]
        fields = dict(
            date=saved["date"],
            input=saved["input"],
            fetchedAt=saved["fetchedAt"],
            decisionAt=bar.decision_at.isoformat(),
            marketOpen=bar.market_open.isoformat(),
            barEnd=bar.market_close.isoformat(),
            marketState=bar.market_state,
            event=bool(bar.tb_accepted_event),
            atr=round(float(bar.atr), 9),
            backfilled=not bool(row.decision_timely),
            state=json_safe(row.to_dict()),
        )
        if i < original_count:
            for k, v in fields.items():
                if k != "state" and saved.get(k) != v:
                    raise RuntimeError(f"Frozen {k} drift on {date}")
            if fields["state"].keys() != saved["state"].keys():
                raise RuntimeError("State schema changed")
            for k, v in fields["state"].items():
                old = saved["state"][k]
                if (
                    isinstance(v, float)
                    and isinstance(old, (float, int))
                    and math.isclose(v, old, rel_tol=1e-11, abs_tol=1e-12)
                ):
                    continue
                if old != v:
                    raise RuntimeError(f"Frozen state drift on {date}: {k}")
        else:
            records.append(fields)
    return live


def forward_summary(ledger):
    records = ledger["records"]
    return dict(
        ledger_sha256=ledger_hash(ledger),
        strategy_version=ledger["strategyVersion"],
        config_fingerprint=ledger["configFingerprint"],
        start=ledger["start"],
        end=records[-1]["date"] if records else None,
        days=len(records),
        total_return=records[-1]["state"]["equity"] - 1 if records else 0.0,
        benchmark_return=records[-1]["state"]["benchmark_equity"] - 1 if records else 0.0,
        trade_days=sum(r["state"]["turnover"] > 0 for r in records),
        backfilled_days=sum(r["backfilled"] for r in records),
        missed_signals=sum(r["state"]["missed_signal"] for r in records),
        append_only=True,
    )


def build_outputs(
    signal_frame: pd.DataFrame,
    backtest_frame: pd.DataFrame,
    backtest_metrics: dict[str, float],
    live_execution_metrics: dict[str, float],
    forward_holdout_metrics: dict[str, Any],
    yearly_backtest_metrics: list[dict[str, Any]],
    backtest_robustness: dict[str, Any],
    sources: dict[str, str],
    state_mapping: dict[int, str],
    data_quality: dict[str, Any],
    config: RiskConfig,
    price_status: dict[str, Any],
) -> None:

    log_columns = [
        "gold_close",
        "market_state_code",
        "market_state",
        "raw_signal",
        "position",
        "atr_stop",
        "tb_take_profit",
        "tb_event",
        "tb_accepted_event",
        "primary_trend_signal",
        "guide",
        "execution_action",
        "exit_reason",
        "atr_pct",
        "payoff_ratio",
        "trend_risk_budget",
        "cash_yield_pct",
    ]
    existing = [column for column in log_columns if column in signal_frame.columns]
    signal_frame[existing].to_csv(LOCAL_LOGS / "gold_signals.csv", encoding="utf-8-sig")

    latest = signal_frame.dropna(subset=["gold_close"]).iloc[-1]
    previous = signal_frame.dropna(subset=["gold_close"]).iloc[-2]
    public_risk = asdict(config)
    has_active_position = float(latest["position"]) > 1e-12
    active_entry_price = latest.get("entry_price", np.nan)
    active_entry_date = latest.get("entry_date", None)
    active_entry_target_position = latest.get("entry_target_position", np.nan)
    if has_active_position and pd.notna(active_entry_price) and float(active_entry_price) > 0:
        entry_fill_price = float(active_entry_price)
        entry_cost_price = entry_fill_price * (1 + config.realistic_cost_bps / 10000)
    else:
        entry_fill_price = None
        entry_cost_price = None
    entry_date = (
        str(pd.Timestamp(active_entry_date).date())
        if has_active_position and pd.notna(active_entry_date)
        else None
    )
    entry_target_position = (
        min(1.0, max(0.0, float(active_entry_target_position)))
        if has_active_position and pd.notna(active_entry_target_position)
        else None
    )

    latest_json = {
        "schemaVersion": 2,
        "strategy": ACTIVE_STRATEGY,
        "orderOpenAt": latest.get("order_open_at"),
        "pendingReduce": bool(latest["pending_reduce"]),
        "orderDate": latest.get("order_date"),
        "orderLimit": latest.get("order_limit"),
        "asOf": str(latest.name.date()),
        "asset": "COMEX 黄金连续合约 QO00Y/GC proxy",
        "assetDetail": "历史为东方财富 101.QO00Y，2026-07-13 起使用 AkShare/Sina GC。盘中报价单独展示。",
        "price": float(latest["gold_close"]),
        "priceStatus": price_status,
        "dailyChange": float(latest["gold_close"] / previous["gold_close"] - 1),
        "isMetaEvent": bool(latest["tb_event"]),
        "isAcceptedEvent": bool(latest["tb_accepted_event"]),
        "marketStateCode": str(latest["market_state_code"]),
        "marketState": str(latest["market_state"]),
        "guide": str(latest["guide"]),
        "rawSignal": str(latest["raw_signal"]),
        "position": float(latest["position"]),
        "recommendedPosition": float(latest.get("desired_position", latest["position"])),
        "pendingEntry": bool(latest.get("pending_entry", False)),
        "pendingExit": bool(latest.get("pending_exit", False)),
        "riskHalted": bool(latest.get("entry_blocked_by_drawdown", False)),
        "atrStop": None if pd.isna(latest["atr_stop"]) else float(latest["atr_stop"]),
        "takeProfit": None if pd.isna(latest["tb_take_profit"]) else float(latest["tb_take_profit"]),
        "entryDate": entry_date,
        "entryFillPrice": entry_fill_price,
        "entryCostPrice": entry_cost_price,
        "entryTargetPosition": entry_target_position,
        "atrPct": float(latest["atr_pct"]),
        "risk": public_risk,
        "backtestMetrics": backtest_metrics,
        "liveExecutionMetrics": live_execution_metrics,
        "forwardHoldoutMetrics": forward_holdout_metrics,
        "backtestYearly": yearly_backtest_metrics,
        "backtestRobustness": backtest_robustness,
        "stateMapping": {str(k): v for k, v in state_mapping.items()},
        "sources": sources,
        "dataQuality": data_quality,
        "notes": [
            "V1 使用经收盘后重取的日线。盘中报价仅供参考。止损预算含买卖费用，跳空仍可能超出预算。",
            "V1 按下一交易日开盘价计算仓位和模拟成交。前瞻若晚于开盘才生成信号，不追溯成交。",
            "历史为混合连续价格代理，未计真实逐合约换月与保证金。",
            "开发历史截至 2026-12-11。V1 恢复后从空仓独立记录，原 75 日账本保持封存。",
        ],
    }

    price_columns = [
        "gold_close",
        "sma_5",
        "sma_20",
        "sma_60",
        "sma_120",
        "market_state",
        "market_state_code",
        "position",
        "desired_position",
        "pending_entry",
        "pending_exit",
        "pending_reduce",
        "entry_blocked_by_drawdown",
        "guide",
        "atr_stop",
        "tb_take_profit",
        "tb_event",
        "tb_accepted_event",
    ]
    price = signal_frame[[column for column in price_columns if column in signal_frame.columns]].tail(900)
    price = price.reset_index().rename(
        columns={
            "date": "date",
            "gold_close": "close",
            "market_state": "state",
            "market_state_code": "stateCode",
            "desired_position": "recommendedPosition",
            "pending_entry": "pendingEntry",
            "pending_exit": "pendingExit",
            "pending_reduce": "pendingReduce",
            "entry_blocked_by_drawdown": "riskHalted",
            "atr_stop": "atrStop",
            "tb_take_profit": "takeProfit",
            "tb_event": "event",
            "tb_accepted_event": "acceptedEvent",
        }
    )
    price["date"] = price["date"].dt.strftime("%Y-%m-%d")
    write_json_atomic(
        PUBLIC_DATA / "gold_price_series.json",
        price.replace({np.nan: None}).to_dict("records"),
    )

    bt = backtest_frame[["equity", "benchmark_equity", "drawdown", "position"]].reset_index()
    bt["date"] = bt["date"].dt.strftime("%Y-%m-%d")
    write_json_atomic(
        PUBLIC_DATA / "gold_backtest.json",
        bt.replace({np.nan: None}).to_dict("records"),
    )

    # Write the manifest last so a mixture of two refreshes cannot pass validation.
    data_quality["fileSha256"] = {
        name: hashlib.sha256((PUBLIC_DATA / name).read_bytes()).hexdigest()
        for name in (LEDGER_NAME, "gold_price_series.json", "gold_backtest.json")
    }
    write_json_atomic(PUBLIC_DATA / "gold_research_latest.json", latest_json, indent=2)


def rates_for_update(ledger, fetched):
    if ledger["records"]:
        last = ledger["records"][-1]["input"]
    else:
        last = confirmed.seed().iloc[-1]
    date = pd.Timestamp(last["yield_date"])
    age = (fetched.tz_convert(confirmed.TZ).normalize().tz_localize(None) - date).days
    if not 0 <= age <= 10:
        return fetch_fred_series("DGS3MO", "cash_yield_pct", since=date), "fresh"
    cached = pd.DataFrame({"cash_yield_pct": [float(last["cash_yield_pct"])]}, index=[date])
    if age <= 7:
        return cached, "frozen"
    try:
        return fetch_fred_series("DGS3MO", "cash_yield_pct", since=date), "fresh"
    except RuntimeError:
        return cached, "fallback"


def build_production(stage, ledger, config):
    fetched = pd.Timestamp.now(tz="UTC")
    if OFFLINE_MODE:
        gold = rates = None
        rate_source = "offline"
    else:
        gold, _ = fetch_gold_market_history()
        rates, rate_source = rates_for_update(ledger, fetched)
    market, additions, preview = confirmed.assemble(
        ledger["records"], gold, rates, fetched, offline=OFFLINE_MODE
    )
    features = build_features(market, config)
    _, mapping, states = fit_hmm_walk_forward(
        features, pd.Timestamp(config.train_end_date), config.hmm_retrain_every_days
    )
    pd.DataFrame(states.attrs["hmm_diagnostics"]).to_csv(LOCAL_LOGS / "gold_hmm_stability.csv", index=False)
    signals = generate_signals(features.join(states), config)
    development = signals.loc[signals.index > pd.Timestamp(config.validation_end_date)].loc[
        : confirmed.ANCHOR
    ]
    stress = []
    for cost in (0.0, 5.0, config.realistic_cost_bps, 15.0, 25.0):
        sample, metrics = backtest_next_open(
            development,
            development.index > pd.Timestamp(config.validation_end_date),
            config,
            cost_bps=cost,
            write_log=False,
        )
        stress.append(
            {k: metrics[k] for k in ("cost_bps", "total_return", "sharpe", "max_drawdown", "turnover")}
        )
        if cost == 0:
            gross = metrics
        if cost == config.realistic_cost_bps:
            dev, net = sample, metrics
    robust = dict(
        sample_role="reviewed_development_history_not_independent_out_of_sample",
        cost_stress=stress,
        moving_block_bootstrap=moving_block_bootstrap_summary(dev),
    )
    write_json_atomic(LOCAL_LOGS / "gold_backtest_robustness.json", robust, indent=2)
    yearly = build_yearly_backtest_report(dev, cost_bps=config.realistic_cost_bps)
    now = pd.Timestamp.now(tz="UTC")
    if additions:
        signals.loc[[pd.Timestamp(r["date"]) for r in additions], "decision_at"] = now
    forward = replay_ledger(ledger, additions, signals, config)
    # Cold start the resumed V1 at unit cash. Do not roll a historical simulated position into the holdout.
    live = pd.concat([dev, forward]) if forward is not None else dev.copy()
    public = overlay_execution_state(signals, live)
    for k in ["pending_reduce", "order_date", "order_limit", "order_open_at"]:
        public[k] = live[k]
    dev.to_csv(LOCAL_LOGS / "gold_development_execution.csv")
    if forward is not None:
        forward.to_csv(LOCAL_LOGS / "gold_forward_execution.csv")
    latest = str(market.index[-1].date())
    source = "COMEX continuous proxy: frozen 101.QO00Y through 2026-07-10, then Sina GC"
    sources = dict(gold=source, cash_yield="DGS3MO, last observation on or before each date")
    status = dict(
        kind="confirmed_daily_close",
        barEnd=market.market_close.iloc[-1].isoformat(),
        isFinal=True,
        sessionDate=latest,
        timezone=confirmed.TZ,
        observedAt=now.isoformat(),
        fetchedAt=fetched.isoformat() if not OFFLINE_MODE else None,
        intraday=preview,
        verified=not OFFLINE_MODE,
    )
    quality = dict(
        passed=not OFFLINE_MODE,
        offline=OFFLINE_MODE,
        assetIdentity=dict(passed=not OFFLINE_MODE, source=source),
        lastYieldDate=str(market.yield_date.iloc[-1].date()),
        rateSource=rate_source,
        lastConfirmed=latest,
        seedSha256=confirmed.SEED_SHA,
        latestFrozenClose=float(market.gold_close.iloc[-1]),
        vendorCloseAtRefresh=None if OFFLINE_MODE else float(gold.at[market.index[-1], "gold_close"]),
        vendorTimeAvailable=False,
        quarantinedHistoricalOpens=confirmed.BAD_OPENS,
        staleWarnings=["Offline replay only"]
        if OFFLINE_MODE
        else (["FRED refresh failed, using frozen observation"] if rate_source == "fallback" else []),
        nextConfirmationDue=(
            confirmed.earliest(
                pd.DatetimeIndex(
                    [confirmed.schedule(market.index[-1], market.index[-1] + pd.Timedelta(days=14)).index[1]]
                )
            ).iloc[0]
            + pd.Timedelta(hours=2)
        ).isoformat(),
    )
    write_json_atomic(stage / LEDGER_NAME, ledger, indent=2)
    build_outputs(
        public,
        dev,
        gross,
        net,
        forward_summary(ledger),
        yearly,
        robust,
        sources,
        mapping,
        quality,
        config,
        status,
    )
    write_json_atomic(LOCAL_LOGS / "data_quality_report.json", quality, indent=2)
    return dict(asOf=latest, offline=OFFLINE_MODE, development=net, forward=forward_summary(ledger))


def publish_bundle(stage, destination):
    # Validate the entire candidate before touching public files. Restore on I/O failure.
    names = [LEDGER_NAME, "gold_price_series.json", "gold_backtest.json", "gold_research_latest.json"]
    originals = {k: (destination / k).read_bytes() if (destination / k).exists() else None for k in names}
    changed = []
    try:
        for name in names:
            os.replace(stage / name, destination / name)
            changed.append(name)
    except BaseException:
        for name in reversed(changed):
            if originals[name] is None:
                (destination / name).unlink()
            else:
                (destination / name).write_bytes(originals[name])
        raise


def run_pipeline():
    LOCAL_LOGS.mkdir(exist_ok=True)
    with (LOCAL_LOGS / "v2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_locked()


def _run_locked():
    global PUBLIC_DATA, LOCAL_LOGS
    destination, logs = PUBLIC_DATA, LOCAL_LOGS
    config = RiskConfig()
    logs.mkdir(exist_ok=True)
    ledger = load_ledger(config)
    with tempfile.TemporaryDirectory(dir=logs) as tmp:
        stage = Path(tmp)
        LOCAL_LOGS = stage / "logs"
        LOCAL_LOGS.mkdir()
        PUBLIC_DATA = stage
        try:
            summary = build_production(stage, ledger, config)
            if OFFLINE_MODE:
                shutil.copytree(stage, logs / "offline_v2", dirs_exist_ok=True)
            else:
                subprocess.run(
                    ["node", str(ROOT / "scripts/check-site-data.mjs"), str(stage)],
                    check=True,
                    stdout=subprocess.PIPE,
                    text=True,
                )
                shutil.copytree(LOCAL_LOGS, logs / "production_v2", dirs_exist_ok=True)
                publish_bundle(stage, destination)
            return summary
        finally:
            PUBLIC_DATA, LOCAL_LOGS = destination, logs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="V1 next-open gold research")
    parser.add_argument("--offline", action="store_true", help="Replay into local_logs/offline_v2 only")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    OFFLINE_MODE = args.offline
    summary = run_pipeline()
    print(
        json.dumps(json_safe(summary), ensure_ascii=False, indent=2, allow_nan=False)
        if args.json
        else f"{summary['asOf']} V1 {'offline replay' if OFFLINE_MODE else 'verified'}"
    )
