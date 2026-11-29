"""Causal multi-timeframe market context and trade-eligibility gate.

All source candles are joined by their *close time*, never their open time.
This prevents a higher/lower timeframe candle from being used before it closes.
The module is research-only and never submits broker orders.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .features import build_features
from .market_data import validate_ohlcv
from .strategy_engine import build_candle_context, evaluate_setup

TIMEFRAME_MINUTES = {
    "M1": 1, "M5": 5, "M15": 15, "M30": 30,
    "H1": 60, "H4": 240, "D1": 1440,
}
CORE_TIMEFRAMES = ("D1", "H4", "H1", "M30", "M15")
ENTRY_TIMEFRAMES = ("M5", "M1")
ALL_TIMEFRAMES = ("M1", "M5", "M15", "M30", "H1", "H4", "D1")


def _prepare_timeframe(frame: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Return completed candles with causal indicators and explicit close times."""
    if timeframe not in TIMEFRAME_MINUTES:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    data = frame.copy()
    if "source_minutes" in data.columns:
        data = data.loc[pd.to_numeric(data["source_minutes"], errors="coerce")
                        == TIMEFRAME_MINUTES[timeframe]].copy()
    data = validate_ohlcv(data)
    data = data.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    features = build_features(data)
    out = data[["timestamp", "open", "high", "low", "close"]].join(features)
    out["closed_at"] = out["timestamp"] + pd.to_timedelta(TIMEFRAME_MINUTES[timeframe], unit="min")
    out["trend"] = np.select(
        [
            (out["ema_gap_20"] > 0) & (out["ema_gap_50"] > 0) & (out["macd_gap"] > 0),
            (out["ema_gap_20"] < 0) & (out["ema_gap_50"] < 0) & (out["macd_gap"] < 0),
        ], [1, -1], default=0,
    ).astype(int)
    prior_high = data["high"].shift(1)
    prior_low = data["low"].shift(1)
    out["resistance_20"] = prior_high.rolling(20, min_periods=20).max().to_numpy()
    out["support_20"] = prior_low.rolling(20, min_periods=20).min().to_numpy()
    return out.replace([np.inf, -np.inf], np.nan)


def build_multitimeframe_context(
    frames: dict[str, pd.DataFrame],
    *,
    base_timeframe: str = "H1",
) -> pd.DataFrame:
    """Align every timeframe to base-candle close using backward as-of joins.

    A snapshot at H1 close can see only candles whose close time is <= that
    H1 close. Missing timeframe inputs are errors, not silently ignored.
    """
    missing = set(ALL_TIMEFRAMES) - set(frames)
    if missing:
        raise ValueError(f"Missing timeframe data: {', '.join(sorted(missing))}")
    if base_timeframe not in TIMEFRAME_MINUTES:
        raise ValueError(f"Unsupported base timeframe: {base_timeframe}")

    base = _prepare_timeframe(frames[base_timeframe], base_timeframe)
    snapshots = pd.DataFrame({
        "decision_time": base["closed_at"],
        "base_timestamp": base["timestamp"],
        "base_open": base["open"], "base_high": base["high"],
        "base_low": base["low"], "base_close": base["close"],
    }).sort_values("decision_time").reset_index(drop=True)

    for tf in ALL_TIMEFRAMES:
        prepared = _prepare_timeframe(frames[tf], tf)
        cols = ["closed_at", "timestamp", "close", "trend", "rsi_14",
                "atr_pct", "ema_gap_20", "ema_gap_50", "macd_gap",
                "support_20", "resistance_20"]
        source = prepared[cols].rename(columns={
            c: f"{tf.lower()}_{c}" for c in cols if c != "closed_at"
        }).sort_values("closed_at")
        snapshots = pd.merge_asof(
            snapshots.sort_values("decision_time"), source,
            left_on="decision_time", right_on="closed_at",
            direction="backward", allow_exact_matches=True,
        )
        snapshots = snapshots.drop(columns=["closed_at"])

    for tf in ALL_TIMEFRAMES:
        close_col = f"{tf.lower()}_timestamp"
        age = (snapshots["decision_time"] - (
            snapshots[close_col] + pd.to_timedelta(TIMEFRAME_MINUTES[tf], unit="min")
        )).dt.total_seconds() / 60
        snapshots[f"{tf.lower()}_age_minutes"] = age
        # Allow normal feed/calendar gaps, but never consume a stale snapshot.
        snapshots[f"{tf.lower()}_fresh"] = age.ge(0) & age.le(max(2.5 * TIMEFRAME_MINUTES[tf], 5))
    return snapshots


def evaluate_multitimeframe(
    context: pd.DataFrame,
    index: int,
    *,
    base_context: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Return BUY/SELL only when H1 setup and all timeframe gates agree."""
    if index < 0 or index >= len(context):
        raise IndexError("index is outside multi-timeframe context")
    row = context.iloc[index]
    stale = [tf for tf in ALL_TIMEFRAMES
             if not bool(row.get(f"{tf.lower()}_fresh", False))]
    if stale:
        return {"action": "WAIT", "eligible": False, "side": 0,
                "reason": "Stale or unavailable candles: " + ", ".join(stale),
                "timeframe_trends": {}}

    trends = {tf: int(row[f"{tf.lower()}_trend"]) for tf in ALL_TIMEFRAMES}
    core = [trends[tf] for tf in CORE_TIMEFRAMES]
    if 0 in core or len(set(core)) != 1:
        return {"action": "WAIT", "eligible": False, "side": 0,
                "reason": "D1/H4/H1/M30/M15 trend alignment is incomplete or conflicting.",
                "timeframe_trends": trends}

    side = core[0]
    lower = [trends[tf] for tf in ENTRY_TIMEFRAMES]
    if any(value == -side for value in lower):
        return {"action": "WAIT", "eligible": False, "side": 0,
                "reason": "M5 or M1 momentum conflicts with the higher-timeframe direction.",
                "timeframe_trends": trends}

    if base_context is None:
        raise ValueError("base_context is required to verify the H1 setup.")
    setup = evaluate_setup(base_context, index)
    expected = "BUY" if side == 1 else "SELL"
    if setup.get("action") != expected:
        return {"action": "WAIT", "eligible": False, "side": 0,
                "reason": "No matching completed-H1 strategy setup.",
                "timeframe_trends": trends, "h1_setup": setup}

    return {
        "action": expected, "eligible": True, "side": side,
        "reason": "All seven timeframe freshness checks passed; D1/H4/H1/M30/M15 align; M5/M1 do not oppose; H1 setup confirmed.",
        "timeframe_trends": trends,
        "confirmations": [f"{tf} trend aligned" for tf in CORE_TIMEFRAMES]
                         + ["M5/M1 do not oppose", "H1 setup confirmed"],
        "h1_setup": setup,
        "decision_time": str(row["decision_time"]),
    }
