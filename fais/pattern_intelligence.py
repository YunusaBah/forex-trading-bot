"""Causal, research-only recurring price-action pattern discovery.

Patterns are timestamped only after their confirmation candle closes. This module
creates observations, not orders or trade recommendations.
"""
from __future__ import annotations

from typing import Mapping
import numpy as np
import pandas as pd

TIMEFRAME_MINUTES = {"M1": 1, "M5": 5, "M15": 15, "H1": 60, "H4": 240, "D1": 1440}


def _validate(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"timestamp", "open", "high", "low", "close"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing OHLC columns: {sorted(missing)}")
    out = frame.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="raise")
    out = out.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(out[col], errors="raise")
    if out[list(required - {"timestamp"})].isna().any().any():
        raise ValueError("OHLC contains null values")
    if (out[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Prices must be positive")
    if (out.high < out[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("Invalid high")
    if (out.low > out[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("Invalid low")
    return out


def discover_patterns(
    frame: pd.DataFrame,
    timeframe: str,
    *,
    pivot_left: int = 3,
    pivot_right: int = 3,
    atr_period: int = 14,
    level_tolerance_atr: float = 0.25,
    breakout_lookback: int = 20,
) -> pd.DataFrame:
    """Find confirmed double tops/bottoms, breaks, and liquidity sweeps causally.

    A pivot at i is not knowable until i+pivot_right. Pattern timestamps refer
    to the bar on which the pattern became observable, never the pivot's past bar.
    """
    tf = timeframe.upper()
    if tf not in TIMEFRAME_MINUTES:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    if min(pivot_left, pivot_right, atr_period, breakout_lookback) < 1:
        raise ValueError("Window parameters must be positive")
    if level_tolerance_atr <= 0:
        raise ValueError("level_tolerance_atr must be positive")
    data = _validate(frame)
    if len(data) < max(atr_period + 2, pivot_left + pivot_right + 3):
        return pd.DataFrame(columns=["timestamp", "timeframe", "pattern", "direction", "level", "details"])

    prev_close = data.close.shift(1)
    tr = pd.concat([
        data.high - data.low,
        (data.high - prev_close).abs(),
        (data.low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    ph = pd.Series(False, index=data.index)
    pl = pd.Series(False, index=data.index)
    for i in range(pivot_left, len(data) - pivot_right):
        window = data.high.iloc[i-pivot_left:i+pivot_right+1]
        low_window = data.low.iloc[i-pivot_left:i+pivot_right+1]
        ph.iloc[i] = data.high.iloc[i] == window.max() and (window == data.high.iloc[i]).sum() == 1
        pl.iloc[i] = data.low.iloc[i] == low_window.min() and (low_window == data.low.iloc[i]).sum() == 1

    events: list[dict] = []
    confirmed_highs: list[tuple[int, float]] = []
    confirmed_lows: list[tuple[int, float]] = []
    active_tops: list[dict] = []
    active_bottoms: list[dict] = []
    for i in range(len(data)):
        pivot_idx = i - pivot_right
        if pivot_idx >= pivot_left and bool(ph.iloc[pivot_idx]):
            confirmed_highs.append((pivot_idx, float(data.high.iloc[pivot_idx])))
            if len(confirmed_highs) >= 2 and pd.notna(atr.iloc[i]):
                a, b = confirmed_highs[-2:]
                tol = float(atr.iloc[i]) * level_tolerance_atr
                if abs(a[1] - b[1]) <= tol and b[0] - a[0] >= pivot_right + 1:
                    neckline = float(data.low.iloc[a[0]+1:b[0]].min())
                    active_tops.append({"neckline": neckline, "peak": max(a[1], b[1]),
                                        "peak_1": a[1], "peak_2": b[1], "created": i})
        if pivot_idx >= pivot_left and bool(pl.iloc[pivot_idx]):
            confirmed_lows.append((pivot_idx, float(data.low.iloc[pivot_idx])))
            if len(confirmed_lows) >= 2 and pd.notna(atr.iloc[i]):
                a, b = confirmed_lows[-2:]
                tol = float(atr.iloc[i]) * level_tolerance_atr
                if abs(a[1] - b[1]) <= tol and b[0] - a[0] >= pivot_right + 1:
                    neckline = float(data.high.iloc[a[0]+1:b[0]].max())
                    active_bottoms.append({"neckline": neckline, "trough": min(a[1], b[1]),
                                           "trough_1": a[1], "trough_2": b[1], "created": i})

        # A double-top/bottom is only confirmed on a later neckline close-break.
        # Keep candidates active after the second pivot becomes knowable.
        remaining_tops = []
        for candidate in active_tops:
            if i <= candidate["created"]:
                remaining_tops.append(candidate)
            elif data.close.iloc[i] > candidate["peak"] + (float(atr.iloc[i]) * level_tolerance_atr if pd.notna(atr.iloc[i]) else 0):
                continue
            elif data.close.iloc[i] < candidate["neckline"]:
                events.append(_event(data, i, tf, "double_top_neckline_break", "BEARISH",
                                     candidate["neckline"],
                                     {"peak_1": candidate["peak_1"], "peak_2": candidate["peak_2"]}))
            else:
                remaining_tops.append(candidate)
        active_tops = remaining_tops

        remaining_bottoms = []
        for candidate in active_bottoms:
            if i <= candidate["created"]:
                remaining_bottoms.append(candidate)
            elif data.close.iloc[i] < candidate["trough"] - (float(atr.iloc[i]) * level_tolerance_atr if pd.notna(atr.iloc[i]) else 0):
                continue
            elif data.close.iloc[i] > candidate["neckline"]:
                events.append(_event(data, i, tf, "double_bottom_neckline_break", "BULLISH",
                                     candidate["neckline"],
                                     {"trough_1": candidate["trough_1"], "trough_2": candidate["trough_2"]}))
            else:
                remaining_bottoms.append(candidate)
        active_bottoms = remaining_bottoms

        if i >= breakout_lookback and pd.notna(atr.iloc[i]):
            prior_high = float(data.high.iloc[i-breakout_lookback:i].max())
            prior_low = float(data.low.iloc[i-breakout_lookback:i].min())
            row = data.iloc[i]
            if row.close > prior_high and row.open <= prior_high:
                events.append(_event(data, i, tf, "resistance_breakout", "BULLISH", prior_high, {}))
            if row.close < prior_low and row.open >= prior_low:
                events.append(_event(data, i, tf, "support_breakdown", "BEARISH", prior_low, {}))
            if row.high > prior_high and row.close < prior_high:
                events.append(_event(data, i, tf, "buy_side_liquidity_sweep", "BEARISH", prior_high, {}))
            if row.low < prior_low and row.close > prior_low:
                events.append(_event(data, i, tf, "sell_side_liquidity_sweep", "BULLISH", prior_low, {}))

    result = pd.DataFrame(events)
    if result.empty:
        return pd.DataFrame(columns=["timestamp", "timeframe", "pattern", "direction", "level", "details"])
    return result.sort_values(["timestamp", "pattern"]).drop_duplicates(
        ["timestamp", "pattern", "level"]
    ).reset_index(drop=True)


def _event(data: pd.DataFrame, index: int, timeframe: str, pattern: str,
           direction: str, level: float, details: dict) -> dict:
    duration = pd.Timedelta(minutes=TIMEFRAME_MINUTES[timeframe])
    return {
        "timestamp": data.timestamp.iloc[index] + duration,
        "timeframe": timeframe,
        "pattern": pattern,
        "direction": direction,
        "level": float(level),
        "details": str(details),
    }


def build_mtf_snapshot(frames: Mapping[str, pd.DataFrame], decision_times: pd.Series) -> pd.DataFrame:
    """Align last fully closed candle per timeframe to each decision timestamp.

    Input timestamps denote candle OPEN. A candle is visible only when its close
    time is <= decision time, preventing higher-timeframe look-ahead leakage.
    """
    times = pd.to_datetime(decision_times, utc=True, errors="raise")
    result = pd.DataFrame({"decision_time": times}).sort_values("decision_time")
    for timeframe, frame in frames.items():
        tf = timeframe.upper()
        if tf not in TIMEFRAME_MINUTES:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        data = _validate(frame)
        duration = pd.Timedelta(minutes=TIMEFRAME_MINUTES[tf])
        data["available_at"] = data.timestamp + duration
        data[f"{tf}_close"] = data.close
        data[f"{tf}_ema20"] = data.close.ewm(span=20, adjust=False, min_periods=20).mean()
        data[f"{tf}_trend"] = np.where(data[f"{tf}_close"] > data[f"{tf}_ema20"], "BULLISH",
                                np.where(data[f"{tf}_close"] < data[f"{tf}_ema20"], "BEARISH", "NEUTRAL"))
        right = data[["available_at", f"{tf}_close", f"{tf}_ema20", f"{tf}_trend"]].sort_values("available_at")
        result = pd.merge_asof(result.sort_values("decision_time"), right,
                               left_on="decision_time", right_on="available_at",
                               direction="backward", allow_exact_matches=True)
        result = result.drop(columns=["available_at"])
    return result.sort_values("decision_time").reset_index(drop=True)
