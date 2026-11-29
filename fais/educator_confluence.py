"""Research-only educator-inspired confluence rules; signals form at candle close."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd
from .features import build_features
from .market_data import validate_ohlcv


def build_educator_context(frame: pd.DataFrame) -> pd.DataFrame:
    """Build causal price-action, EMA, ATR, structure and Fibonacci context."""
    data = validate_ohlcv(frame).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    features = build_features(data)
    out = data[["timestamp", "open", "high", "low", "close"]].join(features)
    close = data["close"].astype(float)
    out["ema50"] = close / (1.0 + features["ema_gap_50"])
    for window in (20, 50):
        out[f"prior_high_{window}"] = data["high"].shift(1).rolling(window, min_periods=window).max()
        out[f"prior_low_{window}"] = data["low"].shift(1).rolling(window, min_periods=window).min()
    candle_range = (data["high"] - data["low"]).replace(0, np.nan)
    out["range_atr"] = candle_range / (features["atr_pct"] * close).replace(0, np.nan)
    out["lower_wick_fraction"] = (np.minimum(data["open"], data["close"]) - data["low"]).div(candle_range).fillna(0)
    out["upper_wick_fraction"] = (data["high"] - np.maximum(data["open"], data["close"])).div(candle_range).fillna(0)
    po, pc = data["open"].shift(1), data["close"].shift(1)
    out["bullish_engulfing"] = ((data["close"] > data["open"]) & (pc < po) & (data["close"] >= po) & (data["open"] <= pc))
    out["bearish_engulfing"] = ((data["close"] < data["open"]) & (pc > po) & (data["close"] <= po) & (data["open"] >= pc))
    hi, lo = out["prior_high_50"], out["prior_low_50"]
    span = (hi - lo).replace(0, np.nan)
    out["fib_long_50"], out["fib_long_618"] = hi - .50 * span, hi - .618 * span
    out["fib_short_50"], out["fib_short_618"] = lo + .50 * span, lo + .618 * span
    return out.replace([np.inf, -np.inf], np.nan)


def evaluate_educator_setup(
    context: pd.DataFrame, index: int, *, psychological_step: float = .005,
    min_confluences: int = 3, max_signal_range_atr: float = 1.5,
    session_hours_utc: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Evaluate a completed bar; return an explainable research candidate or WAIT."""
    if psychological_step <= 0 or min_confluences < 2 or max_signal_range_atr <= 0:
        raise ValueError("Invalid confluence, psychological-step, or candle-range setting")
    if index < 60 or index >= len(context):
        return {"action": "WAIT", "eligible": False, "reason": "Insufficient warm-up history."}
    row = context.iloc[index]
    required = ["atr_pct", "ema50", "prior_high_20", "prior_low_20", "prior_high_50", "prior_low_50"]
    if any(pd.isna(row.get(k)) for k in required):
        return {"action": "WAIT", "eligible": False, "reason": "Required indicator or structure data unavailable."}
    ts = pd.Timestamp(row["timestamp"])
    if session_hours_utc is not None:
        start, end = session_hours_utc
        if not (0 <= start <= 23 and 0 <= end <= 24 and start != end):
            raise ValueError("session_hours_utc must be a valid (start, end) UTC-hour pair")
        hour = ts.hour
        inside = start <= hour < end if start < end else hour >= start or hour < end
        if not inside:
            return {"action": "WAIT", "eligible": False, "reason": "Outside configured UTC session."}
    close, atr = float(row.close), float(row.close) * float(row.atr_pct)
    range_atr = float(row.range_atr) if pd.notna(row.range_atr) else np.inf
    if close <= 0 or atr <= 0 or not np.isfinite(atr):
        return {"action": "WAIT", "eligible": False, "reason": "Invalid price or ATR."}
    if range_atr > max_signal_range_atr:
        return {"action": "WAIT", "eligible": False, "reason": "Oversized signal candle rejected."}
    bullish = close > float(row.ema50) and float(row.macd_gap) > 0
    bearish = close < float(row.ema50) and float(row.macd_gap) < 0
    if bullish == bearish:
        return {"action": "WAIT", "eligible": False, "reason": "No clear EMA50/MACD directional bias."}
    side = 1 if bullish else -1
    h20, l20 = float(row.prior_high_20), float(row.prior_low_20)
    lw, uw = float(row.lower_wick_fraction), float(row.upper_wick_fraction)
    flags = {
        "ema50_and_macd_direction": True,
        "near_ema50_area": abs(close - float(row.ema50)) <= .35 * atr,
        "near_prior_structure": min(abs(close-l20), abs(close-h20)) <= .35 * atr,
        "psychological_level": abs(close-round(close/psychological_step)*psychological_step) <= .15*atr,
        "fibonacci_retracement_zone": (
            float(row.fib_long_618)-.15*atr <= close <= float(row.fib_long_50)+.15*atr if side == 1
            else float(row.fib_short_50)-.15*atr <= close <= float(row.fib_short_618)+.15*atr
        ),
        "liquidity_sweep_rejection": (
            float(row.low) < l20 and close > l20 and lw >= .35 if side == 1
            else float(row.high) > h20 and close < h20 and uw >= .35
        ),
        "directional_candle_confirmation": (
            close > float(row.open) and (bool(row.bullish_engulfing) or lw >= .35) if side == 1
            else close < float(row.open) and (bool(row.bearish_engulfing) or uw >= .35)
        ),
        "clean_20_bar_breakout": close > h20 if side == 1 else close < l20,
    }
    # The breakout label is informational and excluded from the count to avoid
    # double-counting a structure event alongside a sweep.
    confirmations = [k for k, v in flags.items() if v and k != "clean_20_bar_breakout"]
    if len(confirmations) < min_confluences:
        return {"action": "WAIT", "eligible": False, "side": side,
                "confluence_count": len(confirmations), "confirmations": confirmations,
                "flags": flags, "reason": "Insufficient independent confluences."}
    stop_distance = 1.5 * atr
    return {"action": "BUY" if side == 1 else "SELL", "eligible": True, "side": side,
            "strategy": "educator_confluence_research", "signal_time": str(ts),
            "entry_reference_close": close, "execution": "NEXT_COMPLETED_BAR_OPEN_ONLY",
            "stop_loss_reference": close-side*stop_distance,
            "take_profit_reference": close+side*2*stop_distance,
            "planned_reward_risk": 2.0, "atr": atr,
            "confluence_count": len(confirmations), "confirmations": confirmations,
            "flags": flags, "research_only": True,
            "reason": "EMA50/MACD directional bias plus independent price-action confluences."}
