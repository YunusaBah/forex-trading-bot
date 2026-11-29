"""Causal candle-by-candle setup engine and OHLC trade-plan simulator.

Signals are formed only after a candle closes. Simulated entries occur at the
next candle open. This is research simulation, not broker execution.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .features import build_features
from .market_data import validate_ohlcv


STRATEGIES = (
    "trend_pullback",
    "breakout",
    "mean_reversion",
    "liquidity_sweep",
)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def build_candle_context(frame: pd.DataFrame) -> pd.DataFrame:
    """Build bar-close-only context; all structure levels exclude current bar."""
    data = validate_ohlcv(frame).reset_index(drop=True)
    features = build_features(data)
    out = data[["timestamp", "open", "high", "low", "close"]].copy()
    out = out.join(features)
    prior_high = data["high"].shift(1)
    prior_low = data["low"].shift(1)
    out["resistance_20"] = prior_high.rolling(20, min_periods=20).max()
    out["support_20"] = prior_low.rolling(20, min_periods=20).min()
    out["resistance_50"] = prior_high.rolling(50, min_periods=50).max()
    out["support_50"] = prior_low.rolling(50, min_periods=50).min()
    candle_range = (data["high"] - data["low"]).replace(0, np.nan)
    body = data["close"] - data["open"]
    out["body_fraction"] = (body.abs() / candle_range).fillna(0)
    lower_wick = np.minimum(data["open"], data["close"]) - data["low"]
    upper_wick = data["high"] - np.maximum(data["open"], data["close"])
    out["lower_wick_fraction"] = (lower_wick / candle_range).fillna(0)
    out["upper_wick_fraction"] = (upper_wick / candle_range).fillna(0)
    previous_open = data["open"].shift(1)
    previous_close = data["close"].shift(1)
    out["bullish_engulfing"] = (
        (data["close"] > data["open"]) & (previous_close < previous_open)
        & (data["close"] >= previous_open) & (data["open"] <= previous_close)
    )
    out["bearish_engulfing"] = (
        (data["close"] < data["open"]) & (previous_close > previous_open)
        & (data["close"] <= previous_open) & (data["open"] >= previous_close)
    )
    return out


def evaluate_setup(context: pd.DataFrame, index: int) -> dict[str, Any]:
    """Evaluate one completed candle and return auditable BUY/SELL/WAIT evidence."""
    if index < 60 or index >= len(context):
        return {"action": "WAIT", "score": 0, "confirmations": [],
                "reasons": ["Insufficient warm-up history or invalid candle index."],
                "strategy": None}
    row = context.iloc[index]
    prev = context.iloc[index - 1]
    close = _safe_float(row.close)
    atr = close * _safe_float(row.atr_pct)
    if close <= 0 or atr <= 0 or not np.isfinite(atr):
        return {"action": "WAIT", "score": 0, "confirmations": [],
                "reasons": ["ATR or price unavailable."], "strategy": None}

    bullish_trend = row.ema_gap_20 > 0 and row.ema_gap_50 > 0 and row.macd_gap > 0
    bearish_trend = row.ema_gap_20 < 0 and row.ema_gap_50 < 0 and row.macd_gap < 0
    rsi = _safe_float(row.rsi_14, 50)
    resistance = _safe_float(row.resistance_20, np.nan)
    support = _safe_float(row.support_20, np.nan)
    confirmations: list[str] = []
    reasons: list[str] = []
    candidates: list[dict[str, Any]] = []

    # Trend pullback: trend alignment + return toward EMA20 + candle response.
    if bullish_trend and close >= _safe_float(row.open) and abs(_safe_float(row.ema_gap_20)) < 0.003 and 48 <= rsi <= 70:
        evidence = ["EMA20/EMA50 bullish alignment", "MACD bullish", "RSI supports bullish continuation"]
        if row.bullish_engulfing or row.lower_wick_fraction >= 0.45:
            evidence.append("Bullish candle rejection/engulfing")
        candidates.append({"side": 1, "strategy": "trend_pullback", "evidence": evidence})
    if bearish_trend and close <= _safe_float(row.open) and abs(_safe_float(row.ema_gap_20)) < 0.003 and 30 <= rsi <= 52:
        evidence = ["EMA20/EMA50 bearish alignment", "MACD bearish", "RSI supports bearish continuation"]
        if row.bearish_engulfing or row.upper_wick_fraction >= 0.45:
            evidence.append("Bearish candle rejection/engulfing")
        candidates.append({"side": -1, "strategy": "trend_pullback", "evidence": evidence})

    # Breakout: current close clears a level made only from prior candles.
    if np.isfinite(resistance) and close > resistance and row.body_fraction >= 0.45:
        evidence = ["Close above prior 20-candle resistance", "Breakout candle has meaningful body"]
        if bullish_trend:
            evidence.append("Higher-timeframe proxy trend alignment (EMA/MACD)")
        candidates.append({"side": 1, "strategy": "breakout", "evidence": evidence})
    if np.isfinite(support) and close < support and row.body_fraction >= 0.45:
        evidence = ["Close below prior 20-candle support", "Breakdown candle has meaningful body"]
        if bearish_trend:
            evidence.append("Trend alignment (EMA/MACD)")
        candidates.append({"side": -1, "strategy": "breakout", "evidence": evidence})

    # Mean reversion is deliberately strict and only a candidate, not a prediction.
    if rsi <= 28 and np.isfinite(support) and close <= support * 1.002 and row.lower_wick_fraction >= 0.35:
        candidates.append({"side": 1, "strategy": "mean_reversion",
                           "evidence": ["RSI deeply oversold", "Near prior support", "Lower-wick rejection"]})
    if rsi >= 72 and np.isfinite(resistance) and close >= resistance * 0.998 and row.upper_wick_fraction >= 0.35:
        candidates.append({"side": -1, "strategy": "mean_reversion",
                           "evidence": ["RSI deeply overbought", "Near prior resistance", "Upper-wick rejection"]})

    # Sweep: trade back inside the previous range after taking its liquidity.
    if np.isfinite(support) and _safe_float(row.low) < support and close > support and row.lower_wick_fraction >= 0.4:
        candidates.append({"side": 1, "strategy": "liquidity_sweep",
                           "evidence": ["Price swept prior 20-candle low", "Candle closed back above support", "Lower-wick rejection"]})
    if np.isfinite(resistance) and _safe_float(row.high) > resistance and close < resistance and row.upper_wick_fraction >= 0.4:
        candidates.append({"side": -1, "strategy": "liquidity_sweep",
                           "evidence": ["Price swept prior 20-candle high", "Candle closed back below resistance", "Upper-wick rejection"]})

    if not candidates:
        return {"action": "WAIT", "score": 0, "confirmations": [],
                "reasons": ["No strategy produced a qualifying setup."], "strategy": None}

    # Choose the candidate with most independent evidence; ties prefer trend setups.
    priority = {"trend_pullback": 4, "breakout": 3, "liquidity_sweep": 2, "mean_reversion": 1}
    candidates.sort(key=lambda c: (len(c["evidence"]), priority[c["strategy"]]), reverse=True)
    chosen = candidates[0]
    if len(candidates) > 1 and candidates[0]["side"] != candidates[1]["side"]:
        return {"action": "WAIT", "score": 0, "confirmations": [],
                "reasons": ["Conflicting strategy directions; confirmation is insufficient."],
                "strategy": "conflict"}
    score = min(100, round(len(chosen["evidence"]) / 4 * 100))
    action = "BUY" if chosen["side"] == 1 else "SELL"
    return {"action": action, "side": chosen["side"], "strategy": chosen["strategy"],
            "score": score, "confirmations": chosen["evidence"],
            "reasons": [f"{chosen['strategy']} conditions detected at candle close."],
            "atr": atr, "close": close}


def run_candle_simulation(
    frame: pd.DataFrame,
    *,
    initial_equity: float = 10_000.0,
    risk_fraction: float = 0.005,
    spread_bps: float = 2.0,
    slippage_bps: float = 1.0,
    commission_bps: float = 0.2,
    stop_atr: float = 1.5,
    target_atr: float = 3.0,
) -> dict[str, Any]:
    """Walk forward once, generating plans at close and entering at next open."""
    data = validate_ohlcv(frame).reset_index(drop=True)
    if len(data) < 100:
        raise ValueError("At least 100 candles are required for candle simulation.")
    if not 0 < risk_fraction <= 0.005:
        raise ValueError("risk_fraction must be > 0 and <= 0.5%.")
    for name, value in (("spread_bps", spread_bps), ("slippage_bps", slippage_bps),
                        ("commission_bps", commission_bps)):
        if not np.isfinite(value) or value < 0 or value > 100:
            raise ValueError(f"{name} must be between 0 and 100.")
    if stop_atr <= 0 or target_atr <= 0:
        raise ValueError("ATR stop and target multipliers must be positive.")

    context = build_candle_context(data)
    equity = float(initial_equity)
    peak = equity
    max_drawdown = 0.0
    cost_rate = (spread_bps / 2 + slippage_bps + commission_bps) / 10_000
    active: dict[str, Any] | None = None
    trades: list[dict[str, Any]] = []
    plans: list[dict[str, Any]] = []
    candle_log: list[dict[str, Any]] = []
    warmup = 60

    def close_trade(price: float, timestamp: Any, reason: str, gap: bool = False):
        nonlocal active, equity
        side = active["side"]
        gross = (price - active["entry"]) * side * active["units"]
        costs = (active["entry"] + price) * active["units"] * cost_rate
        pnl = gross - costs
        equity += pnl
        trades.append({**active, "exit": float(price), "exit_time": str(timestamp),
                       "gross_pnl": float(gross), "costs": float(costs), "pnl": float(pnl),
                       "r_multiple": float(pnl / active["risk_amount"]),
                       "exit_reason": reason, "stop_gap_fill": gap})
        active = None

    for i in range(warmup, len(data)):
        row = data.iloc[i]
        ts = pd.Timestamp(row.timestamp)
        # Manage an existing trade using this candle's OHLC. If both barriers
        # are touched, stop wins because OHLC cannot reveal intrabar ordering.
        if active is not None:
            op, hi, lo = map(float, (row.open, row.high, row.low))
            side = active["side"]
            if side == 1:
                if op <= active["stop"]:
                    close_trade(op, ts, "stop_gap", True)
                elif op >= active["target"]:
                    close_trade(active["target"], ts, "target")
                elif lo <= active["stop"] or hi >= active["target"]:
                    close_trade(active["stop"] if lo <= active["stop"] else active["target"],
                                ts, "stop" if lo <= active["stop"] else "target")
            else:
                if op >= active["stop"]:
                    close_trade(op, ts, "stop_gap", True)
                elif op <= active["target"]:
                    close_trade(active["target"], ts, "target")
                elif hi >= active["stop"] or lo <= active["target"]:
                    close_trade(active["stop"] if hi >= active["stop"] else active["target"],
                                ts, "stop" if hi >= active["stop"] else "target")

        peak = max(peak, equity)
        drawdown = (peak - equity) / peak if peak else 0.0
        max_drawdown = max(max_drawdown, drawdown)
        setup = evaluate_setup(context, i)
        plan = {"signal_time": str(ts), **setup}
        if active is None and setup["action"] in {"BUY", "SELL"} and i + 1 < len(data):
            next_row = data.iloc[i + 1]
            entry = float(next_row.open)
            atr = float(setup["atr"])
            side = int(setup["side"])
            stop = entry - side * stop_atr * atr
            target = entry + side * target_atr * atr
            risk_amount = equity * risk_fraction
            risk_per_unit = abs(entry - stop) + (entry + stop) * cost_rate
            units = risk_amount / risk_per_unit if risk_per_unit > 0 else 0.0
            if units > 0 and entry * units <= equity * 10:
                active = {"side": side, "strategy": setup["strategy"],
                          "signal_time": str(ts), "entry_time": str(next_row.timestamp),
                          "entry": entry, "stop": stop, "target": target,
                          "units": float(units), "risk_amount": float(risk_amount),
                          "confirmations": setup["confirmations"],
                          "setup_score": setup["score"]}
                plan.update({"entry_time": str(next_row.timestamp), "planned_entry": entry,
                             "stop_loss": stop, "take_profit": target,
                             "risk_amount": risk_amount, "units": units,
                             "risk_reward": target_atr / stop_atr, "status": "SIMULATED_ENTRY"})
            else:
                plan["status"] = "REJECTED_RISK_OR_LEVERAGE"
        else:
            plan["status"] = "WAIT_OR_POSITION_OPEN"
        plans.append(plan)
        candle_log.append({"timestamp": str(ts), "close": float(row.close),
                           "action": setup["action"], "strategy": setup.get("strategy"),
                           "score": setup["score"], "equity": equity,
                           "position_open": active is not None})
    if active is not None:
        last = data.iloc[-1]
        close_trade(float(last.close), pd.Timestamp(last.timestamp), "end_of_data")

    pnls = [t["pnl"] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    gross_profit, gross_loss = sum(wins), abs(sum(losses))
    metrics = {
        "candles_processed": int(len(data) - warmup),
        "plans_evaluated": len(plans),
        "trades": len(trades),
        "wins": len(wins), "losses": len(losses),
        "win_rate": len(wins) / len(trades) if trades else 0.0,
        "profit_factor": gross_profit / gross_loss if gross_loss else None,
        "net_pnl": float(equity - initial_equity),
        "net_return": float(equity / initial_equity - 1),
        "final_equity": float(equity),
        "max_drawdown": float(max_drawdown),
        "expectancy_per_trade": float(np.mean(pnls)) if pnls else 0.0,
        "average_r_multiple": float(np.mean([t["r_multiple"] for t in trades])) if trades else 0.0,
    }
    return {
        "metrics": metrics, "trades": trades, "plans": plans,
        "candle_log": candle_log,
        "assumptions": {
            "decision_timing": "Only after a completed candle closes.",
            "entry_timing": "Next candle open; no same-candle fills.",
            "ambiguous_intrabar_barriers": "Stop loss is assumed first if stop and target are both touched.",
            "stop_target": f"{stop_atr} ATR stop / {target_atr} ATR target.",
            "cost_model": "Half-spread plus slippage and commission charged on each side.",
            "spread_bps": spread_bps, "slippage_bps_per_side": slippage_bps,
            "commission_bps_per_side": commission_bps,
            "risk_fraction": risk_fraction, "max_leverage": 10,
            "execution": "SIMULATION_ONLY; no broker orders are sent.",
        },
        "warning": "Research simulation only. Rule definitions are hypotheses, costs are assumptions, and results do not predict future profitability.",
    }
