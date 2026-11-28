"""Conservative OHLC backtest with next-bar fills and hard risk gates."""
import math
import pandas as pd
from .features import build_features

def run_backtest(frame: pd.DataFrame, initial_equity: float = 10000,
                 risk_fraction: float = .005, spread_bps: float = 1.5,
                 slippage_bps: float = .5, max_daily_loss: float = .02,
                 max_drawdown: float = .10, max_leverage: float = 10.0) -> dict:
    if initial_equity <= 0 or not 0 < risk_fraction <= .005:
        raise ValueError("initial_equity must be positive and risk_fraction <= 0.5%")
    if spread_bps < 0 or slippage_bps < 0 or not 0 < max_daily_loss <= .05:
        raise ValueError("Invalid costs or daily-loss limit")
    if not 0 < max_drawdown <= .20 or max_leverage <= 0:
        raise ValueError("Invalid drawdown or leverage limit")
    if len(frame) < 80:
        raise ValueError("At least 80 bars are required")
    f = build_features(frame)
    equity = peak = day_start = float(initial_equity)
    max_dd = 0.0
    trades, position = [], None
    cost_rate = (spread_bps + slippage_bps) / 10000.0
    daily_blocked = False
    timestamps = frame["timestamp"] if "timestamp" in frame else frame.index

    def close_position(exit_px, reason, ts):
        nonlocal equity, position
        side = position["side"]
        gross = (exit_px - position["entry"]) * side * position["units"]
        costs = (position["entry"] + exit_px) * position["units"] * cost_rate
        pnl = gross - costs
        equity += pnl
        trades.append({
            "entry_time": position["entry_time"], "exit_time": str(ts),
            "entry": position["entry"], "exit": float(exit_px),
            "side": "BUY" if side == 1 else "SELL",
            "units": float(position["units"]), "pnl": float(pnl),
            "risk_amount": float(position["risk_amount"]), "exit_reason": reason,
        })
        position = None

    for i in range(60, len(frame) - 1):
        row, feat = frame.iloc[i], f.iloc[i]
        ts = pd.Timestamp(timestamps.iloc[i] if hasattr(timestamps, "iloc") else timestamps[i])
        if i > 60:
            prev_ts = pd.Timestamp(timestamps.iloc[i-1] if hasattr(timestamps, "iloc") else timestamps[i-1])
            if ts.date() != prev_ts.date():
                day_start, daily_blocked = equity, False
        # Existing position exits are evaluated before a new entry; stop wins ties.
        if position is not None:
            side = position["side"]
            stop_hit = float(row.low) <= position["stop"] if side == 1 else float(row.high) >= position["stop"]
            target_hit = float(row.high) >= position["target"] if side == 1 else float(row.low) <= position["target"]
            if stop_hit or target_hit:
                close_position(position["stop"] if stop_hit else position["target"],
                               "stop" if stop_hit else "target", ts)
        mark_equity = equity
        if position is not None:
            mark_px = float(row.close)
            mark_pnl = (mark_px - position["entry"]) * position["side"] * position["units"]
            mark_cost = (position["entry"] + mark_px) * position["units"] * cost_rate
            mark_equity += mark_pnl - mark_cost
        peak = max(peak, mark_equity)
        max_dd = max(max_dd, (peak - mark_equity) / peak if peak else 0.0)
        day_loss = 1 - mark_equity / day_start if day_start > 0 else 1.0
        if day_loss >= max_daily_loss or (1 - mark_equity / peak if peak > 0 else 1.0) >= max_drawdown:
            daily_blocked = True
        if position is None and not daily_blocked and pd.notna(feat.ema_gap_20) and pd.notna(feat.macd_gap):
            side = 1 if feat.ema_gap_20 > 0 and feat.macd_gap > 0 else (-1 if feat.ema_gap_20 < 0 and feat.macd_gap < 0 else 0)
            atr_value = float(frame.close.iloc[i]) * float(feat.atr_pct) if pd.notna(feat.atr_pct) else 0.0
            if side and atr_value > 0 and equity > 0:
                entry = float(frame.open.iloc[i+1])
                stop_dist = 1.5 * atr_value
                stop = entry - side * stop_dist
                target = entry + side * 3.0 * atr_value
                risk_amount = equity * risk_fraction
                units = risk_amount / stop_dist
                if entry * units <= equity * max_leverage and math.isfinite(units) and units > 0:
                    position = {
                        "side": side, "entry": entry, "stop": stop, "target": target,
                        "units": units, "risk_amount": risk_amount,
                        "entry_time": str(timestamps.iloc[i+1] if hasattr(timestamps, "iloc") else timestamps[i+1]),
                    }
    # Process the final candle, then liquidate at its close if no bracket was touched.
    if position is not None:
        last = frame.iloc[-1]
        side = position["side"]
        stop_hit = float(last.low) <= position["stop"] if side == 1 else float(last.high) >= position["stop"]
        target_hit = float(last.high) >= position["target"] if side == 1 else float(last.low) <= position["target"]
        ts_last = timestamps.iloc[-1] if hasattr(timestamps, "iloc") else timestamps[-1]
        if stop_hit or target_hit:
            close_position(position["stop"] if stop_hit else position["target"],
                           "stop" if stop_hit else "target", ts_last)
        else:
            close_position(float(last.close), "end_of_data", ts_last)
    peak = max(peak, equity)
    max_dd = max(max_dd, (peak - equity) / peak if peak else 0.0)
    pnls = [t["pnl"] for t in trades]
    gains, losses = sum(x for x in pnls if x > 0), abs(sum(x for x in pnls if x < 0))
    return {
        "metrics": {
            "initial_equity": float(initial_equity), "final_equity": float(equity),
            "net_return": float(equity / initial_equity - 1), "trades": len(trades),
            "win_rate": sum(x > 0 for x in pnls) / len(pnls) if pnls else 0.0,
            "profit_factor": gains / losses if losses else None,
            "max_drawdown": float(max_dd),
        },
        "trades": trades,
        "assumptions": {
            "fill": "signal at close; entry at next bar open",
            "intrabar_tie_break": "stop first",
            "spread_bps": spread_bps, "slippage_bps": slippage_bps,
            "risk_fraction": risk_fraction, "max_daily_loss": max_daily_loss,
            "max_drawdown": max_drawdown, "max_leverage": max_leverage,
            "final_position": "liquidated at final close if no stop/target was touched",
        },
    }
