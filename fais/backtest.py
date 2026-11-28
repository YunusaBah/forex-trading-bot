"""Conservative OHLC backtester with next-bar fills, ATR brackets and risk gates.

The simulator is a research baseline, not a broker execution emulator. Costs are
charged on entry and exit; stops win ambiguous intrabar stop/target touches.
"""
import math
import numpy as np
import pandas as pd
from .features import build_features
from .market_data import validate_ohlcv


RULE_STRATEGIES = {"trend_following", "mean_reversion"}
STRATEGIES = RULE_STRATEGIES | {"walk_forward_ml"}
H1_BARS_PER_YEAR = 24 * 252


def _finite(value, name, minimum=None, maximum=None):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return number


def _signal(features: pd.DataFrame, index: int, strategy: str) -> int:
    row = features.iloc[index]
    if strategy == "trend_following":
        if row.ema_gap_20 > 0 and row.macd_gap > 0 and 45 < row.rsi_14 < 72:
            return 1
        if row.ema_gap_20 < 0 and row.macd_gap < 0 and 28 < row.rsi_14 < 55:
            return -1
    elif strategy == "mean_reversion":
        if row.rsi_14 <= 30 and row.ema_gap_20 < 0:
            return 1
        if row.rsi_14 >= 70 and row.ema_gap_20 > 0:
            return -1
    else:
        raise ValueError(f"strategy must be one of {sorted(STRATEGIES)}")
    return 0


def _streaks(pnls):
    max_wins = max_losses = wins = losses = 0
    for pnl in pnls:
        if pnl > 0:
            wins += 1
            losses = 0
        elif pnl < 0:
            losses += 1
            wins = 0
        else:
            wins = losses = 0
        max_wins, max_losses = max(max_wins, wins), max(max_losses, losses)
    return max_wins, max_losses


def run_backtest(frame: pd.DataFrame, initial_equity: float = 10000,
                 risk_fraction: float = .005, spread_bps: float = 1.5,
                 slippage_bps: float = .5, commission_bps: float = .2,
                 max_daily_loss: float = .02, max_drawdown: float = .10,
                 max_leverage: float = 10.0,
                 strategy: str = "trend_following",
                 signals_by_index: dict[int, int] | None = None) -> dict:
    initial_equity = _finite(initial_equity, "initial_equity", 0.01)
    risk_fraction = _finite(risk_fraction, "risk_fraction", 0.00001, 0.005)
    spread_bps = _finite(spread_bps, "spread_bps", 0, 100)
    slippage_bps = _finite(slippage_bps, "slippage_bps", 0, 100)
    commission_bps = _finite(commission_bps, "commission_bps", 0, 100)
    max_daily_loss = _finite(max_daily_loss, "max_daily_loss", 0.0001, 0.05)
    max_drawdown = _finite(max_drawdown, "max_drawdown", 0.0001, 0.20)
    max_leverage = _finite(max_leverage, "max_leverage", 0.1, 100)
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {sorted(STRATEGIES)}")
    if strategy == "walk_forward_ml":
        if not isinstance(signals_by_index, dict):
            raise ValueError("walk_forward_ml requires out-of-sample signals_by_index")
        for index, signal in signals_by_index.items():
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise ValueError("out-of-sample signal indices must be non-negative integers")
            if isinstance(signal, bool) or signal not in {-1, 0, 1}:
                raise ValueError("out-of-sample signals must be -1, 0 or 1")
    elif signals_by_index is not None:
        raise ValueError("signals_by_index is only valid for walk_forward_ml")

    data = validate_ohlcv(frame)
    if len(data) < 80:
        raise ValueError("At least 80 bars are required")
    features = build_features(data)
    equity = peak = day_start = initial_equity
    max_dd = 0.0
    trades, equity_curve = [], []
    position = None
    daily_blocked = False
    current_day = pd.Timestamp(data.iloc[60].timestamp).date()

    # Spread is a full quoted spread; each side pays half-spread plus
    # per-side slippage and commission. This is a transparent approximation.
    cost_rate = (spread_bps / 2 + slippage_bps + commission_bps) / 10000

    def close_position(raw_exit, reason, ts, gap_stop=False):
        nonlocal equity, position
        side = position["side"]
        exit_px = float(raw_exit)
        gross = (exit_px - position["entry"]) * side * position["units"]
        costs = (position["entry"] + exit_px) * position["units"] * cost_rate
        pnl = gross - costs
        equity += pnl
        trades.append({
            "entry_time": position["entry_time"], "exit_time": str(ts),
            "entry": float(position["entry"]), "exit": exit_px,
            "side": "BUY" if side == 1 else "SELL",
            "units": float(position["units"]), "gross_pnl": float(gross),
            "costs": float(costs), "pnl": float(pnl),
            "risk_amount": float(position["risk_amount"]),
            "r_multiple": float(pnl / position["risk_amount"]) if position["risk_amount"] else 0.0,
            "exit_reason": reason, "stop_gap_fill": bool(gap_stop),
        })
        position = None

    def process_exit(row, ts):
        if position is None:
            return
        side = position["side"]
        op, hi, lo = float(row.open), float(row.high), float(row.low)
        if side == 1:
            # Stop gaps are filled at the worse opening price; target gaps are
            # conservatively credited only at the target price.
            if op <= position["stop"]:
                close_position(op, "stop_gap", ts, True)
            elif op >= position["target"]:
                close_position(position["target"], "target", ts)
            else:
                stop_hit, target_hit = lo <= position["stop"], hi >= position["target"]
                if stop_hit or target_hit:
                    close_position(position["stop"] if stop_hit else position["target"],
                                   "stop" if stop_hit else "target", ts)
        else:
            if op >= position["stop"]:
                close_position(op, "stop_gap", ts, True)
            elif op <= position["target"]:
                close_position(position["target"], "target", ts)
            else:
                stop_hit, target_hit = hi >= position["stop"], lo <= position["target"]
                if stop_hit or target_hit:
                    close_position(position["stop"] if stop_hit else position["target"],
                                   "stop" if stop_hit else "target", ts)

    for i in range(60, len(data) - 1):
        row = data.iloc[i]
        ts = pd.Timestamp(row.timestamp)
        process_exit(row, ts)

        mark_equity = equity
        if position is not None:
            mark = float(row.close)
            unrealized = (mark - position["entry"]) * position["side"] * position["units"]
            estimated_close_cost = (position["entry"] + mark) * position["units"] * cost_rate
            mark_equity += unrealized - estimated_close_cost

        # Start a new daily-loss measurement from marked equity, including any
        # still-open position, rather than from realized balance alone.
        if ts.date() != current_day:
            day_start, daily_blocked = mark_equity, False
            current_day = ts.date()

        peak = max(peak, mark_equity)
        drawdown = (peak - mark_equity) / peak if peak else 0.0
        max_dd = max(max_dd, drawdown)
        daily_loss = (day_start - mark_equity) / day_start if day_start else 1.0
        if daily_loss >= max_daily_loss or drawdown >= max_drawdown:
            daily_blocked = True

        equity_curve.append({"timestamp": str(ts), "equity": float(mark_equity),
                             "drawdown": float(drawdown)})

        if position is None and not daily_blocked:
            side = (signals_by_index.get(i, 0) if strategy == "walk_forward_ml"
                    else _signal(features, i, strategy))
            atr_pct = features.iloc[i].atr_pct
            atr = float(row.close) * float(atr_pct) if pd.notna(atr_pct) else 0.0
            if side and math.isfinite(atr) and atr > 0 and equity > 0:
                entry = float(data.iloc[i + 1].open)
                stop_distance = 1.5 * atr
                stop = entry - side * stop_distance
                target = entry + side * 3.0 * atr
                risk_budget = equity * risk_fraction
                # Include estimated round-trip costs in the per-unit risk budget.
                risk_per_unit = stop_distance + (entry + stop) * cost_rate
                units = risk_budget / risk_per_unit if risk_per_unit > 0 else 0
                if (math.isfinite(units) and units > 0 and
                        entry * units <= equity * max_leverage):
                    position = {
                        "side": side, "entry": entry, "stop": stop, "target": target,
                        "units": units, "risk_amount": risk_budget,
                        "entry_time": str(data.iloc[i + 1].timestamp),
                    }

    # Resolve the final candle and liquidate any remaining exposure at close.
    if position is not None:
        last = data.iloc[-1]
        ts_last = pd.Timestamp(last.timestamp)
        process_exit(last, ts_last)
        if position is not None:
            close_position(float(last.close), "end_of_data", ts_last)

    peak = max(peak, equity)
    max_dd = max(max_dd, (peak - equity) / peak if peak else 0.0)
    if not equity_curve or equity_curve[-1]["timestamp"] != str(data.iloc[-1].timestamp):
        equity_curve.append({"timestamp": str(data.iloc[-1].timestamp),
                             "equity": float(equity),
                             "drawdown": float((peak - equity) / peak if peak else 0.0)})

    pnls = [trade["pnl"] for trade in trades]
    r_values = [trade["r_multiple"] for trade in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    gross_profit, gross_loss = sum(wins), abs(sum(losses))
    bar_equity = pd.Series([point["equity"] for point in equity_curve], dtype=float)
    bar_returns = bar_equity.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    std = float(bar_returns.std(ddof=1)) if len(bar_returns) > 1 else 0.0
    downside = bar_returns[bar_returns < 0]
    downside_std = float(np.sqrt((downside ** 2).mean())) if len(downside) else 0.0
    sharpe = (float(bar_returns.mean() / std * math.sqrt(H1_BARS_PER_YEAR))
              if std > 0 else None)
    sortino = (float(bar_returns.mean() / downside_std * math.sqrt(H1_BARS_PER_YEAR))
               if downside_std > 0 else None)
    max_wins, max_losses = _streaks(pnls)

    metrics = {
        "initial_equity": float(initial_equity), "final_equity": float(equity),
        "net_return": float(equity / initial_equity - 1),
        "net_pnl": float(equity - initial_equity),
        "trades": len(trades),
        "win_rate": len(wins) / len(trades) if trades else 0.0,
        "profit_factor": gross_profit / gross_loss if gross_loss else None,
        "profit_factor_status": "defined" if gross_loss else "undefined_no_gross_losses",
        "expectancy_per_trade": float(np.mean(pnls)) if pnls else 0.0,
        "expectancy_r": float(np.mean(r_values)) if r_values else 0.0,
        "average_win": float(np.mean(wins)) if wins else 0.0,
        "average_loss": float(np.mean(losses)) if losses else 0.0,
        "gross_profit": float(gross_profit), "gross_loss": float(gross_loss),
        "max_drawdown": float(max_dd),
        "sharpe_ratio_annualized_h1": sharpe,
        "sortino_ratio_annualized_h1": sortino,
        "max_consecutive_wins": max_wins,
        "max_consecutive_losses": max_losses,
        "bars": int(len(data)),
    }
    return {
        "strategy": strategy, "metrics": metrics, "trades": trades,
        "equity_curve": equity_curve,
        "assumptions": {
            "fill": "signal at completed bar close; entry at next bar open",
            "stop_target": "1.5 ATR stop and 3 ATR target, using causal ATR",
            "intrabar_tie_break": "stop first when both stop and target are touched",
            "gap_handling": "stop gaps fill at adverse bar open; target gaps fill at target",
            "spread_bps": spread_bps, "slippage_bps_per_side": slippage_bps,
            "commission_bps_per_side": commission_bps,
            "risk_fraction_includes_estimated_costs": True,
            "risk_fraction": risk_fraction, "max_daily_loss": max_daily_loss,
            "max_drawdown": max_drawdown, "max_leverage": max_leverage,
            "annualization": "H1 assumption: 24 bars x 252 trading days",
            "final_position": "liquidated at final close if no stop/target was touched",
        },
        "warning": "Simulation only. Results depend on data quality and cost assumptions; not evidence of future profitability.",
    }


def compare_strategies(frame: pd.DataFrame, **kwargs) -> dict:
    results = {name: run_backtest(frame, strategy=name, **kwargs)
               for name in sorted(RULE_STRATEGIES)}
    return {
        "strategies": {name: {"metrics": result["metrics"],
                              "assumptions": result["assumptions"]}
                       for name, result in results.items()},
        "ranking": sorted(results, key=lambda name: results[name]["metrics"]["net_return"],
                          reverse=True),
        "warning": "Ranking is descriptive in-sample comparison, not strategy selection evidence. Validate on unseen periods and realistic broker costs.",
    }
