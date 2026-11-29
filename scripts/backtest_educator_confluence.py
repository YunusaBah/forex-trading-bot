"""Causal, single-position EURUSD H1 backtest for educator-confluence research.

Uses bid OHLC only. A configurable round-trip cost is deducted as a conservative
proxy for spread/commission/slippage; this is not broker-specific execution.
If stop and target are both touched in one candle, stop is assumed first.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fais.educator_confluence import build_educator_context, evaluate_educator_setup

DATA = Path("data/historical/histdata/eurusd_h1_histdata.csv")
OUT = Path("reports/eurusd_educator_backtest")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round-trip-cost-pips", type=float, default=1.5,
                        help="Total estimated spread+commission+slippage in EURUSD pips.")
    parser.add_argument("--max-hold-bars", type=int, default=24)
    parser.add_argument("--risk-percent", type=float, default=0.5,
                        help="Equity risk per trade, used for compounded equity illustration.")
    parser.add_argument("--psychological-step", type=float, default=0.005)
    parser.add_argument("--min-confluences", type=int, default=3)
    return parser.parse_args()


def load_data():
    if not DATA.exists():
        raise FileNotFoundError(f"Missing dataset: {DATA}")
    raw = pd.read_csv(DATA, parse_dates=["timestamp"])
    if "source_minutes" not in raw:
        raise ValueError("source_minutes missing; refusing mixed/partial H1 data.")
    frame = raw.loc[raw.source_minutes == 60].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame = (frame.sort_values("timestamp")
             .drop_duplicates("timestamp", keep="last").reset_index(drop=True))
    if len(frame) < 10_000:
        raise ValueError(f"Only {len(frame)} complete H1 bars; expected >= 10,000.")
    return frame


def simulate(context, raw, args):
    trades = []
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    position = None
    signal_count = 0
    start = 60

    for i in range(start, len(raw)):
        bar = raw.iloc[i]
        ts = pd.Timestamp(bar.timestamp)

        if position is not None:
            side = position["side"]
            stop = position["stop"]
            target = position["target"]
            o, h, l, c = map(float, (bar.open, bar.high, bar.low, bar.close))
            exit_price = None
            reason = None

            if side == 1:
                stop_hit, target_hit = l <= stop, h >= target
                if stop_hit:  # conservative when both levels occur in one candle
                    exit_price = min(o, stop) if o < stop else stop
                    reason = "stop_or_stop_gap"
                elif target_hit:
                    exit_price = max(o, target) if o > target else target
                    reason = "target"
            else:
                stop_hit, target_hit = h >= stop, l <= target
                if stop_hit:
                    exit_price = max(o, stop) if o > stop else stop
                    reason = "stop_or_stop_gap"
                elif target_hit:
                    exit_price = min(o, target) if o < target else target
                    reason = "target"

            if exit_price is None and i - position["entry_index"] >= args.max_hold_bars:
                exit_price, reason = c, "time_exit"

            if exit_price is not None:
                gross_pips = side * (exit_price - position["entry"]) / 0.0001
                net_pips = gross_pips - args.round_trip_cost_pips
                net_r = net_pips / position["risk_pips"]
                equity *= max(0.0, 1.0 + (args.risk_percent / 100.0) * net_r)
                peak = max(peak, equity)
                max_dd = max(max_dd, (peak - equity) / peak if peak else 0.0)
                trades.append({
                    "entry_time": str(position["entry_time"]),
                    "exit_time": str(ts),
                    "side": "BUY" if side == 1 else "SELL",
                    "entry": position["entry"],
                    "exit": exit_price,
                    "stop": stop,
                    "target": target,
                    "risk_pips": position["risk_pips"],
                    "gross_pips": gross_pips,
                    "estimated_cost_pips": args.round_trip_cost_pips,
                    "net_pips": net_pips,
                    "net_R": net_r,
                    "exit_reason": reason,
                    "equity_after": equity,
                    "signal_strategy": "educator_confluence_research",
                })
                position = None
            # Do not open a new position on the same candle that closed one.
            continue

        # Signal is evaluated on the preceding completed candle; entry is this bar's open.
        signal = evaluate_educator_setup(
            context, i - 1,
            psychological_step=args.psychological_step,
            min_confluences=args.min_confluences,
        )
        if not signal.get("eligible"):
            continue
        signal_count += 1

        side = int(signal["side"])
        entry = float(bar.open)
        atr = float(signal["atr"])
        risk_distance = 1.5 * atr
        if not np.isfinite(entry) or entry <= 0 or not np.isfinite(risk_distance) or risk_distance <= 0:
            continue

        stop = entry - side * risk_distance
        target = entry + side * (2.0 * risk_distance)
        position = {
            "side": side, "entry": entry, "stop": stop, "target": target,
            "risk_pips": risk_distance / 0.0001,
            "entry_index": i, "entry_time": ts,
        }

        # The entry candle is eligible for stop/target evaluation on the next loop
        # iteration only. This avoids assuming intrabar ordering at the entry instant.

    # Close any remaining open trade at the last available close.
    if position is not None:
        last = raw.iloc[-1]
        exit_price = float(last.close)
        gross_pips = position["side"] * (exit_price - position["entry"]) / 0.0001
        net_pips = gross_pips - args.round_trip_cost_pips
        net_r = net_pips / position["risk_pips"]
        equity *= max(0.0, 1.0 + (args.risk_percent / 100.0) * net_r)
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak if peak else 0.0)
        trades.append({
            "entry_time": str(position["entry_time"]),
            "exit_time": str(pd.Timestamp(last.timestamp)),
            "side": "BUY" if position["side"] == 1 else "SELL",
            "entry": position["entry"], "exit": exit_price,
            "stop": position["stop"], "target": position["target"],
            "risk_pips": position["risk_pips"], "gross_pips": gross_pips,
            "estimated_cost_pips": args.round_trip_cost_pips,
            "net_pips": net_pips, "net_R": net_r,
            "exit_reason": "end_of_data", "equity_after": equity,
            "signal_strategy": "educator_confluence_research",
        })

    return trades, signal_count, equity, max_dd


def summarize(trades, equity, max_dd):
    if not trades:
        return {"trades": 0, "final_equity_multiple": equity, "max_drawdown": max_dd}
    d = pd.DataFrame(trades)
    wins = d[d.net_R > 0]
    losses = d[d.net_R < 0]
    gross_profit = float(wins.net_R.sum())
    gross_loss = float(-losses.net_R.sum())
    pf = gross_profit / gross_loss if gross_loss > 0 else None
    return {
        "trades": int(len(d)),
        "wins": int(len(wins)),
        "losses": int(len(losses)),
        "win_rate": float((d.net_R > 0).mean()),
        "average_net_R": float(d.net_R.mean()),
        "median_net_R": float(d.net_R.median()),
        "profit_factor_net_R": pf,
        "total_net_pips": float(d.net_pips.sum()),
        "average_net_pips": float(d.net_pips.mean()),
        "final_equity_multiple": float(equity),
        "max_drawdown": float(max_dd),
        "exit_reasons": {str(k): int(v) for k, v in d.exit_reason.value_counts().items()},
        "by_year": {
            str(int(year)): {
                "trades": int(len(g)),
                "win_rate": float((g.net_R > 0).mean()),
                "average_net_R": float(g.net_R.mean()),
                "profit_factor_net_R": (
                    float(g.loc[g.net_R > 0, "net_R"].sum()
                          / -g.loc[g.net_R < 0, "net_R"].sum())
                    if (g.net_R < 0).any() else None
                ),
                "net_pips": float(g.net_pips.sum()),
            }
            for year, g in d.groupby(pd.to_datetime(d.entry_time, utc=True).dt.year)
        },
    }


def main():
    args = parse_args()
    if args.round_trip_cost_pips < 0 or args.max_hold_bars < 1 or not 0 < args.risk_percent <= 1:
        raise ValueError("Costs must be >=0, max hold >=1, and risk percent in (0, 1].")
    raw = load_data()
    context = build_educator_context(raw)
    trades, signals, equity, max_dd = simulate(context, raw, args)
    OUT.mkdir(parents=True, exist_ok=True)
    trade_frame = pd.DataFrame(trades)
    trade_frame.to_csv(OUT / "trades.csv", index=False)
    split = int(len(raw) * 0.70)
    holdout_start = pd.Timestamp(raw.iloc[split].timestamp)
    if not trade_frame.empty:
        trade_frame["entry_dt"] = pd.to_datetime(trade_frame.entry_time, utc=True)
        research_trades = trade_frame[trade_frame.entry_dt < holdout_start]
        holdout_trades = trade_frame[trade_frame.entry_dt >= holdout_start]
        research_summary = summarize(research_trades.to_dict("records"), 1.0, 0.0)
        holdout_summary = summarize(holdout_trades.to_dict("records"), 1.0, 0.0)
    else:
        research_summary = holdout_summary = {"trades": 0}
    report = {
        "experiment": "Educator-inspired EURUSD H1 single-position backtest",
        "data_rows": int(len(raw)),
        "first_bar": str(raw.timestamp.min()),
        "last_bar": str(raw.timestamp.max()),
        "candidate_signals_seen_while_flat": int(signals),
        "assumptions": {
            "entry": "next H1 bar open after completed signal bar",
            "stop": "1.5 ATR from actual entry",
            "target": "3.0 ATR from actual entry (2R)",
            "max_holding_bars": args.max_hold_bars,
            "one_position_at_a_time": True,
            "same_bar_stop_target_collision": "stop first (conservative)",
            "gap_stop": "fill at bar open when worse than stop",
            "round_trip_cost_pips": args.round_trip_cost_pips,
            "risk_percent": args.risk_percent,
            "cost_limitation": "Fixed cost proxy; no historical bid/ask spread or broker commission series.",
            "data_limitation": "Bid-only HistData; fixed UTC-5 conversion without DST correction.",
        },
        "full_period": summarize(trades, equity, max_dd),
        "chronological_70_30": {
            "research_period": research_summary,
            "holdout_period": holdout_summary,
            "holdout_start": str(holdout_start),
            "warning": "Rules are fixed; do not tune thresholds on the holdout after viewing results.",
        },
        "outputs": {"trades": str(OUT / "trades.csv")},
        "execution": "BACKTEST ONLY; no broker connection or orders.",
    }
    (OUT / "research_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("BACKTEST ONLY — NO BROKER ORDERS SENT")


if __name__ == "__main__":
    main()
