"""Causal, single-position EURUSD H1 research backtest (bid OHLC approximation)."""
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
    parser.add_argument("--round-trip-cost-pips", type=float, default=1.5)
    parser.add_argument("--max-hold-bars", type=int, default=24)
    parser.add_argument("--risk-percent", type=float, default=0.5)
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
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    if len(frame) < 10_000:
        raise ValueError(f"Only {len(frame)} complete H1 bars; expected >= 10,000.")
    return frame


def resolve_intrabar_exit(side, open_price, high, low, stop, target):
    """Return (fill, reason); stop wins ambiguous candles and gaps fill at open."""
    if side == 1:
        if low <= stop:
            return (min(open_price, stop), "stop_or_stop_gap")
        if high >= target:
            return (max(open_price, target), "target")
    else:
        if high >= stop:
            return (max(open_price, stop), "stop_or_stop_gap")
        if low <= target:
            return (min(open_price, target), "target")
    return None, None


def _record_close(position, exit_price, timestamp, reason, args, equity, peak, max_dd):
    side = position["side"]
    gross_pips = side * (exit_price - position["entry"]) / 0.0001
    net_pips = gross_pips - args.round_trip_cost_pips
    net_r = net_pips / position["risk_pips"]
    equity *= max(0.0, 1.0 + (args.risk_percent / 100.0) * net_r)
    peak = max(peak, equity)
    max_dd = max(max_dd, (peak - equity) / peak if peak else 0.0)
    trade = {
        "entry_time": str(position["entry_time"]), "exit_time": str(timestamp),
        "side": "BUY" if side == 1 else "SELL", "entry": position["entry"],
        "exit": exit_price, "stop": position["stop"], "target": position["target"],
        "risk_pips": position["risk_pips"], "gross_pips": gross_pips,
        "estimated_cost_pips": args.round_trip_cost_pips, "net_pips": net_pips,
        "net_R": net_r, "exit_reason": reason, "equity_after": equity,
        "signal_strategy": "educator_confluence_research",
    }
    return trade, equity, peak, max_dd


def simulate(context, raw, args, *, start_index=60, end_index=None, signal_fn=None):
    """Simulate only entries in [start_index,end_index); indicators retain prior warmup."""
    end_index = len(raw) if end_index is None else min(end_index, len(raw))
    start_index = max(60, start_index)
    if start_index >= end_index:
        return [], 0, 1.0, 0.0
    signal_fn = signal_fn or evaluate_educator_setup
    trades, equity, peak, max_dd = [], 1.0, 1.0, 0.0
    position, signal_count = None, 0

    for i in range(start_index, end_index):
        bar = raw.iloc[i]
        ts = pd.Timestamp(bar.timestamp)
        o, h, l, c = map(float, (bar.open, bar.high, bar.low, bar.close))

        if position is not None:
            fill, reason = resolve_intrabar_exit(position["side"], o, h, l,
                                                  position["stop"], position["target"])
            if fill is None and i - position["entry_index"] >= args.max_hold_bars:
                fill, reason = c, "time_exit"
            if fill is not None:
                trade, equity, peak, max_dd = _record_close(
                    position, fill, ts, reason, args, equity, peak, max_dd)
                trades.append(trade)
                position = None
            # A closed position never re-enters on the same candle.
            continue

        # Signal bar i-1 is complete; enter at bar i open.
        signal = signal_fn(context, i - 1,
                           psychological_step=args.psychological_step,
                           min_confluences=args.min_confluences)
        if not signal.get("eligible"):
            continue
        side, atr = int(signal["side"]), float(signal["atr"])
        entry, risk_distance = o, 1.5 * atr
        if not np.isfinite(entry) or entry <= 0 or not np.isfinite(risk_distance) or risk_distance <= 0:
            continue
        signal_count += 1
        position = {
            "side": side, "entry": entry, "stop": entry - side * risk_distance,
            "target": entry + side * 2.0 * risk_distance,
            "risk_pips": risk_distance / 0.0001, "entry_index": i, "entry_time": ts,
        }

        # Entry occurs at the open, so the remainder of this candle is tradable.
        fill, reason = resolve_intrabar_exit(side, o, h, l, position["stop"], position["target"])
        if fill is not None:
            trade, equity, peak, max_dd = _record_close(
                position, fill, ts, reason, args, equity, peak, max_dd)
            trades.append(trade)
            position = None

    # Each period is independently liquidated at its own final close; no boundary-crossing trades.
    if position is not None:
        last = raw.iloc[end_index - 1]
        trade, equity, peak, max_dd = _record_close(
            position, float(last.close), pd.Timestamp(last.timestamp), "period_end",
            args, equity, peak, max_dd)
        trades.append(trade)
    return trades, signal_count, equity, max_dd


def summarize(trades, equity, max_dd):
    if not trades:
        return {"trades": 0, "final_equity_multiple": float(equity), "max_drawdown": float(max_dd)}
    d = pd.DataFrame(trades)
    wins, losses = d[d.net_R > 0], d[d.net_R < 0]
    gross_profit, gross_loss = float(wins.net_R.sum()), float(-losses.net_R.sum())
    return {
        "trades": int(len(d)), "wins": int(len(wins)), "losses": int(len(losses)),
        "win_rate": float((d.net_R > 0).mean()), "average_net_R": float(d.net_R.mean()),
        "median_net_R": float(d.net_R.median()),
        "profit_factor_net_R": gross_profit / gross_loss if gross_loss > 0 else None,
        "total_net_pips": float(d.net_pips.sum()), "average_net_pips": float(d.net_pips.mean()),
        "final_equity_multiple": float(equity), "max_drawdown": float(max_dd),
        "exit_reasons": {str(k): int(v) for k, v in d.exit_reason.value_counts().items()},
        "by_year": {
            str(int(year)): {"trades": int(len(g)), "win_rate": float((g.net_R > 0).mean()),
                "average_net_R": float(g.net_R.mean()),
                "profit_factor_net_R": (float(g.loc[g.net_R > 0, "net_R"].sum()
                    / -g.loc[g.net_R < 0, "net_R"].sum()) if (g.net_R < 0).any() else None),
                "net_pips": float(g.net_pips.sum())}
            for year, g in d.groupby(pd.to_datetime(d.entry_time, utc=True).dt.year)
        },
    }


def main():
    args = parse_args()
    if args.round_trip_cost_pips < 0 or args.max_hold_bars < 1 or not 0 < args.risk_percent <= 1:
        raise ValueError("Costs must be >=0, max hold >=1, and risk percent in (0, 1].")
    raw = load_data()
    context = build_educator_context(raw)
    split = int(len(raw) * 0.70)

    full = simulate(context, raw, args)
    research = simulate(context, raw, args, start_index=60, end_index=split)
    holdout = simulate(context, raw, args, start_index=split, end_index=len(raw))

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(full[0]).to_csv(OUT / "trades.csv", index=False)
    report = {
        "experiment": "Educator-inspired EURUSD H1 single-position backtest",
        "data_rows": int(len(raw)), "first_bar": str(raw.timestamp.min()),
        "last_bar": str(raw.timestamp.max()), "candidate_signals_seen_while_flat": int(full[1]),
        "assumptions": {
            "entry": "next H1 bar open after completed signal bar; entry candle OHLC checked",
            "stop": "1.5 ATR from actual entry", "target": "3.0 ATR from actual entry (2R)",
            "max_holding_bars": args.max_hold_bars, "one_position_at_a_time": True,
            "same_bar_stop_target_collision": "stop first (conservative)",
            "gap_stop": "fill at bar open when worse than stop",
            "round_trip_cost_pips": args.round_trip_cost_pips, "risk_percent": args.risk_percent,
            "cost_limitation": "Fixed cost proxy; no historical bid/ask spread or broker commission series.",
            "data_limitation": "Bid-only HistData; fixed UTC-5 conversion without DST correction.",
            "equity_limitation": "Illustrative fixed fractional compounding, not broker lot sizing.",
        },
        "full_period": summarize(full[0], full[2], full[3]),
        "chronological_70_30": {
            "research_period": summarize(research[0], research[2], research[3]),
            "holdout_period": summarize(holdout[0], holdout[2], holdout[3]),
            "holdout_start": str(raw.iloc[split].timestamp),
            "boundary_policy": "Independent equity resets; no position crosses the split; prior rows used only as indicator warmup.",
            "warning": "Do not tune thresholds on the holdout after viewing results.",
        },
        "cost_sensitivity": "Rerun unchanged rules with --round-trip-cost-pips 0.5, 1.0, 1.5, 2.0, and 2.5.",
        "outputs": {"trades": str(OUT / "trades.csv")},
        "execution": "BACKTEST ONLY; no broker connection or orders.",
    }
    (OUT / "research_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("BACKTEST ONLY — NO BROKER ORDERS SENT")


if __name__ == "__main__":
    main()
