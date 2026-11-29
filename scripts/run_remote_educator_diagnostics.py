"""Remote, reproducible research diagnostics for the educator-confluence backtest.

No parameter tuning, no broker connection, and no order execution. Cost levels are
sensitivity scenarios applied to the same frozen signal rules and chronological
period split. Raw historical data is not copied into the output artifacts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# Direct script execution sets sys.path[0] to scripts/, so add repo root
# explicitly to make the scripts namespace import reliable on GitHub runners.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.backtest_educator_confluence import load_data, simulate, summarize
from fais.educator_confluence import build_educator_context

REPORT_DIR = Path("reports/remote_educator_diagnostics")


def parse_costs(value: str) -> list[float]:
    costs = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not costs or any(cost < 0 for cost in costs):
        raise argparse.ArgumentTypeError("Costs must be a non-empty comma-separated list >= 0.")
    return costs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--costs", type=parse_costs, default=parse_costs("0,0.5,1,1.5,2,2.5"))
    parser.add_argument("--max-hold-bars", type=int, default=24)
    parser.add_argument("--risk-percent", type=float, default=0.5)
    parser.add_argument("--psychological-step", type=float, default=0.005)
    parser.add_argument("--min-confluences", type=int, default=3)
    args = parser.parse_args()
    if args.max_hold_bars < 1 or not 0 < args.risk_percent <= 1:
        parser.error("max hold must be >= 1 and risk percent must be in (0, 1].")

    raw = load_data()
    context = build_educator_context(raw)
    split = int(len(raw) * 0.70)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    all_summaries: list[dict] = []
    detailed_rows: list[dict] = []
    common = {
        "max_hold_bars": args.max_hold_bars,
        "risk_percent": args.risk_percent,
        "psychological_step": args.psychological_step,
        "min_confluences": args.min_confluences,
    }

    for cost in args.costs:
        sim_args = argparse.Namespace(round_trip_cost_pips=cost, **common)
        full = simulate(context, raw, sim_args)
        research = simulate(context, raw, sim_args, start_index=60, end_index=split)
        holdout = simulate(context, raw, sim_args, start_index=split, end_index=len(raw))
        summary = {
            "round_trip_cost_pips": cost,
            "full_period": summarize(full[0], full[2], full[3]),
            "research_period": summarize(research[0], research[2], research[3]),
            "holdout_period": summarize(holdout[0], holdout[2], holdout[3]),
            "candidate_signals_while_flat": int(full[1]),
        }
        all_summaries.append(summary)
        for period_name, simulation in (("full", full), ("research", research), ("holdout", holdout)):
            trades = simulation[0]
            if not trades:
                continue
            table = pd.DataFrame(trades)
            table["round_trip_cost_pips_scenario"] = cost
            table["period"] = period_name
            table["entry_year"] = pd.to_datetime(table["entry_time"], utc=True).dt.year
            detailed_rows.append(table)

    details = pd.concat(detailed_rows, ignore_index=True) if detailed_rows else pd.DataFrame()
    if not details.empty:
        details.to_csv(REPORT_DIR / "trade_diagnostics.csv", index=False)
    summary_df = pd.json_normalize(all_summaries, sep=".")
    summary_df.to_csv(REPORT_DIR / "cost_sensitivity.csv", index=False)
    holdout_by_cost = [
        {
            "cost_pips": item["round_trip_cost_pips"],
            "holdout_net_expectancy_R": item["holdout_period"].get("average_net_R"),
            "holdout_profit_factor": item["holdout_period"].get("profit_factor_net_R"),
            "holdout_total_pips": item["holdout_period"].get("total_net_pips"),
            "holdout_drawdown": item["holdout_period"].get("max_drawdown"),
            "holdout_trades": item["holdout_period"].get("trades"),
        }
        for item in all_summaries
    ]
    report = {
        "experiment": "Frozen educator-confluence cost sensitivity and outcome diagnostics",
        "research_only": True,
        "execution": "BACKTEST ONLY; no broker orders sent.",
        "dataset": {
            "symbol": "EURUSD",
            "timeframe": "H1",
            "complete_rows": int(len(raw)),
            "first_timestamp": str(raw.timestamp.min()),
            "last_timestamp": str(raw.timestamp.max()),
            "split_index": split,
            "holdout_start_timestamp": str(raw.iloc[split].timestamp),
            "data_source_note": "HistData bid-side candles; fixed UTC-5 conversion without DST correction.",
        },
        "frozen_rules": {
            "entry": "completed signal bar, fill at next H1 open",
            "stop_atr": 1.5,
            "target_r": 2.0,
            "max_hold_bars": args.max_hold_bars,
            "risk_percent": args.risk_percent,
            "psychological_step": args.psychological_step,
            "minimum_confluences": args.min_confluences,
            "stop_target_same_bar": "stop first",
            "gap_stops": "adverse open fill",
            "period_split": "chronological 70/30; independent simulations and equity reset",
        },
        "cost_scenarios": all_summaries,
        "holdout_sensitivity": holdout_by_cost,
        "diagnostic_files": {
            "cost_sensitivity_csv": str(REPORT_DIR / "cost_sensitivity.csv"),
            "trade_diagnostics_csv": str(REPORT_DIR / "trade_diagnostics.csv"),
        },
        "limitations": [
            "Bid-only OHLC cannot reproduce historical spread, commissions, or intrabar tick order.",
            "Fixed UTC-5 source conversion lacks daylight-saving correction.",
            "Cost scenarios are sensitivity assumptions, not observed broker costs.",
            "Do not adjust strategy thresholds or choose a cost scenario to optimize the holdout.",
            "No live/demo order execution is enabled by this research workflow.",
        ],
    }
    (REPORT_DIR / "research_diagnostics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("RESEARCH DIAGNOSTICS COMPLETE — BACKTEST ONLY, NO BROKER ORDERS")


if __name__ == "__main__":
    main()
