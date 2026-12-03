"""Build an auditable EURUSD seven-timeframe eligibility research report."""
import json
from pathlib import Path

import pandas as pd

from fais.multitimeframe import ALL_TIMEFRAMES, build_multitimeframe_context, evaluate_multitimeframe
from fais.strategy_engine import build_candle_context

ROOT = Path("data/historical/histdata")
OUT = Path("reports/eurusd_mtf_research")


def main():
    frames = {}
    for tf in ALL_TIMEFRAMES:
        path = ROOT / f"eurusd_{tf.lower()}_histdata.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing required timeframe dataset: {path}")
        frames[tf] = pd.read_csv(path, parse_dates=["timestamp"])
        if "source_minutes" not in frames[tf] and tf != "M1":
            raise ValueError(f"{path} lacks source_minutes; refusing unverified candles.")

    print("Loaded source bars:")
    for tf, frame in frames.items():
        print(f"  {tf}: {len(frame):,}")

    context = build_multitimeframe_context(frames, base_timeframe="H1")
    h1 = frames["H1"].copy()
    if "source_minutes" in h1:
        h1 = h1.loc[h1.source_minutes == 60].copy()
    h1 = h1.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    # Context rows correspond to completed H1 bars after source completeness filtering.
    base_context = build_candle_context(h1)
    if len(context) != len(base_context):
        raise RuntimeError("H1 context alignment mismatch; refusing to evaluate.")

    records = []
    for i in range(len(context)):
        result = evaluate_multitimeframe(context, i, base_context=base_context)
        records.append({
            "decision_time": str(context.iloc[i].decision_time),
            "action": result["action"], "eligible": result["eligible"],
            "reason": result["reason"],
            "timeframe_trends": json.dumps(result.get("timeframe_trends", {}), sort_keys=True),
            "h1_strategy": result.get("h1_setup", {}).get("strategy")
                if result.get("h1_setup") else None,
        })

    decisions = pd.DataFrame(records)
    OUT.mkdir(parents=True, exist_ok=True)
    decisions.to_csv(OUT / "mtf_decisions.csv", index=False)
    counts = decisions.action.value_counts().to_dict()
    report = {
        "experiment": "FAIS EURUSD seven-timeframe eligibility gate",
        "timeframes": list(ALL_TIMEFRAMES),
        "base_timeframe": "H1",
        "h1_decisions": len(decisions),
        "action_counts": counts,
        "eligible_buy": int((decisions.action == "BUY").sum()),
        "eligible_sell": int((decisions.action == "SELL").sum()),
        "eligible_rate": float(decisions.eligible.mean()) if len(decisions) else 0.0,
        "decision_file": str(OUT / "mtf_decisions.csv"),
        "execution": "RESEARCH_ONLY; no broker orders or trade simulation",
        "limitations": [
            "Eligibility count is not a profitability metric.",
            "No MTF P&L, stops, targets, spread, swaps or slippage are simulated.",
            "HistData is bid-side with fixed UTC-5 timestamp conversion and no DST adjustment.",
            "Trend alignment is a testable rule hypothesis, not a calibrated probability.",
            "Strict agreement may produce few or zero signals.",
        ],
    }
    (OUT / "research_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("MTF RESEARCH COMPLETE — NO BROKER ORDERS SENT")


if __name__ == "__main__":
    main()
