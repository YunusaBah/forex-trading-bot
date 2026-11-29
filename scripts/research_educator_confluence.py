"""Run educator-inspired EURUSD H1 candidate research; no broker access."""
import json
from pathlib import Path
import pandas as pd
from fais.educator_confluence import build_educator_context, evaluate_educator_setup

DATA = Path("data/historical/histdata/eurusd_h1_histdata.csv")
OUT = Path("reports/eurusd_educator_confluence")


def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Missing local dataset: {DATA}")
    raw = pd.read_csv(DATA, parse_dates=["timestamp"])
    if "source_minutes" not in raw:
        raise ValueError("source_minutes is required; refusing partial/mixed H1 data.")
    frame = raw.loc[raw.source_minutes == 60].copy()
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    if len(frame) < 10_000:
        raise ValueError(f"Only {len(frame)} complete H1 bars; need at least 10,000.")
    context = build_educator_context(frame)
    rows = []
    for i in range(len(context)):
        result = evaluate_educator_setup(context, i, psychological_step=0.005, min_confluences=3)
        rows.append({"decision_time": str(context.loc[i, "timestamp"]), **result})
    decisions = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    decisions.to_csv(OUT / "educator_decisions.csv", index=False)
    actions = decisions.action.value_counts(dropna=False).to_dict()
    candidates = decisions.loc[decisions.eligible.fillna(False)]
    by_year = {}
    if not candidates.empty:
        years = pd.to_datetime(candidates.decision_time, utc=True).dt.year
        by_year = {str(int(year)): int(count) for year, count in years.value_counts().sort_index().items()}
    report = {
        "experiment": "FAIS educator-inspired confluence candidate scan",
        "symbol": "EURUSD", "timeframe": "H1", "source": "HistData.com bid OHLC",
        "complete_bars": int(len(frame)),
        "first_timestamp": str(frame.timestamp.min()), "last_timestamp": str(frame.timestamp.max()),
        "action_counts": {str(k): int(v) for k, v in actions.items()},
        "eligible_candidates": int(len(candidates)),
        "eligible_rate": float(len(candidates) / len(frame)),
        "eligible_candidates_by_year": by_year,
        "execution": "RESEARCH_ONLY; no trades simulated and no broker orders sent",
        "limitations": [
            "Candidate counts are not performance metrics.",
            "No trade exits, costs, overlapping-position rules or P&L are simulated.",
            "Psychological level step is a EURUSD-oriented hypothesis.",
            "Weekly/daily top-down confluence is not included in this module.",
            "Habby and Kojo material is only partially operationalized from public descriptions.",
            "Historical source is bid-only with fixed UTC-5 conversion and no DST adjustment."
        ],
        "decision_file": str(OUT / "educator_decisions.csv")
    }
    (OUT / "research_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("RESEARCH ONLY — NO BROKER ORDERS SENT")


if __name__ == "__main__":
    main()
