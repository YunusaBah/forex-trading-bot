"""Run EURUSD H1 candle-by-candle research locally; never connects to a broker."""
import json
from pathlib import Path

import pandas as pd

from fais.model import train_chronological, walk_forward_validate, save_model
from fais.strategy_engine import run_candle_simulation

DATA = Path("data/historical/histdata/eurusd_h1_histdata.csv")
MODEL = Path("models/research/eurusd_h1_classifier.joblib")
OUT = Path("reports/eurusd_h1_candle_research")
MIN_COMPLETE = 10_000


def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Missing local dataset: {DATA}")
    original = pd.read_csv(DATA, parse_dates=["timestamp"])
    if "source_minutes" not in original:
        raise ValueError("source_minutes is required; refusing to treat partial bars as complete.")
    frame = original.loc[original.source_minutes == 60].copy()
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    if len(frame) < MIN_COMPLETE:
        raise ValueError(f"Only {len(frame)} complete H1 candles; need at least {MIN_COMPLETE}.")
    if frame[["open", "high", "low", "close"]].isna().any().any():
        raise ValueError("Missing OHLC values.")
    if (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Non-positive OHLC values.")
    if (frame.high < frame[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("Invalid high values.")
    if (frame.low > frame[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("Invalid low values.")

    print(f"Original H1 rows: {len(original):,}")
    print(f"Complete H1 rows: {len(frame):,}")
    print(f"Excluded partial H1 rows: {len(original) - len(frame):,}")
    print(f"Coverage: {frame.timestamp.min()} -> {frame.timestamp.max()}")

    print("\n[1/3] Chronological classifier holdout...")
    classifier = train_chronological(frame, test_fraction=0.20, horizon=3, random_state=17)
    print(json.dumps(classifier.metrics, indent=2))

    print("\n[2/3] Past-only walk-forward validation (last 25k candles)...")
    wf_frame = frame.tail(25_000).reset_index(drop=True)
    wf = walk_forward_validate(
        wf_frame, horizon=3, train_window=5_000,
        test_window=1_000, max_folds=5, random_state=17,
    )
    print(json.dumps(wf["metrics"], indent=2))

    print("\n[3/3] Candle-by-candle multi-strategy plan and trade simulation...")
    simulation = run_candle_simulation(
        frame, initial_equity=10_000, risk_fraction=0.005,
        spread_bps=2.0, slippage_bps=1.0, commission_bps=0.2,
        stop_atr=1.5, target_atr=3.0,
    )
    print(json.dumps(simulation["metrics"], indent=2))

    OUT.mkdir(parents=True, exist_ok=True)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    save_model(classifier, str(MODEL))
    pd.DataFrame(simulation["plans"]).to_csv(OUT / "candle_plans.csv", index=False)
    pd.DataFrame(simulation["trades"]).to_csv(OUT / "trade_ledger.csv", index=False)
    pd.DataFrame(simulation["candle_log"]).to_csv(OUT / "candle_decisions.csv", index=False)
    report = {
        "experiment": "FAIS EURUSD H1 candle-by-candle strategy research",
        "symbol": "EURUSD", "timeframe": "H1", "source": "HistData.com",
        "price_side": "bid", "original_rows": len(original),
        "complete_rows": len(frame), "excluded_partial_rows": len(original) - len(frame),
        "first_timestamp": str(frame.timestamp.min()),
        "last_timestamp": str(frame.timestamp.max()),
        "classifier_holdout": classifier.metrics,
        "classifier_walk_forward": wf["metrics"],
        "classifier_walk_forward_folds": wf["folds"],
        "strategy_simulation": simulation["metrics"],
        "simulation_assumptions": simulation["assumptions"],
        "limitations": [
            "Only complete H1 source-minute candles are included.",
            "HistData source is bid OHLC; historical ask spread is unavailable.",
            "Source uses fixed UTC-5 conversion; daylight-saving alignment needs independent review.",
            "The latest source observation may lag the download request date.",
            "Strategy rules are transparent hypotheses, not learned institutional order flow.",
            "OHLC cannot reveal intrabar ordering; ambiguous stop/target touches assume stop first.",
            "Spread, slippage and commission are assumptions, not observed fills.",
            "No swap, market impact, liquidity, rejected orders or broker execution is modeled.",
            "Classifier class probabilities are not calibrated probabilities of profit.",
            "This artifact is for research only; broker execution remains disabled."
        ],
        "artifacts": {
            "model": str(MODEL),
            "plans": str(OUT / "candle_plans.csv"),
            "trades": str(OUT / "trade_ledger.csv"),
            "decisions": str(OUT / "candle_decisions.csv"),
        },
    }
    (OUT / "research_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nRESEARCH COMPLETE — NO BROKER ORDERS SENT")
    print(f"Report: {OUT / 'research_report.json'}")


if __name__ == "__main__":
    main()
