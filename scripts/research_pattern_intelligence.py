"""Run causal multi-timeframe pattern discovery on imported EURUSD data."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from fais.pattern_intelligence import discover_patterns, build_mtf_snapshot, TIMEFRAME_MINUTES

DATA = Path("data/historical/histdata")
OUT = Path("reports/pattern_intelligence")
FRAMES = ("M1", "M5", "M15", "H1", "H4", "D1")


def load_frame(tf: str) -> pd.DataFrame:
    path = DATA / f"eurusd_{tf.lower()}_histdata.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing timeframe dataset: {path}")
    frame = pd.read_csv(path, parse_dates=["timestamp"])
    if tf != "M1":
        expected = TIMEFRAME_MINUTES[tf]
        if "source_minutes" not in frame:
            raise ValueError(f"{tf} missing source_minutes; refusing unverified bars")
        frame = frame.loc[frame.source_minutes == expected].copy()
    return frame


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {tf: load_frame(tf) for tf in FRAMES}
    events = []
    manifest = {}
    for tf, frame in frames.items():
        found = discover_patterns(frame, tf)
        if not found.empty:
            events.append(found)
        manifest[tf] = {
            "bars_loaded": int(len(frame)),
            "first_open": str(pd.to_datetime(frame.timestamp, utc=True).min()),
            "last_open": str(pd.to_datetime(frame.timestamp, utc=True).max()),
            "patterns_found": int(len(found)),
            "pattern_counts": found.pattern.value_counts().to_dict() if not found.empty else {},
        }
    combined = pd.concat(events, ignore_index=True) if events else pd.DataFrame(
        columns=["timestamp", "timeframe", "pattern", "direction", "level", "details"])
    combined.to_csv(OUT / "pattern_events.csv", index=False)
    # MTF snapshots are generated at H1 close timestamps and use only bars whose
    # close timestamp is no later than the decision timestamp.
    decisions = pd.Series(pd.to_datetime(frames["H1"].timestamp, utc=True) +
                          pd.Timedelta(hours=1))
    snapshot = build_mtf_snapshot(frames, decisions)
    snapshot.to_csv(OUT / "mtf_context.csv", index=False)
    report = {
        "research_only": True,
        "no_orders": True,
        "symbol": "EURUSD",
        "timeframes": manifest,
        "events_total": int(len(combined)),
        "event_counts": combined.groupby(["timeframe", "pattern"]).size().to_dict()
            if not combined.empty else {},
        "methodology": {
            "pivot_confirmation": "pivot_left=3, pivot_right=3; event only after right bars close",
            "double_top_bottom": "two confirmed pivots within 0.25 ATR, then neckline close break",
            "breakout_lookback_bars": 20,
            "mtf_alignment": "only candles with candle close time <= decision time",
            "important": "Pattern occurrence counts are not win rates or evidence of profitability.",
        },
        "limitations": [
            "HistData bid-only OHLC and fixed UTC-5 conversion without DST correction.",
            "No historical spread/commission data; this stage does not simulate trade fills.",
            "Patterns are candidate definitions requiring independent review and outcome studies.",
        ],
    }
    (OUT / "research_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))
    print("PATTERN DISCOVERY COMPLETE — RESEARCH ONLY, NO ORDERS")


if __name__ == "__main__":
    main()
