"""Import HistData.com Generic ASCII M1 ZIP archives and resample to FAIS timeframes.

HistData timestamps are documented as fixed EST (UTC-5) without DST changes.
The importer therefore converts source timestamps to UTC by adding five hours.
Use only Generic ASCII M1 ZIPs; do not mix providers in one dataset.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import zipfile

import pandas as pd

SYMBOLS = ("EURUSD", "GBPUSD", "XAUUSD")
TIMEFRAMES = {"M1": "1min", "M5": "5min", "M15": "15min",
              "M30": "30min", "H1": "1h", "H4": "4h", "D1": "1D"}
COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def read_histdata_zip(path: Path) -> pd.DataFrame:
    rows = []
    with zipfile.ZipFile(path) as archive:
        members = [n for n in archive.namelist()
                   if n.lower().endswith(".csv") and not n.endswith("/")]
        if not members:
            raise ValueError(f"{path} contains no CSV. Download Generic ASCII M1 format.")
        for member in members:
            with archive.open(member) as raw:
                frame = pd.read_csv(BytesIO(raw.read()), sep=";", header=None,
                                    names=COLUMNS, usecols=range(6), dtype=str,
                                    on_bad_lines="error")
            rows.append(frame)
    frame = pd.concat(rows, ignore_index=True)
    parsed = pd.to_datetime(frame["timestamp"].str.strip(),
                            format="%Y%m%d %H%M%S", errors="coerce")
    if parsed.isna().any():
        bad = int(parsed.isna().sum())
        raise ValueError(f"{path} contains {bad} invalid timestamps; expected YYYYMMDD HHMMSS.")
    # HistData documents fixed EST (UTC-5) with no DST adjustment.
    frame["timestamp"] = (parsed + pd.Timedelta(hours=5)).dt.tz_localize("UTC")
    for col in ("open", "high", "low", "close", "volume"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if frame[["open", "high", "low", "close"]].isna().any().any():
        raise ValueError(f"{path} contains missing/non-numeric OHLC values.")
    if frame[["open", "high", "low", "close"]].le(0).any().any():
        raise ValueError(f"{path} contains non-positive prices.")
    prices = frame[["open", "high", "low", "close"]]
    if frame["high"].lt(prices.max(axis=1)).any() or frame["low"].gt(prices.min(axis=1)).any():
        raise ValueError(f"{path} contains invalid OHLC ranges.")
    frame["volume"] = frame["volume"].fillna(0.0)
    return frame[COLUMNS]


def normalize_m1(paths: list[Path]) -> pd.DataFrame:
    if not paths:
        raise ValueError("No HistData ZIP files found.")
    frames = [read_histdata_zip(p) for p in sorted(paths)]
    result = pd.concat(frames, ignore_index=True)
    before = len(result)
    result = result.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    result.attrs["duplicate_rows_removed"] = before - len(result)
    if len(result) < 60:
        raise ValueError("At least 60 valid M1 rows are required.")
    return result


def resample(frame: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    if timeframe == "M1":
        return frame.copy()
    rule = TIMEFRAMES[timeframe]
    indexed = frame.set_index("timestamp")
    grouped = indexed.resample(rule, origin="start_day", label="left", closed="left")
    out = grouped.agg(open=("open", "first"), high=("high", "max"),
                      low=("low", "min"), close=("close", "last"),
                      volume=("volume", "sum"), source_minutes=("close", "count"))
    return out.dropna(subset=["open", "high", "low", "close"]).reset_index()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True, choices=SYMBOLS)
    parser.add_argument("--input", type=Path, default=Path("data/incoming/histdata"))
    parser.add_argument("--output", type=Path, default=Path("data/historical/histdata"))
    parser.add_argument("--timeframes", default="M1,M5,M15,M30,H1,H4,D1")
    args = parser.parse_args()
    paths = sorted(p for p in args.input.rglob("*.zip")\n                   if args.symbol.lower() in p.name.lower()\n                   or args.symbol.lower() in str(p.parent).lower())
    if not paths:
        raise SystemExit(f"No .zip archives found under {args.input}")
    m1 = normalize_m1(paths)
    selected = [x.strip().upper() for x in args.timeframes.split(",") if x.strip()]
    if not selected or any(x not in TIMEFRAMES for x in selected):
        raise SystemExit(f"Timeframes must be: {', '.join(TIMEFRAMES)}")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "provider": "HistData.com",
        "symbol": args.symbol,
        "source_format": "Generic ASCII M1 ZIP",
        "price_side": "bid",
        "source_timezone": "fixed EST (UTC-5), no DST adjustment",
        "utc_conversion": "source timestamp + 5 hours",
        "requested_files": [str(p) for p in paths],
        "source_zip_count": len(paths),
        "duplicate_m1_rows_removed": int(m1.attrs.get("duplicate_rows_removed", 0)),
        "timeframes": {},
        "limitations": [
            "HistData M1 bars are bid-side OHLC; historical ask spread is not included.",
            "HistData volume is provider-specific and is not centralized FX exchange volume.",
            "Fixed EST timestamps are shifted by +5 hours to UTC; do not apply daylight-saving conversion.",
            "This is historical data, not a live quote feed or the user's MetaQuotes-Demo broker feed.",
            "Resampled bars may be partial when source M1 minutes are missing; inspect source_minutes.",
            "Review licensing/terms for the intended use and retain provider attribution."
        ],
    }
    for tf in selected:
        out = resample(m1, tf)
        target = args.output / f"{args.symbol.lower()}_{tf.lower()}_histdata.csv"
        out.to_csv(target, index=False, date_format="%Y-%m-%dT%H:%M:%S%z")
        manifest["timeframes"][tf] = {
            "status": "imported", "file": str(target), "bars": int(len(out)),
            "first_timestamp_utc": out["timestamp"].iloc[0].isoformat() if len(out) else None,
            "last_timestamp_utc": out["timestamp"].iloc[-1].isoformat() if len(out) else None,
            "minimum_source_minutes": int(out["source_minutes"].min()) if "source_minutes" in out and len(out) else (1 if len(out) else 0),
            "maximum_source_minutes": int(out["source_minutes"].max()) if "source_minutes" in out and len(out) else (1 if len(out) else 0),
        }
        print(f"[SAVED] {target} — {len(out):,} bars")
    manifest_path = args.output / f"{args.symbol.lower()}_histdata_manifest.json"
    manifest["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[MANIFEST] {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
