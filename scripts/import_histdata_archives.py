"""Import HistData.com Generic ASCII M1 ZIP archives with bounded memory.

Archives are processed in filename order. Only a one-day overlap is retained
between archives so resampled UTC day/session buckets are not split at file
boundaries. HistData timestamps are fixed EST (UTC-5), per provider docs.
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
    """Read and validate one archive only; never retain all ZIPs in memory."""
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
        raise ValueError(f"{path} contains {int(parsed.isna().sum())} invalid timestamps; expected YYYYMMDD HHMMSS.")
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
    return (frame[COLUMNS].sort_values("timestamp")
            .drop_duplicates("timestamp").reset_index(drop=True))


def normalize_m1(paths: list[Path]) -> pd.DataFrame:
    """Small-data helper retained for tests and diagnostics; not used by main."""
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
    indexed = frame.set_index("timestamp")
    grouped = indexed.resample(TIMEFRAMES[timeframe], origin="start_day",
                               label="left", closed="left")
    out = grouped.agg(open=("open", "first"), high=("high", "max"),
                      low=("low", "min"), close=("close", "last"),
                      volume=("volume", "sum"), source_minutes=("close", "count"))
    return out.dropna(subset=["open", "high", "low", "close"]).reset_index()


def append_csv(frame: pd.DataFrame, path: Path) -> None:
    if frame.empty:
        return
    frame.to_csv(path, mode="a", header=not path.exists(), index=False,
                 date_format="%Y-%m-%dT%H:%M:%S%z")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True, choices=SYMBOLS)
    parser.add_argument("--input", type=Path, default=Path("data/incoming/histdata"))
    parser.add_argument("--output", type=Path, default=Path("data/historical/histdata"))
    parser.add_argument("--timeframes", default="M1,M5,M15,M30,H1,H4,D1")
    parser.add_argument("--min-rows", type=int, default=60,
                        help="Minimum valid M1 rows required before output is accepted.")
    args = parser.parse_args()
    paths = sorted(p for p in args.input.rglob("*.zip")
                   if args.symbol.lower() in p.name.lower()
                   or args.symbol.lower() in str(p.parent).lower())
    if not paths:
        raise SystemExit(f"No .zip archives found under {args.input}")
    selected = [x.strip().upper() for x in args.timeframes.split(",") if x.strip()]
    if not selected or any(x not in TIMEFRAMES for x in selected):
        raise SystemExit(f"Timeframes must be: {', '.join(TIMEFRAMES)}")
    args.output.mkdir(parents=True, exist_ok=True)
    targets = {tf: args.output / f"{args.symbol.lower()}_{tf.lower()}_histdata.csv"
               for tf in selected}
    # Do not silently append to stale/previously generated outputs.
    for target in targets.values():
        if target.exists():
            target.unlink()

    manifest = {
        "provider": "HistData.com", "symbol": args.symbol,
        "source_format": "Generic ASCII M1 ZIP", "price_side": "bid",
        "source_timezone": "fixed EST (UTC-5), no DST adjustment",
        "utc_conversion": "source timestamp + 5 hours",
        "requested_files": [str(p) for p in paths], "source_zip_count": len(paths),
        "valid_m1_rows": 0, "duplicate_m1_rows_removed": 0,
        "timeframes": {},
        "limitations": [
            "HistData M1 bars are bid-side OHLC; historical ask spread is not included.",
            "HistData volume is provider-specific, not centralized FX exchange volume.",
            "Fixed EST timestamps are shifted by +5 hours to UTC; no DST adjustment is applied.",
            "This is historical data, not a live quote feed or MetaQuotes-Demo broker feed.",
            "Resampled bars may be partial when source M1 minutes are missing; inspect source_minutes.",
            "Review provider licensing/terms for intended use and retain attribution."
        ],
    }

    carry = pd.DataFrame(columns=COLUMNS)
    first_ts = last_ts = None
    for index, path in enumerate(paths, start=1):
        current = read_histdata_zip(path)
        if current.empty:
            continue
        manifest["valid_m1_rows"] += len(current)
        if first_ts is None:
            first_ts = current["timestamp"].min()
        # Merge only the retained trailing UTC day with this archive.
        combined = pd.concat([carry, current], ignore_index=True)
        before = len(combined)
        combined = (combined.sort_values("timestamp")
                    .drop_duplicates("timestamp").reset_index(drop=True))
        manifest["duplicate_m1_rows_removed"] += before - len(combined)
        if index < len(paths):
            # Hold the newest UTC day so H4/D1 buckets can finish in the next file.
            cutoff = combined["timestamp"].max().floor("D")
            ready = combined[combined["timestamp"] < cutoff]
            carry = combined[combined["timestamp"] >= cutoff].copy()
        else:
            ready, carry = combined, combined.iloc[0:0].copy()
        if not ready.empty:
            for tf in selected:
                if tf == "M1":
                    output = ready
                else:
                    output = resample(ready, tf)
                    duration = pd.Timedelta(TIMEFRAMES[tf])
                    # Exclude the bucket intersecting the retained tail.
                    if not carry.empty:
                        boundary = carry["timestamp"].min()
                        output = output[output["timestamp"] + duration <= boundary]
                append_csv(output, targets[tf])
        last_ts = current["timestamp"].max()
        print(f"[{index}/{len(paths)}] processed {path.name} ({len(current):,} valid rows)")

    if not carry.empty:
        for tf in selected:
            append_csv(resample(carry, tf), targets[tf])
    if manifest["valid_m1_rows"] < args.min_rows:
        for target in targets.values():
            target.unlink(missing_ok=True)
        raise SystemExit(f"Only {manifest['valid_m1_rows']} valid M1 rows; minimum is {args.min_rows}.")
    for tf, target in targets.items():
        if not target.exists():
            raise RuntimeError(f"No output generated for {tf}.")
        # Read only the timestamp column to keep final audit memory small.
        stamps = pd.read_csv(target, usecols=["timestamp"])["timestamp"]
        source_minutes = (pd.read_csv(target, usecols=["source_minutes"])["source_minutes"]
                          if tf != "M1" else None)
        manifest["timeframes"][tf] = {
            "status": "imported", "file": str(target), "bars": int(len(stamps)),
            "first_timestamp_utc": str(stamps.iloc[0]) if len(stamps) else None,
            "last_timestamp_utc": str(stamps.iloc[-1]) if len(stamps) else None,
            "minimum_source_minutes": int(source_minutes.min()) if source_minutes is not None and len(source_minutes) else (1 if len(stamps) else 0),
            "maximum_source_minutes": int(source_minutes.max()) if source_minutes is not None and len(source_minutes) else (1 if len(stamps) else 0),
        }
        print(f"[SAVED] {target} — {len(stamps):,} bars")
    manifest["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path = args.output / f"{args.symbol.lower()}_histdata_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[MANIFEST] {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
