"""Download long-range Dukascopy candles in resumable calendar-year chunks.

Research data only. This feed is independent of the user's MT5 broker and is not
a source of executable quotes or guaranteed identical broker pricing.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd

TIMEFRAMES = ("m5", "m15", "m30", "h1", "h4", "d1")
INSTRUMENTS = ("eurusd", "gbpusd", "xauusd")
PACKAGE = "dukascopy-node@1.51.1"
COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def years_before(end: date, years: int) -> date:
    try:
        return end.replace(year=end.year - years)
    except ValueError:  # 29 February
        return end.replace(year=end.year - years, day=28)


def date_chunks(start: date, end: date) -> list[tuple[date, date]]:
    """Return contiguous, non-overlapping [start, end) calendar-year chunks."""
    if end <= start:
        raise ValueError("end date must be later than start date")
    chunks = []
    cursor = start
    while cursor < end:
        boundary = min(date(cursor.year + 1, 1, 1), end)
        chunks.append((cursor, boundary))
        cursor = boundary
    return chunks


def normalize_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "timestamp" not in frame:
        raise ValueError(f"{path} has no timestamp column")
    raw_ts = pd.to_numeric(frame["timestamp"], errors="coerce")
    if raw_ts.notna().all():
        frame["timestamp"] = pd.to_datetime(raw_ts, unit="ms", utc=True, errors="coerce")
    else:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    for column in ("open", "high", "low", "close"):
        if column not in frame:
            raise ValueError(f"{path} is missing {column}")
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "volume" not in frame:
        frame["volume"] = 0.0
    frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce").fillna(0.0)
    frame = frame[COLUMNS].dropna(subset=COLUMNS[:5])
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    if not frame.empty:
        prices = frame[["open", "high", "low", "close"]]
        if (prices <= 0).any().any():
            raise ValueError(f"{path} contains non-positive prices")
        if (frame["high"] < prices.max(axis=1)).any():
            raise ValueError(f"{path} contains invalid high values")
        if (frame["low"] > prices.min(axis=1)).any():
            raise ValueError(f"{path} contains invalid low values")
    return frame


def quality_report(frame: pd.DataFrame, timeframe: str) -> dict:
    seconds = {"m5": 300, "m15": 900, "m30": 1800, "h1": 3600,
               "h4": 14400, "d1": 86400}[timeframe]
    deltas = frame["timestamp"].diff().dropna().dt.total_seconds()
    gaps = deltas[deltas > seconds * 1.5]
    return {
        "bars": int(len(frame)),
        "first_timestamp_utc": frame["timestamp"].iloc[0].isoformat() if len(frame) else None,
        "last_timestamp_utc": frame["timestamp"].iloc[-1].isoformat() if len(frame) else None,
        "duplicate_timestamps_after_deduplication": 0,
        "invalid_ohlc_rows_after_validation": 0,
        "interval_gaps_over_1_5x_timeframe": int(len(gaps)),
        "largest_observed_gap_seconds": float(deltas.max()) if len(deltas) else None,
        "note": "Gap counts include weekends, holidays and possible feed omissions; inspect before training."
    }


def run_cli(command: list[str], cwd: Path) -> subprocess.CompletedProcess:
    """Run the Dukascopy CLI on Windows and POSIX.

    On Windows, npx is installed as npx.cmd. CreateProcess cannot launch that
    command shim as a normal executable, so invoke it through the command shell.
    """
    if os.name == "nt":
        npx_cmd = shutil.which("npx.cmd")
        if not npx_cmd:
            raise RuntimeError(
                "Could not find npx.cmd. Install Node.js/npm and ensure "
                r"C:\Program Files\nodejs is on PATH, then reopen PowerShell."
            )
        windows_command = [npx_cmd, *command[1:]]
        return subprocess.run(
            subprocess.list2cmdline(windows_command),
            cwd=cwd,
            check=False,
            shell=True,
        )
    return subprocess.run(command, cwd=cwd, check=False)


def run_download(symbol: str, timeframe: str, start: date, end: date,
                 output_root: Path, batch_size: int, batch_pause_ms: int) -> Path | None:
    partition = output_root / "raw" / symbol / timeframe / f"{start}_{end}"
    partition.mkdir(parents=True, exist_ok=True)
    existing = list(partition.glob("*.csv"))
    if existing:
        print(f"[SKIP] Existing chunk: {symbol} {timeframe} {start} to {end}")
        return existing[0]

    workdir = partition / "work"
    workdir.mkdir(exist_ok=True)
    command = [
        "npx", "--yes", PACKAGE,
        "-i", symbol, "-from", start.isoformat(), "-to", end.isoformat(),
        "-t", timeframe, "-f", "csv", "-v", "--flats",
        "--batch-size", str(batch_size), "--batch-pause", str(batch_pause_ms),
        "--retries", "3", "--rate-limit-retries", "3", "--cache",
    ]
    print(f"[DOWNLOAD] {' '.join(command)}")
    completed = run_cli(command, workdir)
    download_dir = workdir / "download"
    candidates = sorted(download_dir.glob("*.csv")) if download_dir.exists() else []
    if completed.returncode != 0:
        raise RuntimeError(
            f"Dukascopy CLI failed ({completed.returncode}) for {symbol} {timeframe} {start}"
        )
    if not candidates:
        print(f"[EMPTY] No CSV returned for {symbol} {timeframe} {start} to {end}")
        return None
    destination = partition / candidates[-1].name
    if candidates[-1] != destination:
        destination.write_bytes(candidates[-1].read_bytes())
    return destination


def collect(symbol: str, years: int, timeframes: list[str], output_root: Path,
            start_override: date | None, end_override: date | None,
            batch_size: int, batch_pause_ms: int) -> dict:
    end = end_override or datetime.now(timezone.utc).date()
    start = start_override or years_before(end, years)
    chunks = date_chunks(start, end)
    manifest = {
        "provider": "Dukascopy public historical feed via dukascopy-node",
        "package_version": "1.51.1",
        "symbol": symbol,
        "requested_start_date_inclusive": start.isoformat(),
        "requested_end_date_exclusive": end.isoformat(),
        "requested_years_parameter": years,
        "price_side": "bid",
        "timeframes": {},
        "limitations": [
            "This is Dukascopy feed data, not MetaQuotes-Demo broker-specific pricing.",
            "Bid OHLC candles do not provide historical ask spread or executable fill prices.",
            "Volume is provider-supplied tick volume/volume measure, not centralized forex exchange volume.",
            "Availability differs by instrument and timeframe; requested dates are not proof of returned coverage.",
            "Weekend, holiday and feed gaps require review before model training."
        ],
    }
    for timeframe in timeframes:
        files = []
        for chunk_start, chunk_end in chunks:
            path = run_download(symbol, timeframe, chunk_start, chunk_end, output_root,
                                batch_size, batch_pause_ms)
            if path:
                files.append(path)
        frames = [normalize_csv(path) for path in files]
        frames = [frame for frame in frames if not frame.empty]
        if not frames:
            manifest["timeframes"][timeframe] = {
                "status": "no_data", "chunks_downloaded": len(files)
            }
            continue
        combined = pd.concat(frames, ignore_index=True)
        combined = combined.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
        target = output_root / f"{symbol}_{timeframe}_{start}_{end}_dukascopy.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(target, index=False, date_format="%Y-%m-%dT%H:%M:%S%z")
        manifest["timeframes"][timeframe] = {
            "status": "downloaded",
            "chunks_downloaded": len(files),
            "dataset_file": str(target),
            **quality_report(combined, timeframe),
        }
        print(f"[SAVED] {target} — {len(combined):,} bars")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", choices=INSTRUMENTS, default="eurusd")
    parser.add_argument("--years", type=int, default=10)
    parser.add_argument("--timeframes", default=",".join(TIMEFRAMES))
    parser.add_argument("--from-date", type=date.fromisoformat)
    parser.add_argument("--to-date", type=date.fromisoformat)
    parser.add_argument("--output", type=Path, default=Path("data/historical/dukascopy"))
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--batch-pause-ms", type=int, default=2000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected = [item.strip().lower() for item in args.timeframes.split(",") if item.strip()]
    if args.years < 1 or args.years > 20:
        raise SystemExit("--years must be between 1 and 20")
    if not selected or any(item not in TIMEFRAMES for item in selected):
        raise SystemExit(f"--timeframes must contain only: {', '.join(TIMEFRAMES)}")
    if args.batch_size < 1 or args.batch_size > 10 or args.batch_pause_ms < 500:
        raise SystemExit("Use batch-size 1–10 and batch-pause-ms >= 500 to avoid aggressive requests")
    end = args.to_date or datetime.now(timezone.utc).date()
    start = args.from_date or years_before(end, args.years)
    manifest = collect(args.symbol, args.years, selected, args.output, start, end,
                       args.batch_size, args.batch_pause_ms)
    report_path = args.output / f"{args.symbol}_collection_manifest.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[REPORT] {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
