"""Resumable HistData.com M1 downloader for local research datasets.

Downloads one symbol/year at a time, preserving source ZIP-compatible ASCII data.
No market orders, credentials, or broker connection are used.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timezone
import io
import json
import logging
from pathlib import Path
import zipfile

LOG = logging.getLogger("fais.histdata.download")
SYMBOLS = ("EURUSD", "GBPUSD", "XAUUSD")


def default_start() -> date:
    today = date.today()
    try:
        return today.replace(year=today.year - 10)
    except ValueError:  # leap day
        return today.replace(year=today.year - 10, day=28)


def period_ranges(start: date, end: date):
    for year in range(start.year, end.year + 1):
        left = max(start, date(year, 1, 1))
        right = min(end, date(year, 12, 31))
        if left <= right:
            yield left, right


def archive_frame(frame, symbol: str, start: date, end: date, destination: Path) -> int:
    required = {"datetime", "open", "high", "low", "close", "volume"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Unexpected HistData columns: {list(frame.columns)}")
    frame = frame.loc[
        (frame["datetime"].dt.date >= start) & (frame["datetime"].dt.date <= end)
    ].copy()
    frame = frame.sort_values("datetime").drop_duplicates("datetime")
    if frame.empty:
        raise ValueError("Provider returned no rows for this date range.")
    prices = frame[["open", "high", "low", "close"]]
    if prices.isna().any().any() or (prices <= 0).any().any():
        raise ValueError("Downloaded data contains missing or non-positive OHLC.")
    if (frame["high"] < prices.max(axis=1)).any() or (frame["low"] > prices.min(axis=1)).any():
        raise ValueError("Downloaded data contains invalid OHLC ranges.")

    text = io.StringIO(newline="")
    writer = csv.writer(text, delimiter=";", lineterminator="\n")
    for row in frame.itertuples(index=False):
        stamp = row.datetime.strftime("%Y%m%d %H%M%S")
        writer.writerow((stamp, f"{row.open:.8f}", f"{row.high:.8f}",
                         f"{row.low:.8f}", f"{row.close:.8f}", 0))
    member = f"DAT_ASCII_{symbol}_M1_{start:%Y%m%d}_{end:%Y%m%d}.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6) as archive:
        archive.writestr(member, text.getvalue())
    temporary.replace(destination)
    return len(frame)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", default="EURUSD,GBPUSD,XAUUSD")
    parser.add_argument("--start", type=date.fromisoformat, default=default_start(),
                        help="Start date YYYY-MM-DD (default: exactly 10 years ago).")
    parser.add_argument("--end", type=date.fromisoformat, default=date.today(),
                        help="End date YYYY-MM-DD (default: today).")
    parser.add_argument("--output", type=Path, default=Path("data/incoming/histdata"))
    parser.add_argument("--workers", type=int, default=2,
                        help="Concurrent monthly requests inside the fetcher; keep modest.")
    args = parser.parse_args()
    symbols = [value.strip().upper() for value in args.symbols.split(",") if value.strip()]
    if not symbols or any(symbol not in SYMBOLS for symbol in symbols):
        parser.error(f"symbols must be selected from: {', '.join(SYMBOLS)}")
    if args.start > args.end:
        parser.error("--start must be on or before --end")
    if not 1 <= args.workers <= 3:
        parser.error("--workers must be between 1 and 3")

    try:
        from histdata_fetcher import fetch_data
    except ImportError as exc:
        raise SystemExit(
            "Missing optional downloader dependency. Run: "
            "python -m pip install -e .[historical-data]"
        ) from exc

    summary = {"provider": "HistData.com", "format": "Generic ASCII M1",
               "requested_start": args.start.isoformat(),
               "requested_end": args.end.isoformat(), "symbols": {}}
    total = 0
    for symbol in symbols:
        symbol_dir = args.output / symbol
        symbol_dir.mkdir(parents=True, exist_ok=True)
        symbol_summary = {"completed_years": [], "failed_years": [], "rows": 0}
        for start, end in period_ranges(args.start, args.end):
            target = symbol_dir / f"{symbol}_{start:%Y%m%d}_{end:%Y%m%d}_M1.zip"
            if target.exists() and target.stat().st_size > 100:
                LOG.info("[%s %s] already downloaded; skipping", symbol, start.year)
                symbol_summary["completed_years"].append(start.year)
                continue
            LOG.info("[%s %s] requesting %s through %s",
                     symbol, start.year, start.isoformat(), end.isoformat())
            try:
                result = fetch_data(
                    pair=symbol, start_date=start.isoformat(), end_date=end.isoformat(),
                    timeframe="1min", output_format=None, max_workers=args.workers,
                )
                failures = list(getattr(result, "failed_periods", []) or [])
                if failures:
                    details = "; ".join(
                        f"{getattr(item, 'period_label', '?')}: {getattr(item, 'reason', item)}"
                        for item in failures
                    )
                    raise RuntimeError(f"provider reported incomplete periods: {details}")
                if not getattr(result, "ok", False):
                    raise RuntimeError("provider returned no usable rows")
                count = archive_frame(result.data, symbol, start, end, target)
                symbol_summary["completed_years"].append(start.year)
                symbol_summary["rows"] += count
                total += count
                LOG.info("[%s %s] SAVED %s rows -> %s",
                         symbol, start.year, f"{count:,}", target)
            except Exception as exc:
                target.unlink(missing_ok=True)
                symbol_summary["failed_years"].append(
                    {"year": start.year, "error": str(exc)}
                )
                LOG.error("[%s %s] FAILED: %s", symbol, start.year, exc)
        summary["symbols"][symbol] = symbol_summary

    summary["total_rows"] = total
    summary["generated_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest_path = args.output / "download_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOG.info("Finished. %s rows downloaded. Manifest: %s", f"{total:,}", manifest_path)
    return 1 if any(v["failed_years"] for v in summary["symbols"].values()) else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raise SystemExit(main())
