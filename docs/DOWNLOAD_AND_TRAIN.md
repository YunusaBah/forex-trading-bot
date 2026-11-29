# Faster historical download and research workflow

## Download approximately 10 years of M1 history

The HistData website publishes M1 bars only; FAIS resamples them into M5, M15,
M30, H1, H4 and D1. HistData has no official API. The optional downloader uses
the community-maintained `histdata-fetcher` client to automate the public web
download flow. It is not affiliated with HistData and may need maintenance if
the website changes.

From PowerShell, at the repository root:

```powershell
git pull origin main
python -m pip install -e ".[historical-data]"
python scripts/download_histdata.py
```

Defaults: EURUSD, GBPUSD and XAUUSD; exact rolling 10-year date range through
today; at most two concurrent period requests. Downloading is performed on
your PC, not by GitHub or Render. The script processes one symbol/year at a
time, skips existing ZIPs, writes only complete successful periods, and records
failures in `data/incoming/histdata/download_manifest.json`. Run it again to
resume failed/missing years. Do not increase concurrency aggressively.

To start with EURUSD only (recommended on an 8 GB PC):

```powershell
python scripts/download_histdata.py --symbols EURUSD
```

To choose another range:

```powershell
python scripts/download_histdata.py --symbols EURUSD,GBPUSD,XAUUSD --start 2016-11-29 --end 2026-11-29
```

## Import and build all timeframes

After the downloads complete:

```powershell
python scripts/import_histdata_archives.py --symbol EURUSD --input data/incoming/histdata/EURUSD
python scripts/import_histdata_archives.py --symbol GBPUSD --input data/incoming/histdata/GBPUSD
python scripts/import_histdata_archives.py --symbol XAUUSD --input data/incoming/histdata/XAUUSD
```

The importer produces M1/M5/M15/M30/H1/H4/D1 files and manifests under
`data/historical/histdata/`. Check coverage, gaps and partial resampled bars
before training. A successful download is not proof that all periods have
complete market coverage.

## Data limitations

HistData M1 OHLC is bid-side, timestamps are fixed EST (UTC-5) without DST,
and volume is zero/not centralized FX volume. It does not provide historical
ask spread, commissions, swaps, slippage or broker fills. Keep this dataset
separate from MT5 demo candles. Do not commit raw downloaded ZIPs or derived
market data to the public repository; provider terms restrict redistribution.
