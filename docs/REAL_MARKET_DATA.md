# Real-market data workflow (v1)

FAIS separates two datasets instead of pretending one source is both deep history and
the user's current broker feed:

1. **Historical research:** HistData.com Generic ASCII M1 archives, imported locally
   and resampled into M1/M5/M15/M30/H1/H4/D1.
2. **Current broker observation:** completed candles recorded from the user's local
   MetaTrader 5 DEMO terminal. The recorder refuses non-demo accounts and has no
   order-placement code.

Dukascopy's public collector remains in the repository for provenance/reproducibility,
but it may currently fail with HTTP 403. Do not keep retrying it or treat it as an
available source until a small test download succeeds.

## A. Obtain historical M1 archives

Open the official HistData download page:
https://www.histdata.com/download-free-forex-data/

Choose **Generic ASCII → M1** and download monthly ZIP files for EUR/USD, GBP/USD
and XAU/USD. Keep the original ZIPs unchanged under:

```text
data/incoming/histdata/
```

The importer accepts the generic ASCII semicolon-separated M1 format. HistData says
its timestamps are fixed EST (UTC-5) without daylight-saving adjustment. The importer
adds five hours to convert those timestamps to UTC. Verify this convention against
the provider's current file specification before relying on session-of-day features.

## B. Import and resample

Run from the repository root:

```powershell
python scripts/import_histdata_archives.py --symbol EURUSD
python scripts/import_histdata_archives.py --symbol GBPUSD
python scripts/import_histdata_archives.py --symbol XAUUSD
```

The importer scans ZIP files in the input directory, validates OHLC, sorts and removes
duplicate timestamps, writes normalized CSVs and a JSON manifest under
`data/historical/histdata/`. To avoid mixing instruments, keep one symbol's ZIPs
in its own input folder and pass that folder explicitly, for example:

```powershell
python scripts/import_histdata_archives.py --symbol EURUSD --input data/incoming/histdata/EURUSD
```

The output manifest records actual rows and coverage. Resampled bars include
`source_minutes`; partial buckets are not filled with invented prices. Inspect
coverage and partial bars before training.

## C. Record current MetaQuotes-Demo candles

On Windows, with MT5 open and connected to MetaQuotes-Demo:

```powershell
python -m pip install MetaTrader5
python scripts/record_mt5_demo.py --symbols EURUSD,GBPUSD,XAUUSD --timeframes M5,M15,M30,H1,H4,D1
```

Stop with Ctrl+C. Completed candles are appended to
`data/live/mt5_demo/`. The script rejects non-demo accounts. Symbol names must match
your broker's Market Watch names (some brokers use suffixes). Keep this recorder
running while the terminal and market are available. It does not backfill years of
history and does not record every tick.

## D. Source and execution boundaries

- HistData M1 files are bid OHLC. Historical ask spread, commissions, swaps, slippage
  and fills are not supplied by these bars.
- HistData volume is not centralized exchange volume.
- MT5 DEMO candles reflect that demo server's feed, but are not a substitute for
  historical broker-side ask/bid tick data.
- Historical and MT5 datasets must remain separately labeled; never concatenate
  provider feeds without explicit alignment and source-aware evaluation.
- Synthetic demonstration candles are prohibited from ML training by the API guard.
- Training is still a research experiment; only purged chronological evaluation and
  cost-aware out-of-sample testing can justify further investigation.
- FAIS has no order execution endpoint. Demo observation is read-only.

## Provider references

- HistData downloads: https://www.histdata.com/download-free-forex-data/
- HistData FAQ and supported instruments/timeframes:
  https://www.histdata.com/f-a-q/
- HistData data-file specification:
  https://www.histdata.com/f-a-q/data-files-detailed-specification/
- FXCM public historical candle sample (EURUSD/GBPUSD M1/H1/D1, limited years):
  https://github.com/fxcm/MarketData
- EV Trading Labs catalogue (separate third-party source; current-year/M1 access
  requires an account): https://evtradelabs.com/data
