# External historical market data collection

FAIS can collect public historical candles independently of the MetaTrader 5 terminal.
The first supported collector uses the Dukascopy public feed through the open-source
`dukascopy-node` CLI. This is a research-data source, not a broker connection.

## Why this source

- No MT5 terminal or broker login is required.
- Historical data can be requested by date range; the collector splits ten years into
  calendar-year chunks and resumes chunks already downloaded.
- Supports M5, M15, M30, H1, H4 and D1 candles.
- Uses slow batches, retries and a local cache to reduce request pressure.

Dukascopy documentation:
- Quick start: https://www.dukascopy-node.app/quick-start
- Batching and rate limits: https://www.dukascopy-node.app/custom-batching
- Node API and supported timeframes: https://www.dukascopy-node.app/config/node

The package is an independent open-source project and is not affiliated with or
endorsed by Dukascopy Bank SA.

## Prerequisites

- Python 3.11+
- Node.js and npm available on PATH
- Internet access

The collector uses `npx` to run pinned `dukascopy-node@1.51.1`; it does not require
an API key. The first run downloads the package. Do not run many copies in parallel.

## First collection: EUR/USD, ten years, six timeframes

From the repository root in PowerShell:

```powershell
python scripts/collect_dukascopy_history.py --symbol eurusd --years 10
```

This requests M5, M15, M30, H1, H4 and D1 from ten years ago up to the current UTC date.
It writes canonical CSV files and a JSON manifest under
`data/historical/dukascopy/`.

The collector deliberately runs one timeframe and one yearly chunk at a time. If
interrupted, rerun the same command; completed chunks are skipped. Default pacing is
five requests per batch with a two-second pause. If rate limited, stop and wait rather
than increasing concurrency.

After EUR/USD, repeat separately:

```powershell
python scripts/collect_dukascopy_history.py --symbol gbpusd --years 10
python scripts/collect_dukascopy_history.py --symbol xauusd --years 10
```

Availability can differ by symbol and timeframe. A successful command does not mean
ten years were returned. Read each manifest and inspect the first/last timestamp and
bar count before claiming coverage.

## Outputs and audit

- `<symbol>_<timeframe>_<start-date>_<end-date>_dukascopy.csv`: normalized, sorted, de-duplicated
  UTC OHLCV data.
- `<symbol>_collection_manifest.json`: source, requested date range, per-timeframe
  status, actual bar count, actual first/last timestamps and gap diagnostics.
- `raw/<symbol>/<timeframe>/...`: downloaded yearly chunks and CLI cache/work files.

Gap diagnostics count intervals larger than 1.5 times the timeframe. This includes
weekends and holidays as well as possible feed omissions; it is not a count of
confirmed missing trading candles. The CSV is not eligible for training until a
separate quality review approves it.

## Important data limitations

1. Dukascopy feed prices can differ from MetaQuotes-Demo quotes and from a future
   execution broker's prices.
2. The collector requests bid candles. It does not provide historical ask-side
   spreads, commissions, swaps, slippage or actual fills. Do not treat bid-only
   backtests as executable performance.
3. FX is decentralized; there is no single universal candle history or centralized
   volume. Provider volume is not exchange-wide traded volume.
4. M5 ten-year history is a large download (hundreds of thousands of bars per pair).
   Downloads may take a long time, be rate-limited, or have older periods unavailable.
5. Gold symbol availability/coverage must be confirmed from the actual returned files.
6. This tool does not retrieve data into ChatGPT's runtime. It runs on the user's
   computer and saves the files locally; upload the resulting CSVs and manifest for
   independent inspection.

Never use this source as a substitute for checking the actual broker's spreads,
contract specifications and execution quality on the demo account.
