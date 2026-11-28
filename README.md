# FAIS — Forex Autonomous Intelligence System

FAIS is a research-first Forex intelligence platform with a dashboard, OHLCV data adapters, causal technical features, local machine-learning experiments, purged walk-forward validation, cost-aware backtesting, risk gates and a paper-signal journal.

## Live demo and data-source honesty

The hosted dashboard is served at the root URL. If no CSV or provider key is configured, the app uses deterministic synthetic demonstration data. The API and dashboard identify the active source. Synthetic prices are not market quotes and must not be treated as live trading signals.

## Included capabilities

- FastAPI API and responsive dashboard.
- EUR/USD, GBP/USD and XAU/USD instrument support.
- Validated OHLCV CSV ingestion.
- Optional Twelve Data and read-only OANDA candle adapters.
- Causal EMA, RSI, MACD, ATR, Bollinger width, return and volatility features.
- Local scikit-learn Random Forest; no paid LLM/API required.
- Chronological holdout with a label-horizon embargo.
- Rolling walk-forward validation; each fold trains only on earlier observations and purges overlapping labels.
- Backtest with next-bar-open entries, spread/slippage assumptions, stop-first intrabar tie-break, daily-loss/drawdown/leverage gates and final-bar liquidation.
- Position sizing with a 0.5% maximum per-trade risk cap.
- SQLite signal journal locally; PostgreSQL journal support via DATABASE_URL.
- Pytest suite and GitHub Actions CI.

## Run locally

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn fais.api:app --reload
```

Open http://127.0.0.1:8000.

## Market data

Choose one of these sources:

1. Put market.csv in data/ for EUR/USD, or market_EUR_USD.csv, market_GBP_USD.csv and market_XAU_USD.csv for individual instruments. CSV columns: timestamp,open,high,low,close; optional volume.
2. Set TWELVE_DATA_API_KEY for Twelve Data hourly candles.
3. Set OANDA_API_TOKEN and optionally OANDA_ENV=practice for read-only OANDA candles. The OANDA adapter only fetches candles; it does not submit orders.
4. Without a source, the system uses synthetic demo data.

Never commit API keys. Provider availability, quote delay, licensing and quotas depend on the provider/account.

## API

- GET /health — service status, storage backend and execution flags.
- GET /v1/market?symbol=EUR/USD — latest bar, source and chart history.
- GET /v1/analyze?symbol=EUR/USD — transparent technical baseline signal.
- GET /v1/backtest?symbol=EUR/USD — risk-gated baseline simulation.
- POST /v1/model/train?symbol=EUR/USD — train/save a local model.
- GET /v1/model/predict?symbol=EUR/USD — latest experimental model classification.
- GET /v1/model/walk-forward?symbol=EUR/USD — purged rolling out-of-sample evaluation.
- GET /v1/signals — recent signal journal.
- GET /v1/safety — risk limits and execution status.\n- GET /v1/portfolio/correlation — timestamp-aligned cross-instrument return correlations.

Supported symbols: EUR/USD, GBP/USD and XAU/USD. Compact aliases such as EURUSD are accepted.

## Persistent journal storage

SQLite is the local default. Render's free service filesystem is ephemeral, so SQLite records and saved model files can be lost on restarts/redeploys. For a durable signal journal, configure a PostgreSQL connection string as DATABASE_URL in the hosting provider's secret environment settings. The app creates the fais_signals table automatically. Do not paste database passwords into chat or commit them. Model artifacts are stored under `FAIS_MODEL_DIR` (default `data/models`). Set this to a persistent mounted directory when one is available; otherwise retrain after a Render restart/redeploy. Atomic writes protect against partially written model files but do not make an ephemeral filesystem durable.

## Safety and limitations

FAIS is manual-execution research software, not an autonomous trading bot. No broker order endpoint is included, no broker is connected, and live execution is disabled by design. The risk module is a research sizing/gating component, not a substitute for broker-side controls.

Backtesting remains a baseline, not an institutional-grade simulator. It does not fully model financing/swap, variable spreads, liquidity, partial fills, rejected orders, market gaps, portfolio covariance or all instrument-specific contract/tick-value conventions. Model class scores are not calibrated probabilities of profit. Historical performance does not predict future results. Not financial advice.


## Portfolio research diagnostics

The correlation endpoint aligns hourly close-to-close returns by UTC timestamp before calculating Pearson correlations. It reports sample coverage and highly correlated pairs. It is descriptive only: it does not infer contract sizes, net exposure, margin, covariance-adjusted risk or a recommended allocation. Synthetic demonstration data must not be interpreted as real market correlation.
