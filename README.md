# FAIS — Forex Autonomous Intelligence System

FAIS is a research-first Forex intelligence platform with a responsive dashboard, OHLCV data adapters, causal technical features, local machine-learning training, transparent backtesting, risk gates and a SQLite paper-signal journal.

## Live demo
The hosted dashboard is served at the root URL. Unless you configure Twelve Data or upload your own CSV, it uses deterministic synthetic demonstration data. The dashboard identifies the active data source. Synthetic prices are not market quotes.

## Features
- FastAPI REST API and responsive dashboard.
- Optional Twelve Data hourly EUR/USD feed via `TWELVE_DATA_API_KEY`.
- Local CSV ingestion with OHLC validation.
- EMA, RSI, MACD, ATR, Bollinger width, return and volatility features.
- Scikit-learn Random Forest training with a chronological holdout.
- Baseline backtest with next-bar-open entries, spread/slippage and conservative stop-first handling.
- Position sizing and daily loss / open-position risk gates.
- SQLite research signal journal.
- Pytest and GitHub Actions CI.

## Run locally
```powershell
py -3.12 -m venv .venv
.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
uvicorn fais.api:app --reload
```
Open `http://127.0.0.1:8000`.

## API
- `GET /health` service status and live-execution flag
- `GET /v1/market` current data source and latest bar
- `GET /v1/analyze` technical signal and features
- `GET /v1/backtest` baseline simulation metrics
- `POST /v1/model/train` train/save local Random Forest
- `GET /v1/signals` recent paper signal journal
- `GET /v1/safety` configured risk caps and execution status

## Configure real market data
Set `TWELVE_DATA_API_KEY` in your hosting provider's environment settings. Never commit the key. The free/demo fallback remains synthetic when no key is configured. Provider quotas, licensing and delayed/realtime status depend on your Twelve Data plan.

## Quality and limitations
This is not an autonomous trading bot and does not submit broker orders. The current backtest is a transparent baseline, not an institutional-grade simulator. It does not yet model financing/swap, variable spreads, liquidity, partial fills, gaps, or full portfolio correlations. Model metrics are diagnostics only. Use demo accounts and independent validation; past performance does not predict future results. Not financial advice.
