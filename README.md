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
- Rolling walk-forward validation; each fold trains only on earlier observations, purges overlapping labels and is capped at 10 folds by default to limit CPU use.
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

## Local MetaTrader 5 demo observation (v0.5)

A read-only MT5 adapter is available for a local Windows run alongside the desktop terminal. It refuses non-demo accounts, excludes the forming candle, treats invalid ticks as unavailable, and has no order execution methods. See docs/MT5_DEMO.md. Render cannot directly connect to a terminal running on your PC.

## API

- GET /health — service status, storage backend and execution flags.
- GET /v1/market?symbol=EUR/USD — latest bar, source and data freshness.
- GET /v1/mt5/status — local MT5 demo terminal status (Windows only).
- GET /v1/mt5/market?symbol=EURUSD&timeframe=H1 — completed demo candles and quote.
- GET /v1/mt5/export?symbol=EURUSD&timeframe=H1&count=5000 — download completed MT5 demo candles as CSV for local research.
- GET /v1/mt5/analyze?symbol=EURUSD — technical observation logged from completed demo candles.
- GET /v1/analyze?symbol=EUR/USD — transparent technical baseline signal.
- GET /v1/backtest?symbol=EUR/USD&strategy=trend_following — ATR-bracketed simulation (also supports mean_reversion).
- GET /v1/backtest/compare?symbol=EUR/USD — compare both rule-based baselines using the same dataset and costs.
- POST /v1/model/train?symbol=EUR/USD — train/save a local model.
- GET /v1/model/predict?symbol=EUR/USD — latest experimental model classification.
- GET /v1/model/walk-forward?symbol=EUR/USD — purged rolling out-of-sample classification evaluation.
- GET /v1/model/walk-forward-backtest?symbol=EUR/USD — cost-aware simulation trading only out-of-sample model predictions.
- GET /v1/signals — recent signal journal.
- GET /v1/safety — risk limits and execution status.
- GET /v1/portfolio/correlation — timestamp-aligned cross-instrument return correlations.
- POST /v1/portfolio/risk-check — conservative paper-only portfolio stop-risk, leverage, daily-loss and position-count checks.

Supported symbols: EUR/USD, GBP/USD and XAU/USD. Compact aliases such as EURUSD are accepted.

## Persistent journal storage

SQLite is the local default. Render's free service filesystem is ephemeral, so SQLite records and saved model files can be lost on restarts/redeploys. For a durable signal journal, configure a PostgreSQL connection string as DATABASE_URL in the hosting provider's secret environment settings. The app creates the fais_signals table automatically. Do not paste database passwords into chat or commit them. Model artifacts are stored under `FAIS_MODEL_DIR` (default `data/models`). Set this to a persistent mounted directory when one is available; otherwise retrain after a Render restart/redeploy. Atomic writes protect against partially written model files but do not make an ephemeral filesystem durable.

## Backtesting and strategy comparison

The simulator uses causal ATR from completed bars, enters at the next bar open, estimates position size including estimated round-trip costs, and uses 1.5 ATR stops with 3 ATR targets. A full quoted spread is split across entry/exit; slippage and commission are charged per side. Stop gaps fill at the adverse bar open; ambiguous stop/target touches resolve to the stop. Positions still open at the end of the dataset are liquidated at the last close.

Metrics include net return/P&L, trade count, win rate, profit factor, per-trade expectancy, expectancy in R, average wins/losses, maximum drawdown, consecutive win/loss streaks and H1-assumption annualized Sharpe/Sortino. Annualized risk ratios assume hourly bars across 252 trading days; do not compare them across timeframes without adjusting annualization. Strategy comparison evaluates trend-following and mean-reversion rules over the same input period. It is an in-sample descriptive comparison, not proof that the top-ranked strategy will work out-of-sample.

Default simulated costs are 1.5 bps full spread, 0.5 bps slippage per side and 0.2 bps commission per side. These are placeholders, not verified broker quotes. Set realistic instrument- and account-specific costs before interpreting any result.

## Safety and limitations

FAIS is manual-execution research software, not an autonomous trading bot. No broker order endpoint is included, no broker is connected, and live execution is disabled by design. The risk module is a research sizing/gating component, not a substitute for broker-side controls.

Backtesting remains a baseline, not an institutional-grade simulator. It does not fully model financing/swap, variable spreads, liquidity, partial fills, rejected orders, market gaps, portfolio covariance or all instrument-specific contract/tick-value conventions. Model class scores are not calibrated probabilities of profit. Historical performance does not predict future results. Not financial advice.


## Portfolio research diagnostics

The correlation endpoint aligns hourly close-to-close returns by UTC timestamp before calculating Pearson correlations. It reports sample coverage and highly correlated pairs. It is descriptive only: it does not infer contract sizes, net exposure, margin, covariance-adjusted risk or a recommended allocation. Synthetic demonstration data must not be interpreted as real market correlation.
