# FAIS — Forex Autonomous Intelligence System

FAIS is a research-first Forex intelligence sandbox with an interactive browser dashboard, technical indicator analysis, market regime detection, and a baseline historical backtest.

## Live demo
The dashboard is served at the root URL. It uses a deterministic, generated EUR/USD-style hourly series. It is **not connected to a live market feed** and **cannot place broker orders**.

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```
Open http://127.0.0.1:8000.

## Endpoints
- `GET /` interactive dashboard
- `GET /health` service health and execution safety status
- `GET /v1/demo/analyze` analysis of synthetic OHLCV data
- `GET /v1/demo/backtest` baseline simulation

## Safety and limitations
Research/paper mode only. No real-time prices, broker credentials, account access, or order routing. Backtest figures are illustrative, depend on simplified fill assumptions, and do not predict future performance. This is not financial advice. Do not use these outputs as the sole basis for financial decisions.
