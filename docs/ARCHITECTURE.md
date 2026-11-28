# FAIS architecture (v0.2)

- API: FastAPI read-only research endpoints.
- Data: strict OHLCV validation, optional Twelve Data adapter, local CSV override, synthetic demo fallback.
- Features: causal EMA, RSI, MACD, ATR, Bollinger width and return/volatility features.
- ML: local Random Forest classifier; chronological holdout split; no paid AI service.
- Backtest: next-bar-open entries, explicit spread/slippage, stop-first intrabar tie-break, equity/drawdown metrics.
- Risk: deterministic position sizing and daily loss / exposure gates.
- Journal: SQLite signal history for paper/research review.
- UI: responsive dashboard served by FastAPI.
- CI: pytest on pushes and pull requests.

All model and strategy outputs are research signals, not financial advice. Live broker execution is deliberately absent.
