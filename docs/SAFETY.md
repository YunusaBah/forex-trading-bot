# Safety and validation policy

1. Live trading is disabled. No broker adapter or order-submission endpoint is exposed.
2. The app defaults to synthetic data unless a CSV or provider key is configured. The dashboard and API identify the source.
3. Never interpret a BUY/SELL/HOLD output as a guarantee or a personalized recommendation.
4. Validate all data timestamps, OHLC relationships, missing values and duplicates.
5. Use chronological splits and walk-forward evaluation before considering a model credible. A single holdout score is not evidence of profitability.
6. Backtests must account for spread, slippage, latency, swap/financing, rejected orders and realistic execution. Current simulator remains a baseline.
7. Risk limits are defaults, not a guarantee against gaps or losses.
8. Keep API keys in deployment environment variables, never in source control.
9. Do not enable live execution without separate authorization, independent security review, broker sandbox tests, kill switches, monitoring and legal/regulatory review.
