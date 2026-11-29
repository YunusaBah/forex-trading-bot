# FAIS v0.6 — Multi-timeframe research gate

## Purpose
Adds a research-only seven-timeframe context builder for M1, M5, M15, M30,
H1, H4 and D1. It does not connect to MT5 and does not submit orders.

## Causal alignment
Each candle is made available at `timestamp + timeframe duration`. The
base H1 decision is made at the H1 close. Every other timeframe is attached
using a backward as-of join on its close time. Exact close-time matches are
allowed; future or still-forming candles are not.

Rows with a `source_minutes` field are filtered to complete source coverage
for that timeframe. All seven inputs are mandatory. A stale or missing
timeframe causes WAIT.

## Eligibility hypothesis
- D1, H4, H1, M30 and M15 must have non-neutral, aligned EMA20/EMA50/MACD trends.
- M5 and M1 may be neutral but must not strongly oppose that direction.
- The existing H1 strategy engine must independently produce a matching setup.
- This is a deliberately strict hypothesis to evaluate, not a proven profitable
  strategy. Strict agreement may produce few or zero trades.

## Data caveats
HistData is bid-side and its timestamp conversion is fixed UTC-5 without DST.
The MTF engine does not correct those upstream limitations. It checks candle
freshness, not market-session calendars. Missing/partial source data can make
a timeframe stale and force WAIT. Lower-timeframe volume is provider-specific.

## Safety
No broker API, order method, account credentials, or execution code is used.
This module is not authorized for live or demo order execution. Before any
execution consideration, add a full gap-aware multi-timeframe simulator,
bid/ask-aware costs, session/DST validation, independent walk-forward tests,
and untouched holdout evaluation. Never tune on the final holdout.
