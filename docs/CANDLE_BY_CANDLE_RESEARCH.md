# Candle-by-candle EURUSD research

Run locally from the repository root after importing the HistData EURUSD archive:

```powershell
python scripts/train_eurusd_candle_research.py
```

The runner:
- Requires the imported EURUSD H1 CSV and its `source_minutes` completeness field.
- Uses only rows with exactly 60 source minutes.
- Trains the existing classifier with a chronological holdout and a past-only walk-forward evaluation.
- Runs the transparent candle-by-candle strategy engine. Every decision is made after a completed candle; simulated entries occur at the next candle open.
- Writes a model bundle and CSV ledgers under `models/research` and `reports/eurusd_h1_candle_research`.

The strategy engine currently evaluates trend pullbacks, breakouts, mean-reversion candidates and liquidity-sweep approximations. Evidence is explicit and inspectable. These are rule hypotheses, not proof of institutional order flow or guaranteed setups. Conflicting strategy directions result in WAIT. A trade is simulated only when a qualifying setup exists and risk/leverage checks pass.

## Important limitations

- This is H1-only for the first experiment; do not assume multi-timeframe confirmation is already implemented.
- OHLC bars cannot reveal the exact order of intrabar events. If both stop and target are touched, the simulator assumes the stop occurred first.
- The engine uses a fixed ATR stop/target baseline and estimated costs. These are parameters to test, not optimal settings.
- HistData is bid-side; historical ask prices and observed broker spread are not present.
- The source timestamp conversion uses fixed UTC-5 without DST adjustment.
- A strategy's score is a count-based evidence score, not a probability of winning.
- Do not optimize thresholds on the final holdout and then report that same holdout as independent evidence.
- No broker connection or order submission is used. MT5 execution remains disabled.

Review candle decisions and individual trades before considering any further training. Require separate out-of-sample validation, realistic broker costs, and demo forward testing before considering execution.
