# Local MT5 demo observation

FAIS includes a read-only MT5 adapter for a local Windows run alongside the
MetaTrader 5 desktop terminal. Render cannot directly reach a terminal on your PC.

## Start locally on Windows

1. Keep MT5 open and logged into the MetaQuotes-Demo account.
2. Open PowerShell in the cloned repository folder.
3. Install dependencies:

   python -m pip install -r requirements.txt
   python -m pip install MetaTrader5

4. Start the local API:

   python -m uvicorn fais.api:app --host 127.0.0.1 --port 8000

5. In another PowerShell window, test:

   Invoke-RestMethod http://127.0.0.1:8000/v1/mt5/status
   Invoke-RestMethod "http://127.0.0.1:8000/v1/mt5/market?symbol=EURUSD&timeframe=H1"
   Invoke-RestMethod "http://127.0.0.1:8000/v1/mt5/analyze?symbol=EURUSD"

Use the exact broker symbol from Market Watch if it has a suffix.

## Safety boundaries

- The adapter refuses to operate unless MT5 reports a DEMO account.
- It reads account metadata, quotes and completed OHLC candles only.
- The currently-forming candle is excluded from analysis.
- Invalid or absent ticks are returned as unavailable, never as a zero price.
- There are no order-send, modify-order or close-position methods or API routes.
- The local API binds to 127.0.0.1; do not expose it to the public internet.
- This phase records observations only; it does not prove predictive skill or profitability.

Do not share MT5 passwords, investor passwords, or account identifiers in chat.


## Export historical demo candles for research

FAIS can export completed candles from the connected local MT5 DEMO terminal:

```powershell
New-Item -ItemType Directory -Force .\data | Out-Null
Invoke-WebRequest "http://127.0.0.1:8000/v1/mt5/export?symbol=EURUSD&timeframe=H1&count=5000" -OutFile ".\data\eurusd_h1_mt5_demo.csv"
```

Supported timeframes are M5, M15, M30, H1, H4 and D1; requested count is
capped at 10,000 and actual availability depends on MT5's locally cached broker
history. The export contains completed OHLCV bars only. It does not contain
account identifiers, passwords or orders. Inspect the CSV and retain its
symbol/timeframe/source metadata before model experiments. A longer history is
not automatically a better dataset: validate gaps, duplicates, spread
assumptions and regime coverage before training.
