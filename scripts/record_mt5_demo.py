"""Record completed candles from a connected MetaTrader 5 DEMO terminal.

Read-only data capture. This script has no order placement or account mutation calls.
Run locally on Windows with the MT5 terminal logged into a DEMO account.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import pandas as pd

TIMEFRAMES = {"M5": 5, "M15": 15, "M30": 30, "H1": 16385, "H4": 16388, "D1": 16408}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", default="EURUSD,GBPUSD,XAUUSD")
    parser.add_argument("--timeframes", default="M5,M15,M30,H1,H4,D1")
    parser.add_argument("--output", type=Path, default=Path("data/live/mt5_demo"))
    parser.add_argument("--poll-seconds", type=int, default=5)
    args = parser.parse_args()
    if args.poll_seconds < 2:
        raise SystemExit("--poll-seconds must be at least 2")
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    frames = [s.strip().upper() for s in args.timeframes.split(",") if s.strip()]
    if not symbols or not frames or any(tf not in TIMEFRAMES for tf in frames):
        raise SystemExit(f"Timeframes must be: {', '.join(TIMEFRAMES)}")
    try:
        import MetaTrader5 as mt5
    except ImportError as exc:
        raise SystemExit("Install MetaTrader5: python -m pip install MetaTrader5") from exc
    if not mt5.initialize():
        raise SystemExit(f"MT5 initialize failed: {mt5.last_error()}")
    try:
        account = mt5.account_info()
        terminal = mt5.terminal_info()
        if account is None or terminal is None or not terminal.connected:
            raise SystemExit("MT5 terminal is not connected.")
        if account.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            raise SystemExit("Safety stop: FAIS live recorder only accepts DEMO accounts.")
        args.output.mkdir(parents=True, exist_ok=True)
        print(f"[CONNECTED] {account.company} / {account.server} — DEMO only")
        print("[RECORDING] Ctrl+C to stop. Only completed candles are appended.")
        last_seen: dict[tuple[str, str], int] = {}
        # Resume without appending the most recent bar a second time after restart.
        for symbol in symbols:
            for tf in frames:
                existing_path = args.output / f"{symbol.lower()}_{tf.lower()}_mt5_demo.csv"
                if existing_path.exists():
                    tail = pd.read_csv(existing_path, usecols=["timestamp"]).tail(1)
                    if not tail.empty:
                        last_seen[(symbol, tf)] = int(pd.Timestamp(tail.iloc[0, 0]).timestamp())
        while True:
            for symbol in symbols:
                if not mt5.symbol_select(symbol, True):
                    print(f"[SKIP] {symbol} not available in Market Watch")
                    continue
                for tf in frames:
                    rates = mt5.copy_rates_from_pos(symbol, TIMEFRAMES[tf], 0, 3)
                    if rates is None or len(rates) < 2:
                        print(f"[WAIT] {symbol} {tf}: {mt5.last_error()}")
                        continue
                    bar = rates[-2]  # index 0 is the forming candle
                    stamp = int(bar["time"])
                    key = (symbol, tf)
                    if last_seen.get(key) == stamp:
                        continue
                    path = args.output / f"{symbol.lower()}_{tf.lower()}_mt5_demo.csv"
                    row = {
                        "timestamp": datetime.fromtimestamp(stamp, timezone.utc).isoformat(),
                        "open": float(bar["open"]), "high": float(bar["high"]),
                        "low": float(bar["low"]), "close": float(bar["close"]),
                        "volume": float(bar["tick_volume"]),
                    }
                    exists = path.exists()
                    pd.DataFrame([row]).to_csv(path, mode="a", header=not exists, index=False)
                    last_seen[key] = stamp
                    print(f"[BAR] {symbol} {tf} {row['timestamp']} close={row['close']}")
            time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        print("\n[STOPPED] Recorder stopped by user.")
    finally:
        mt5.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
