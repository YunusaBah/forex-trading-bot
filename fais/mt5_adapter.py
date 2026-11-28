"""Read-only MetaTrader 5 adapter for local DEMO observation."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
import pandas as pd
from .market_data import validate_ohlcv

class MT5Unavailable(RuntimeError):
    pass

class MT5DemoRequired(PermissionError):
    pass

@dataclass
class MT5ReadOnlyAdapter:
    mt5_module: Any | None = None

    def _module(self):
        if self.mt5_module is not None:
            return self.mt5_module
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:
            raise MT5Unavailable("Install MetaTrader5 on Windows: python -m pip install MetaTrader5") from exc
        return mt5

    def _connect_demo(self):
        mt5 = self._module()
        if not mt5.initialize():
            raise MT5Unavailable(f"MT5 initialize failed: {mt5.last_error()}")
        account, terminal = mt5.account_info(), mt5.terminal_info()
        if account is None or terminal is None or not terminal.connected:
            mt5.shutdown()
            raise MT5Unavailable("MT5 terminal is not connected to an account.")
        if account.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            mt5.shutdown()
            raise MT5DemoRequired("FAIS MT5 adapter only permits DEMO accounts.")
        return mt5, account, terminal

    def status(self) -> dict:
        mt5, account, terminal = self._connect_demo()
        try:
            return {
                "connected": bool(terminal.connected), "demo_account": True,
                "broker": str(account.company), "server": str(account.server),
                "currency": str(account.currency), "balance": float(account.balance),
                "equity": float(account.equity), "execution": "disabled",
                "orders_supported": False,
            }
        finally:
            mt5.shutdown()

    def market(self, symbol: str, timeframe: str = "H1", count: int = 500) -> dict:
        mt5, _, _ = self._connect_demo()
        try:
            if not mt5.symbol_select(symbol, True):
                raise MT5Unavailable(f"Symbol {symbol} is not available in Market Watch.")
            tick = mt5.symbol_info_tick(symbol)
            tick_valid = bool(tick is not None and tick.bid is not None and tick.ask is not None
                              and float(tick.bid) > 0 and float(tick.ask) > 0 and int(tick.time) > 0)
            timeframe_map = {"M5": mt5.TIMEFRAME_M5, "M15": mt5.TIMEFRAME_M15,
                             "M30": mt5.TIMEFRAME_M30, "H1": mt5.TIMEFRAME_H1,
                             "H4": mt5.TIMEFRAME_H4, "D1": mt5.TIMEFRAME_D1}
            if timeframe not in timeframe_map:
                raise ValueError("Supported timeframes: M5, M15, M30, H1, H4, D1")
            count = max(60, min(int(count), 10000))
            rates = mt5.copy_rates_from_pos(symbol, timeframe_map[timeframe], 0, count + 1)
            if rates is None or len(rates) < 61:
                raise MT5Unavailable(f"Insufficient MT5 candle history: {mt5.last_error()}")
            frame = pd.DataFrame(rates)
            frame["timestamp"] = pd.to_datetime(frame["time"], unit="s", utc=True)
            frame = frame.rename(columns={"tick_volume": "volume"})
            frame = frame.iloc[:-1][["timestamp", "open", "high", "low", "close", "volume"]]
            frame = validate_ohlcv(frame.tail(count).reset_index(drop=True))
            quote = None
            if tick_valid:
                quote = {"bid": float(tick.bid), "ask": float(tick.ask),
                         "spread": float(tick.ask - tick.bid),
                         "time": datetime.fromtimestamp(int(tick.time), tz=timezone.utc).isoformat()}
            last = frame.iloc[-1]
            return {
                "symbol": symbol, "timeframe": timeframe, "source": "MT5 demo terminal",
                "demo_account": True, "tick_available": tick_valid, "quote": quote,
                "bars": len(frame), "latest_completed_bar": {
                    "timestamp": last["timestamp"].isoformat(), "open": float(last["open"]),
                    "high": float(last["high"]), "low": float(last["low"]),
                    "close": float(last["close"]), "volume": float(last["volume"])},
                "candles": frame, "execution": "disabled",
            }
        finally:
            mt5.shutdown()
