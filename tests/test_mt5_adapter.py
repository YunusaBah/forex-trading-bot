import numpy as np
import pandas as pd
import pytest
from fais.mt5_adapter import MT5DemoRequired, MT5ReadOnlyAdapter

class FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    TIMEFRAME_M5, TIMEFRAME_M15, TIMEFRAME_M30 = 5, 15, 30
    TIMEFRAME_H1, TIMEFRAME_H4, TIMEFRAME_D1 = 60, 240, 1440
    def __init__(self, demo=True, valid_tick=True):
        self.demo, self.valid_tick, self.closed = demo, valid_tick, False
    def initialize(self): return True
    def last_error(self): return (0, "ok")
    def account_info(self):
        return type("Account", (), {"trade_mode": 0 if self.demo else 1,
            "company": "Demo Broker", "server": "Demo-Server", "currency": "USD",
            "balance": 3000.0, "equity": 3000.0})()
    def terminal_info(self): return type("Terminal", (), {"connected": True})()
    def shutdown(self): self.closed = True
    def symbol_select(self, symbol, enabled): return True
    def symbol_info_tick(self, symbol):
        bid, ask, stamp = (1.1, 1.1002, 1795820000) if self.valid_tick else (0.0, 0.0, 0)
        return type("Tick", (), {"bid": bid, "ask": ask, "time": stamp})()
    def copy_rates_from_pos(self, symbol, timeframe, start, count):
        close = 1.1 + np.arange(count) * 0.00001
        return pd.DataFrame({"time": np.arange(1790000000, 1790000000 + count*3600, 3600),
            "open": close-.00001, "high": close+.0001, "low": close-.0001,
            "close": close, "tick_volume": np.ones(count)}).to_records(index=False)

def test_status_reports_demo_and_no_order_capability():
    fake = FakeMT5()
    result = MT5ReadOnlyAdapter(fake).status()
    assert result["demo_account"] is True and result["orders_supported"] is False
    assert result["execution"] == "disabled" and fake.closed

def test_live_account_is_rejected_and_terminal_closed():
    fake = FakeMT5(demo=False)
    with pytest.raises(MT5DemoRequired):
        MT5ReadOnlyAdapter(fake).status()
    assert fake.closed

def test_market_returns_completed_candles_and_valid_quote():
    fake = FakeMT5()
    result = MT5ReadOnlyAdapter(fake).market("EURUSD", count=60)
    assert result["bars"] == 60 and result["tick_available"] is True
    assert result["quote"]["ask"] > result["quote"]["bid"]
    assert result["execution"] == "disabled"

def test_invalid_tick_is_unavailable_not_zero_quote():
    result = MT5ReadOnlyAdapter(FakeMT5(valid_tick=False)).market("XAUUSD", count=60)
    assert result["tick_available"] is False and result["quote"] is None
