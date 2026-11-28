import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
import fais.api as api

def sample_frame(n=120):
    close = 1.1 + np.arange(n) * 0.00001
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC"),
        "open": close-.00001, "high": close+.0001, "low": close-.0001,
        "close": close, "volume": 1,
    })

class FakeAdapter:
    def status(self):
        return {"connected": True, "demo_account": True, "execution": "disabled",
                "orders_supported": False}
    def market(self, symbol, timeframe, count):
        frame = sample_frame()
        last = frame.iloc[-1]
        return {"symbol": symbol, "timeframe": timeframe, "source": "MT5 demo terminal",
            "demo_account": True, "tick_available": False, "quote": None, "bars": len(frame),
            "latest_completed_bar": {"timestamp": last.timestamp.isoformat(),
                "open": float(last.open), "high": float(last.high), "low": float(last.low),
                "close": float(last.close), "volume": float(last.volume)},
            "candles": frame, "execution": "disabled"}

def test_mt5_status_endpoint_is_read_only(monkeypatch):
    monkeypatch.setattr(api, "MT5ReadOnlyAdapter", FakeAdapter)
    response = TestClient(api.app).get("/v1/mt5/status")
    assert response.status_code == 200
    assert response.json()["demo_account"] is True
    assert response.json()["orders_supported"] is False

def test_mt5_market_endpoint_returns_no_fake_quote(monkeypatch):
    monkeypatch.setattr(api, "MT5ReadOnlyAdapter", FakeAdapter)
    response = TestClient(api.app).get("/v1/mt5/market?symbol=EURUSD&count=60")
    assert response.status_code == 200
    assert response.json()["tick_available"] is False
    assert response.json()["quote"] is None

def test_mt5_analyze_endpoint_logs_observation_without_orders(monkeypatch):
    monkeypatch.setattr(api, "MT5ReadOnlyAdapter", FakeAdapter)
    response = TestClient(api.app).get("/v1/mt5/analyze?symbol=EURUSD")
    assert response.status_code == 200
    assert response.json()["signal"]["action"] in {"BUY", "SELL", "HOLD"}
    assert response.json()["orders_sent"] is False
    assert response.json()["execution"] == "disabled"
