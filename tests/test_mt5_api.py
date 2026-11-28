import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
import fais.api as api

def sample_frame(n=120, end=None):
    close = 1.1 + np.arange(n) * 0.00001
    end = end or (pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(hours=1))
    return pd.DataFrame({
        "timestamp": pd.date_range(end=end, periods=n, freq="h", tz="UTC"),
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
            "demo_account": True, "tick_available": True,
            "quote": {"bid": 1.1, "ask": 1.1001, "time": pd.Timestamp.now(tz="UTC").isoformat()},
            "bars": len(frame),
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
    assert response.json()["tick_available"] is True
    assert response.json()["market_data_usable"] is True
    assert response.json()["latest_bar_stale"] is False

def test_mt5_analyze_endpoint_logs_observation_without_orders(monkeypatch):
    monkeypatch.setattr(api, "MT5ReadOnlyAdapter", FakeAdapter)
    response = TestClient(api.app).get("/v1/mt5/analyze?symbol=EURUSD")
    assert response.status_code == 200
    assert response.json()["signal"]["action"] in {"BUY", "SELL", "HOLD"}
    assert response.json()["market_data_usable"] is True
    assert response.json()["orders_sent"] is False
    assert response.json()["execution"] == "disabled"

    
def test_mt5_analyze_forces_hold_on_stale_bars(monkeypatch):
    class StaleAdapter(FakeAdapter):
        def market(self, symbol, timeframe, count):
            frame = sample_frame(end=pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=2))
            last = frame.iloc[-1]
            return {"symbol": symbol, "timeframe": timeframe, "source": "MT5 demo terminal",
                "demo_account": True, "tick_available": False, "quote": None, "bars": len(frame),
                "latest_completed_bar": {"timestamp": last.timestamp.isoformat(),
                    "open": float(last.open), "high": float(last.high), "low": float(last.low),
                    "close": float(last.close), "volume": float(last.volume)},
                "candles": frame, "execution": "disabled"}
    monkeypatch.setattr(api, "MT5ReadOnlyAdapter", StaleAdapter)
    response = TestClient(api.app).get("/v1/mt5/analyze?symbol=EURUSD")
    assert response.status_code == 200
    body = response.json()
    assert body["signal"]["action"] == "HOLD"
    assert body["market_data_usable"] is False
    assert body["latest_bar_stale"] is True
    assert body["signal"]["confidence"] == 0.0


def test_mt5_export_returns_completed_candles_csv(monkeypatch):
    monkeypatch.setattr(api, "MT5ReadOnlyAdapter", FakeAdapter)
    response = TestClient(api.app).get(
        "/v1/mt5/export?symbol=EURUSD&timeframe=H1&count=500"
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert response.headers["x-fais-demo-account"] == "true"
    assert response.headers["x-fais-execution"] == "disabled"
    assert "timestamp,open,high,low,close,volume" in response.text
    assert len(response.text.strip().splitlines()) == 121


def test_mt5_export_rejects_unsupported_timeframe(monkeypatch):
    monkeypatch.setattr(api, "MT5ReadOnlyAdapter", FakeAdapter)
    response = TestClient(api.app).get("/v1/mt5/export?timeframe=W1")
    assert response.status_code == 422
