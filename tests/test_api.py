import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
import fais.api as api
from fais.paper import PaperJournal


def sample_frame(n=600):
    rng = np.random.default_rng(42)
    close = 1.08 * np.exp(np.cumsum(rng.normal(0.00001, 0.00045, n)))
    open_ = np.r_[close[0], close[:-1]]
    wick = rng.uniform(0.0001, 0.0005, n)
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
        "open": open_, "high": np.maximum(open_, close) + wick,
        "low": np.minimum(open_, close) - wick, "close": close, "volume": 1,
    })


def test_api_health_explicitly_disables_execution():
    response = TestClient(api.app).get("/health")
    assert response.status_code == 200
    assert response.json()["live_trading_enabled"] is False
    assert response.json()["broker_connected"] is False


def test_api_supports_three_symbols_and_rejects_others():
    client = TestClient(api.app)
    for symbol in ("EUR/USD", "GBP/USD", "XAU/USD"):
        response = client.get("/v1/market", params={"symbol": symbol})
        assert response.status_code == 200
        assert response.json()["symbol"] == symbol
    assert client.get("/v1/market", params={"symbol": "USD/JPY"}).status_code == 400


def test_walk_forward_endpoint_is_available():
    client = TestClient(api.app)
    response = client.get("/v1/model/walk-forward",
        params={"train_window": 500, "test_window": 100})
    assert response.status_code == 200
    assert response.json()["metrics"]["purge_bars"] == 3


def test_sqlite_journal_roundtrip(tmp_path):
    journal = PaperJournal(str(tmp_path / "journal.sqlite"))
    journal.record_signal("EUR/USD", "HOLD", 0.0, "test", {"ok": True})
    rows = journal.recent(1)
    assert len(rows) == 1 and rows[0]["symbol"] == "EUR/USD"


def test_backtest_compare_api_returns_both_strategies(monkeypatch):
    monkeypatch.setattr(api, "get_data", lambda symbol: (sample_frame(), "test fixture"))
    response = TestClient(api.app).get("/v1/backtest/compare?symbol=EUR/USD")
    assert response.status_code == 200
    body = response.json()
    assert set(body["strategies"]) == {"trend_following", "mean_reversion"}
    assert body["data_source"] == "test fixture"


def test_portfolio_risk_api_validates_and_returns_paper_decision():
    response = TestClient(api.app).post("/v1/portfolio/risk-check", json={
        "account_equity": 10000,
        "positions": [{"symbol": "EUR/USD", "side": "BUY",
                       "notional": 10000, "stop_loss_pct": 0.01}],
    })
    assert response.status_code == 200
    assert response.json()["decision"] == "ALLOW"
    assert response.json()["execution"] == "manual_only_no_orders_sent"


def test_market_api_identifies_synthetic_source(monkeypatch):
    monkeypatch.setattr(api, "get_data", lambda symbol: (sample_frame(), "synthetic demonstration data"))
    response = TestClient(api.app).get("/v1/market?symbol=EUR/USD")
    assert response.status_code == 200
    assert response.json()["synthetic"] is True


def test_walk_forward_ml_backtest_trades_only_oos_predictions(monkeypatch):
    monkeypatch.setattr(api, "get_data", lambda symbol: (sample_frame(), "test fixture"))
    response = TestClient(api.app).get(
        "/v1/model/walk-forward-backtest?symbol=EUR/USD&train_window=300&test_window=100")
    assert response.status_code == 200
    body = response.json()
    assert body["strategy"] == "walk_forward_ml"
    assert body["validation"]["oos_rows"] > 0
    assert "warning" in body
