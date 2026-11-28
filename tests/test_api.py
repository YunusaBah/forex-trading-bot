from fastapi.testclient import TestClient
from fais.api import app
from fais.paper import PaperJournal

def test_api_health_explicitly_disables_execution():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["live_trading_enabled"] is False
    assert response.json()["broker_connected"] is False

def test_api_supports_three_symbols_and_rejects_others():
    client = TestClient(app)
    for symbol in ("EUR/USD", "GBP/USD", "XAU/USD"):
        response = client.get("/v1/market", params={"symbol": symbol})
        assert response.status_code == 200
        assert response.json()["symbol"] == symbol
    assert client.get("/v1/market", params={"symbol": "USD/JPY"}).status_code == 400

def test_walk_forward_endpoint_is_available():
    client = TestClient(app)
    response = client.get("/v1/model/walk-forward",
        params={"train_window": 500, "test_window": 100})
    assert response.status_code == 200
    assert response.json()["metrics"]["purge_bars"] == 3

def test_sqlite_journal_roundtrip(tmp_path):
    journal = PaperJournal(str(tmp_path / "journal.sqlite"))
    journal.record_signal("EUR/USD", "HOLD", 0.0, "test", {"ok": True})
    rows = journal.recent(1)
    assert len(rows) == 1 and rows[0]["symbol"] == "EUR/USD"
