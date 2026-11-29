import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import fais.api as api


def test_model_training_rejects_synthetic_market_data(monkeypatch):
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=100, freq="h", tz="UTC"),
        "open": np.full(100, 1.1), "high": np.full(100, 1.101),
        "low": np.full(100, 1.099), "close": np.linspace(1.1, 1.11, 100),
        "volume": np.ones(100),
    })
    monkeypatch.setattr(api, "get_data", lambda symbol: (frame, "synthetic demonstration data"))
    called = {"train": False}

    def should_not_train(_frame):
        called["train"] = True
        raise AssertionError("Synthetic data must never reach the trainer.")

    monkeypatch.setattr(api, "train_chronological", should_not_train)
    response = TestClient(api.app).post("/v1/model/train?symbol=EURUSD")
    assert response.status_code == 409
    assert "synthetic demonstration data" in response.json()["detail"]
    assert called["train"] is False
