import numpy as np
import pandas as pd
import pytest
from fais.backtest import run_backtest


def frame(n=600):
    rng = np.random.default_rng(17)
    close = 1.09 * np.exp(np.cumsum(rng.normal(0.00001, 0.0004, n)))
    op = np.r_[close[0], close[:-1]]
    wick = rng.uniform(0.0001, 0.00045, n)
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
        "open": op, "high": np.maximum(op, close) + wick,
        "low": np.minimum(op, close) - wick, "close": close, "volume": 1,
    })


def test_walk_forward_ml_requires_out_of_sample_predictions():
    with pytest.raises(ValueError, match="out-of-sample"):
        run_backtest(frame(), strategy="walk_forward_ml")


def test_walk_forward_ml_only_enters_on_supplied_prediction_indices():
    data = frame()
    signals = {i: 1 for i in range(120, len(data) - 1)}
    result = run_backtest(data, strategy="walk_forward_ml", signals_by_index=signals)
    for trade in result["trades"]:
        entry_index = int((pd.Timestamp(trade["entry_time"]) -
                           pd.Timestamp(data.timestamp.iloc[0])).total_seconds() // 3600)
        assert entry_index >= 121


def test_walk_forward_ml_rejects_invalid_signal_values():
    with pytest.raises(ValueError, match="signals must be"):
        run_backtest(frame(), strategy="walk_forward_ml", signals_by_index={100: 2})
