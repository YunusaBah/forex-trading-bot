import numpy as np
import pandas as pd
import pytest
from fais.model import make_dataset, walk_forward_validate
from fais.backtest import run_backtest
from fais.risk import size_position

def sample(n=2200, seed=9):
    rng = np.random.default_rng(seed)
    returns = rng.normal(0, 0.0005, n)
    close = 1.1 * np.exp(np.cumsum(returns))
    op = np.r_[close[0], close[:-1]]
    wick = np.maximum(close * 0.00008, 0.00001)
    return pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
        "open": op, "high": np.maximum(op, close) + wick,
        "low": np.minimum(op, close) - wick, "close": close, "volume": 1})

def test_training_target_tail_is_missing_not_hold():
    x, y = make_dataset(sample(300), horizon=4)
    assert len(y) == 300 - 4 - 20
    assert y.index[-1] == 295

def test_walk_forward_is_purged_and_returns_multiple_folds():
    result = walk_forward_validate(sample(), horizon=4, train_window=500, test_window=200)
    assert result["metrics"]["folds"] >= 2
    assert result["metrics"]["purge_bars"] == 4
    assert result["metrics"]["oos_rows"] > 0
    assert result["folds"][0]["train_rows"] == 500

def test_risk_hard_caps_and_daily_loss():
    assert not size_position(10000, 1.1, 1.09, risk_fraction=.01).allowed
    assert not size_position(10000, 1.1, 1.09, daily_loss_fraction=.02).allowed
    decision = size_position(10000, 1.1, 1.09)
    assert decision.allowed and decision.risk_amount == pytest.approx(50)

def test_backtest_liquidates_open_trade_and_reports_assumptions():
    result = run_backtest(sample(300), spread_bps=0, slippage_bps=0)
    assert result["metrics"]["trades"] >= 0
    assert result["assumptions"]["final_position"].startswith("liquidated")
    assert 0 <= result["metrics"]["max_drawdown"] <= 1

def test_oanda_parser_ignores_incomplete_candles():
    from fais.market_data import OandaClient
    payload = {"candles": [
        {"complete": True, "time": "2024-01-01T00:00:00Z", "volume": 1,
         "mid": {"o": "1.1", "h": "1.2", "l": "1.0", "c": "1.15"}},
        {"complete": False, "time": "2024-01-01T01:00:00Z", "volume": 1,
         "mid": {"o": "1.15", "h": "1.2", "l": "1.1", "c": "1.16"}},
    ]}
    assert OandaClient.parse_candles(payload).empty
