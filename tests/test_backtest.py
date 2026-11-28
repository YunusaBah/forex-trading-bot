import numpy as np
import pandas as pd
import pytest
from fais.backtest import run_backtest, compare_strategies


def make_frame(n=600):
    rng = np.random.default_rng(42)
    returns = rng.normal(0.000015, 0.00045, n)
    close = 1.08 * np.exp(np.cumsum(returns))
    open_ = np.r_[close[0], close[:-1]]
    wick = rng.uniform(0.0001, 0.0005, n)
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
        "open": open_, "high": np.maximum(open_, close) + wick,
        "low": np.minimum(open_, close) - wick, "close": close, "volume": 1,
    })


def test_backtest_exposes_realistic_metrics_and_cost_assumptions():
    result = run_backtest(make_frame())
    metrics = result["metrics"]
    for key in ("net_pnl", "profit_factor", "expectancy_per_trade",
                "expectancy_r", "max_drawdown", "sharpe_ratio_annualized_h1",
                "sortino_ratio_annualized_h1", "max_consecutive_losses"):
        assert key in metrics
    assert result["assumptions"]["commission_bps_per_side"] == 0.2
    assert result["assumptions"]["intrabar_tie_break"] == "stop first when both stop and target are touched"
    assert result["equity_curve"]


def test_backtest_trade_ledger_has_costs_and_r_multiple():
    result = run_backtest(make_frame())
    for trade in result["trades"]:
        assert trade["costs"] >= 0
        assert "r_multiple" in trade
        assert trade["exit_reason"] in {"stop", "stop_gap", "target", "end_of_data"}


def test_strategy_comparison_returns_both_baselines():
    result = compare_strategies(make_frame())
    assert set(result["strategies"]) == {"trend_following", "mean_reversion"}
    assert set(result["ranking"]) == {"trend_following", "mean_reversion"}


@pytest.mark.parametrize("kwargs", [
    {"spread_bps": -1}, {"commission_bps": float("nan")},
    {"risk_fraction": 0.01}, {"max_leverage": 0},
])
def test_backtest_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        run_backtest(make_frame(), **kwargs)


def test_backtest_rejects_unknown_strategy():
    with pytest.raises(ValueError, match="strategy"):
        run_backtest(make_frame(), strategy="magic")
