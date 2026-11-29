import numpy as np
import pandas as pd

from fais.strategy_engine import build_candle_context, evaluate_setup, run_candle_simulation


def candles(n=500):
    rng = np.random.default_rng(41)
    close = 1.1 + np.cumsum(rng.normal(0, 0.0004, n))
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
        "open": open_,
        "high": np.maximum(open_, close) + 0.0003,
        "low": np.minimum(open_, close) - 0.0003,
        "close": close,
        "volume": 1,
    })


def test_context_uses_only_prior_bars_for_structure_levels():
    frame = candles()
    context = build_candle_context(frame)
    i = 100
    expected = frame.high.iloc[i - 20:i].max()
    assert context.loc[i, "resistance_20"] == expected


def test_setup_at_bar_is_unchanged_by_appending_future_candles():
    frame = candles()
    full = build_candle_context(frame)
    prefix = build_candle_context(frame.iloc[:250].copy())
    assert evaluate_setup(full, 200) == evaluate_setup(prefix, 200)


def test_simulation_records_next_bar_entry_and_no_broker_execution():
    result = run_candle_simulation(candles(), spread_bps=0, slippage_bps=0, commission_bps=0)
    assert result["metrics"]["candles_processed"] == 440
    assert result["assumptions"]["execution"] == "SIMULATION_ONLY; no broker orders are sent."
    for plan in result["plans"]:
        if plan.get("status") == "SIMULATED_ENTRY":
            assert plan["entry_time"] > plan["signal_time"]
            assert plan["planned_entry"] > 0
            assert plan["stop_loss"] > 0
            assert plan["take_profit"] > 0
