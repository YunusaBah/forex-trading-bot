import numpy as np
import pandas as pd
from fais.educator_confluence import build_educator_context, evaluate_educator_setup


def sample_candles(n=300):
    rng = np.random.default_rng(2026)
    close = 1.10 + np.cumsum(rng.normal(0.00002, 0.00025, n))
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
        "open": open_, "high": np.maximum(open_, close)+.0002,
        "low": np.minimum(open_, close)-.0002, "close": close, "volume": 1})


def test_structure_levels_exclude_current_bar():
    frame = sample_candles()
    ctx = build_educator_context(frame)
    assert ctx.loc[100, "prior_high_20"] == frame.high.iloc[80:100].max()
    assert ctx.loc[100, "prior_low_20"] == frame.low.iloc[80:100].min()


def test_future_append_does_not_change_existing_decision():
    frame = sample_candles()
    full = build_educator_context(frame)
    prefix = build_educator_context(frame.iloc[:220])
    assert full.loc[200, "prior_high_50"] == prefix.loc[200, "prior_high_50"]
    assert evaluate_educator_setup(full, 200) == evaluate_educator_setup(prefix, 200)


def test_oversized_signal_bar_is_rejected():
    ctx = build_educator_context(sample_candles())
    ctx.loc[200, "range_atr"] = 9.0
    result = evaluate_educator_setup(ctx, 200)
    assert result["action"] == "WAIT" and "Oversized" in result["reason"]


def test_session_filter_is_explicit():
    ctx = build_educator_context(sample_candles())
    result = evaluate_educator_setup(ctx, 200, session_hours_utc=(2, 9))
    if ctx.loc[200, "timestamp"].hour not in range(2, 9):
        assert result["reason"] == "Outside configured UTC session."
