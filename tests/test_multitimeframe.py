import numpy as np
import pandas as pd
import pytest

from fais.multitimeframe import (
    ALL_TIMEFRAMES, build_multitimeframe_context, evaluate_multitimeframe,
)


def make_frame(minutes: int, periods: int = 1200, *, start="2024-01-01"):
    # Smooth deterministic upward market, sufficient history for indicators.
    t = pd.date_range(start, periods=periods, freq=f"{minutes}min", tz="UTC")
    close = 1.1 + np.arange(periods) * 0.000002
    op = np.r_[close[0], close[:-1]]
    return pd.DataFrame({
        "timestamp": t, "open": op,
        "high": np.maximum(op, close) + 0.0001,
        "low": np.minimum(op, close) - 0.0001,
        "close": close, "volume": 1,
        "source_minutes": minutes,
    })


def test_requires_all_seven_timeframes():
    frames = {tf: make_frame(m) for tf, m in {
        "M1": 1, "M5": 5, "M15": 15, "M30": 30,
        "H1": 60, "H4": 240, "D1": 1440,
    }.items()}
    with pytest.raises(ValueError, match="Missing timeframe data"):
        build_multitimeframe_context({k: v for k, v in frames.items() if k != "M1"})


def test_asof_join_never_uses_unclosed_future_candle():
    frames = {
        "M1": make_frame(1, 5000), "M5": make_frame(5, 1200),
        "M15": make_frame(15, 500), "M30": make_frame(30, 300),
        "H1": make_frame(60, 200), "H4": make_frame(240, 100),
        "D1": make_frame(1440, 100),
    }
    context = build_multitimeframe_context(frames)
    row = context.iloc[-1]
    for tf in ALL_TIMEFRAMES:
        assert row[f"{tf.lower()}_timestamp"] + pd.Timedelta(minutes={
            "M1": 1, "M5": 5, "M15": 15, "M30": 30,
            "H1": 60, "H4": 240, "D1": 1440,
        }[tf]) <= row.decision_time


def test_future_appends_do_not_change_prior_snapshot():
    frames = {
        "M1": make_frame(1, 5000), "M5": make_frame(5, 1200),
        "M15": make_frame(15, 500), "M30": make_frame(30, 300),
        "H1": make_frame(60, 200), "H4": make_frame(240, 100),
        "D1": make_frame(1440, 100),
    }
    full = build_multitimeframe_context(frames)
    altered = {}
    cutoff = pd.Timestamp("2024-01-04T00:00:00Z")
    for tf, frame in frames.items():
        changed = frame.copy()
        future = changed.timestamp > cutoff
        for col in ("open", "high", "low", "close"):
            changed.loc[future, col] = changed.loc[future, col] * 1.2
        altered[tf] = changed
    changed_context = build_multitimeframe_context(altered)
    target = pd.Timestamp("2024-01-04T00:00:00Z")
    a = full.loc[full.decision_time == target].iloc[0]
    b = changed_context.loc[changed_context.decision_time == target].iloc[0]
    for tf in ALL_TIMEFRAMES:
        assert a[f"{tf.lower()}_trend"] == b[f"{tf.lower()}_trend"]
