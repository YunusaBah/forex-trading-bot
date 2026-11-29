import pandas as pd
import pytest

from fais.pattern_intelligence import discover_patterns, build_mtf_snapshot


def make_bars(n=100, freq="h"):
    close = [1.10 + i * 0.0001 for i in range(n)]
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq=freq, tz="UTC"),
        "open": close, "high": [x + .0005 for x in close],
        "low": [x - .0005 for x in close], "close": close,
    })


def test_empty_or_short_history_returns_schema():
    out = discover_patterns(make_bars(10), "H1")
    assert list(out.columns) == ["timestamp", "timeframe", "pattern", "direction", "level", "details"]


def test_unknown_timeframe_rejected():
    with pytest.raises(ValueError):
        discover_patterns(make_bars(), "M30")


def test_pattern_events_are_timestamped_after_candle_open():
    frame = make_bars()
    out = discover_patterns(frame, "H1")
    if not out.empty:
        assert (out.timestamp > pd.Timestamp("2024-01-01", tz="UTC")).all()
        assert (out.timeframe == "H1").all()


def test_mtf_snapshot_never_uses_unclosed_higher_timeframe_bar():
    h1 = make_bars(30, "h")
    h4 = make_bars(10, "4h")
    decisions = pd.Series(pd.to_datetime(["2024-01-01T03:59:00Z", "2024-01-01T04:00:00Z"]))
    out = build_mtf_snapshot({"H4": h4}, decisions)
    assert pd.isna(out.loc[0, "H4_close"])
    assert out.loc[1, "H4_close"] == h4.loc[0, "close"]


def test_bad_ohlc_rejected():
    frame = make_bars()
    frame.loc[4, "high"] = frame.loc[4, "low"] - 1
    with pytest.raises(ValueError):
        discover_patterns(frame, "H1")
