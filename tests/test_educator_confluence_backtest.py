import argparse

import pandas as pd
import pytest

from scripts.backtest_educator_confluence import resolve_intrabar_exit, simulate


def args(**overrides):
    values = dict(round_trip_cost_pips=1.5, max_hold_bars=2, risk_percent=0.5,
                  psychological_step=0.005, min_confluences=3)
    values.update(overrides)
    return argparse.Namespace(**values)


def bars(n=65):
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
        "open": [1.1000] * n, "high": [1.1005] * n,
        "low": [1.0995] * n, "close": [1.1000] * n,
    })


def buy_signal(context, index, **kwargs):
    return {"eligible": True, "side": 1, "atr": 0.0010} if index == 59 else {"eligible": False}


def test_long_stop_and_target_collision_assumes_stop_first():
    fill, reason = resolve_intrabar_exit(1, 1.1000, 1.1040, 1.0970, 1.0985, 1.1030)
    assert fill == 1.0985
    assert reason == "stop_or_stop_gap"


def test_short_stop_gap_fills_at_worse_open():
    fill, reason = resolve_intrabar_exit(-1, 1.1040, 1.1050, 1.1020, 1.1030, 1.0970)
    assert fill == 1.1040
    assert reason == "stop_or_stop_gap"


def test_target_exit_for_long():
    fill, reason = resolve_intrabar_exit(1, 1.1000, 1.1035, 1.0990, 1.0985, 1.1030)
    assert fill == 1.1030
    assert reason == "target"


def test_entry_candle_is_checked_for_stop():
    frame = bars()
    frame.loc[60, ["low", "high"]] = [1.0980, 1.1010]
    trades, signals, equity, drawdown = simulate(
        pd.DataFrame(), frame, args(), signal_fn=buy_signal
    )
    assert signals == 1
    assert len(trades) == 1
    assert trades[0]["exit_reason"] == "stop_or_stop_gap"
    assert trades[0]["exit_time"] == str(frame.loc[60, "timestamp"])
    assert trades[0]["exit"] == 1.0985
    assert trades[0]["net_pips"] == pytest.approx(-16.5, abs=1e-9)
    assert equity < 1.0
    assert drawdown > 0


def test_max_hold_exits_after_configured_number_of_bars_and_cost_is_deducted():
    frame = bars()
    trades, signals, _, _ = simulate(
        pd.DataFrame(), frame, args(round_trip_cost_pips=2.0), signal_fn=buy_signal
    )
    assert signals == 1
    assert len(trades) == 1
    assert trades[0]["exit_reason"] == "time_exit"
    assert trades[0]["exit_time"] == str(frame.loc[62, "timestamp"])
    assert trades[0]["gross_pips"] == 0.0
    assert trades[0]["net_pips"] == -2.0


def test_period_boundary_liquidates_and_resets_equity():
    frame = bars()
    # Force a position to remain open through the end of this isolated segment.
    frame.loc[60, ["low", "high"]] = [1.0990, 1.1010]
    trades, signals, equity, _ = simulate(
        pd.DataFrame(), frame, args(max_hold_bars=100), start_index=60,
        end_index=61, signal_fn=buy_signal
    )
    assert signals == 1
    assert len(trades) == 1
    assert trades[0]["exit_reason"] == "period_end"
    assert 0.9994 < equity < 0.9996
