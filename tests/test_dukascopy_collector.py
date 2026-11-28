from datetime import date
from subprocess import CompletedProcess
import pandas as pd
import pytest

import scripts.collect_dukascopy_history as collector
from scripts.collect_dukascopy_history import date_chunks, normalize_csv, quality_report, years_before


def test_date_chunks_cover_range_without_overlap():
    chunks = date_chunks(date(2016, 11, 28), date(2026, 11, 28))
    assert chunks[0] == (date(2016, 11, 28), date(2017, 1, 1))
    assert chunks[-1][1] == date(2026, 11, 28)
    assert all(left[1] == right[0] for left, right in zip(chunks, chunks[1:]))


def test_normalize_csv_converts_epoch_ms_and_deduplicates(tmp_path):
    path = tmp_path / "bars.csv"
    pd.DataFrame({
        "timestamp": [1795824000000, 1795824000000],
        "open": [1.1, 1.1], "high": [1.2, 1.2],
        "low": [1.0, 1.0], "close": [1.15, 1.15],
    }).to_csv(path, index=False)
    frame = normalize_csv(path)
    assert len(frame) == 1
    assert str(frame.timestamp.dtype).startswith("datetime64[ns, UTC]")
    assert frame.volume.iloc[0] == 0


def test_normalize_csv_rejects_invalid_ohlc(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({
        "timestamp": [1795824000000], "open": [1.1], "high": [1.0],
        "low": [0.9], "close": [1.05],
    }).to_csv(path, index=False)
    with pytest.raises(ValueError, match="invalid high"):
        normalize_csv(path)


def test_quality_report_reports_range_and_gaps():
    frame = pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-01T00:05:00Z",
                                    "2026-01-01T00:20:00Z"], utc=True)
    })
    report = quality_report(frame, "m5")
    assert report["bars"] == 3
    assert report["interval_gaps_over_1_5x_timeframe"] == 1


def test_years_before_uses_requested_year_count():
    assert years_before(date(2026, 11, 28), 3) == date(2023, 11, 28)
    assert years_before(date(2024, 2, 29), 10) == date(2014, 2, 28)


def test_windows_cli_uses_npx_cmd_through_shell(monkeypatch, tmp_path):
    calls = {}
    monkeypatch.setattr(collector.os, "name", "nt")
    monkeypatch.setattr(collector.shutil, "which", lambda name: r"C:\Program Files\nodejs\npx.cmd")
    
    def fake_run(command, **kwargs):
        calls["command"] = command
        calls.update(kwargs)
        return CompletedProcess(command, 0)

    monkeypatch.setattr(collector.subprocess, "run", fake_run)
    result = collector.run_cli(["npx", "--yes", "dukascopy-node@1.51.1", "-i", "eurusd"], tmp_path)

    assert result.returncode == 0
    assert calls["shell"] is True
    assert "npx.cmd" in calls["command"]
    assert calls["cwd"] == tmp_path


def test_windows_cli_reports_missing_npx_cmd(monkeypatch, tmp_path):
    monkeypatch.setattr(collector.os, "name", "nt")
    monkeypatch.setattr(collector.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="npx.cmd"):
        collector.run_cli(["npx", "--yes"], tmp_path)
