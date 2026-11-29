from datetime import date, datetime
import zipfile

import pandas as pd

from scripts.download_histdata import archive_frame, period_ranges


def test_period_ranges_splits_at_year_boundaries():
    assert list(period_ranges(date(2024, 11, 1), date(2026, 2, 1))) == [
        (date(2024, 11, 1), date(2024, 12, 31)),
        (date(2025, 1, 1), date(2025, 12, 31)),
        (date(2026, 1, 1), date(2026, 2, 1)),
    ]


def test_archive_frame_writes_histdata_ascii_zip(tmp_path):
    frame = pd.DataFrame([{
        "datetime": datetime(2025, 1, 2, 10, 30),
        "open": 1.1, "high": 1.2, "low": 1.0, "close": 1.15, "volume": 0.0,
    }])
    target = tmp_path / "EURUSD_2025_M1.zip"
    count = archive_frame(frame, "EURUSD", date(2025, 1, 1), date(2025, 12, 31), target)
    assert count == 1
    with zipfile.ZipFile(target) as archive:
        assert archive.namelist() == [
            "DAT_ASCII_EURUSD_M1_20250101_20251231.csv"
        ]
        assert archive.read(archive.namelist()[0]).decode().strip() == (
            "20250102 103000;1.10000000;1.20000000;1.00000000;1.15000000;0"
        )


def test_archive_frame_rejects_invalid_ohlc(tmp_path):
    frame = pd.DataFrame([{
        "datetime": datetime(2025, 1, 2, 10, 30),
        "open": 1.1, "high": 1.0, "low": 0.9, "close": 0.95, "volume": 0.0,
    }])
    try:
        archive_frame(frame, "EURUSD", date(2025, 1, 1), date(2025, 12, 31),
                      tmp_path / "bad.zip")
    except ValueError as exc:
        assert "invalid OHLC" in str(exc)
    else:
        raise AssertionError("Invalid OHLC should be rejected")
