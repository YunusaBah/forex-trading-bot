from io import BytesIO
from pathlib import Path
import zipfile

import pandas as pd
import pytest

from scripts.import_histdata_archives import read_histdata_zip, resample


def make_zip(path: Path, lines: str):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("DAT_ASCII_EURUSD_M1_202401.csv", lines)


def test_histdata_fixed_est_is_converted_to_utc(tmp_path):
    path = tmp_path / "sample.zip"
    make_zip(path, "20240102 000000;1.1;1.2;1.0;1.15;0\n")
    frame = read_histdata_zip(path)
    assert frame.iloc[0]["timestamp"] == pd.Timestamp("2024-01-02T05:00:00Z")


def test_invalid_ohlc_is_rejected(tmp_path):
    path = tmp_path / "bad.zip"
    make_zip(path, "20240102 000000;1.1;1.0;1.05;1.15;0\n")
    with pytest.raises(ValueError, match="invalid OHLC"):
        read_histdata_zip(path)


def test_resample_preserves_open_high_low_close_and_volume():
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=5, freq="min", tz="UTC"),
        "open": [1, 2, 3, 4, 5], "high": [2, 3, 4, 5, 6],
        "low": [0.5, 1.5, 2.5, 3.5, 4.5], "close": [1.5, 2.5, 3.5, 4.5, 5.5],
        "volume": [1, 1, 1, 1, 1],
    })
    out = resample(frame, "M5")
    assert len(out) == 1
    assert out.iloc[0]["open"] == 1
    assert out.iloc[0]["high"] == 6
    assert out.iloc[0]["low"] == 0.5
    assert out.iloc[0]["close"] == 5.5
    assert out.iloc[0]["volume"] == 5
    assert out.iloc[0]["source_minutes"] == 5
